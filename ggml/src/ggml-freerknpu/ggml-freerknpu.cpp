#include "ggml-freerknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freerknpu.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

namespace {

std::shared_ptr<freerknpu_device> acquire_device() {
    static std::mutex mu;
    static std::weak_ptr<freerknpu_device> weak;
    std::lock_guard<std::mutex> lock(mu);
    if (auto sp = weak.lock()) {
        return sp;
    }
    freerknpu_device * dev = nullptr;
    if (const int rc = freerknpu_open(&dev, nullptr); rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: failed to open device (%d)\n", rc);
        return nullptr;
    }
    std::shared_ptr<freerknpu_device> sp(dev, freerknpu_close);
    weak = sp;
    return sp;
}

struct freerknpu_buf_ctx {
    struct entry {
        freerknpu_weight * weight;
        uint32_t n, k;
        ggml_type type;
        size_t nbytes;
        std::vector<uint8_t> snapshot;
    };
    std::shared_ptr<freerknpu_device> dev;
    void * base;
    size_t size;
    bool owns_mem;
    bool read_only;
    std::mutex mu;
    std::unordered_map<const void *, entry> weights;

    ~freerknpu_buf_ctx() {
        invalidate();
        if (owns_mem) {
            ggml_aligned_free(base, size ? size : 1);
        }
    }

    void invalidate(const void * ptr = nullptr, size_t len = 0) {
        if (ptr && len == 0) {
            return;
        }
        const uintptr_t beg = reinterpret_cast<uintptr_t>(ptr), end = beg + len;
        for (auto it = weights.begin(); it != weights.end();) {
            const uintptr_t w_beg = reinterpret_cast<uintptr_t>(it->first);
            const uintptr_t w_end = w_beg + it->second.nbytes;
            if (!ptr || (w_beg < end && beg < w_end)) {
                freerknpu_weight_free(dev.get(), it->second.weight);
                it = weights.erase(it);
            } else {
                ++it;
            }
        }
    }
};

struct freerknpu_ctx {
    std::shared_ptr<freerknpu_device> dev;
    std::vector<ggml_fp16_t> act_buf;
    std::vector<uint16_t> fa_q, fa_k, fa_p, fa_vt;
    std::vector<float> fa_s, fa_o, ffn_in_buf;
};

// buffer_from_host_ptr also accepts writable memory. Only skip snapshots for a
// read-only file mapping that covers the entire borrowed range.
bool is_read_only_mapping(const void * base, size_t size) {
#if defined(__linux__)
    std::unique_ptr<FILE, decltype(&std::fclose)> maps(std::fopen("/proc/self/maps", "r"), std::fclose);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
    char * line = nullptr;
    size_t capacity = 0;
    bool read_only = false;
    while (maps && getline(&line, &capacity, maps.get()) >= 0) {
        uintptr_t lo, hi;
        char perms[5];
        unsigned long long inode;
        if (std::sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %*s %*s %llu", &lo, &hi, perms, &inode) == 4 &&
                lo <= addr && addr < hi) {
            read_only = size <= hi - addr && inode != 0 && std::strncmp(perms, "r--", 3) == 0;
            break;
        }
    }
    std::free(line);
    return read_only;
#else
    GGML_UNUSED(base);
    GGML_UNUSED(size);
    return false;
#endif
}

static void ggml_backend_freerknpu_buffer_free(ggml_backend_buffer_t buf) {
    delete static_cast<freerknpu_buf_ctx *>(buf->context);
}

static void * ggml_backend_freerknpu_buffer_get_base(ggml_backend_buffer_t buf) {
    return static_cast<freerknpu_buf_ctx *>(buf->context)->base;
}

static void ggml_backend_freerknpu_buffer_memset_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, uint8_t value, size_t off, size_t len) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memset(dst, value, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freerknpu_buffer_set_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, const void * data, size_t off, size_t len) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memcpy(dst, data, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freerknpu_buffer_get_tensor(
        ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t len) {
    std::memcpy(data, static_cast<const char *>(t->data) + off, len);
}

static void ggml_backend_freerknpu_buffer_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    std::memset(ctx->base, value, ctx->size);
    ctx->invalidate();
}

static void ggml_backend_freerknpu_buffer_reset(ggml_backend_buffer_t buf) {
    auto * ctx = static_cast<freerknpu_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->invalidate();
}

static const ggml_backend_buffer_i ggml_backend_freerknpu_buffer_i = {
    /* .free_buffer   = */ ggml_backend_freerknpu_buffer_free,
    /* .get_base      = */ ggml_backend_freerknpu_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ ggml_backend_freerknpu_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_freerknpu_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_freerknpu_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ ggml_backend_freerknpu_buffer_clear,
    /* .reset         = */ ggml_backend_freerknpu_buffer_reset,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

ggml_backend_buffer_t make_buffer(ggml_backend_buffer_type_t buft, void * base, size_t size, bool owns_mem) {
    auto dev = acquire_device();
    if (owns_mem && dev) {
        base = ggml_aligned_malloc(size ? size : 1);
    }
    if (!dev || !base) {
        return nullptr;
    }
    const bool read_only = !owns_mem && is_read_only_mapping(base, size);
    auto * ctx = new (std::nothrow) freerknpu_buf_ctx { std::move(dev), base, size, owns_mem, read_only, {}, {} };
    if (!ctx) {
        if (owns_mem) {
            ggml_aligned_free(base, size ? size : 1);
        }
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ggml_backend_freerknpu_buffer_i, ctx, size);
    if (!buf) {
        delete ctx;
    }
    return buf;
}

static const char * ggml_backend_freerknpu_buffer_type_get_name(ggml_backend_buffer_type_t) {
    return "FreeRKNPU";
}

static ggml_backend_buffer_t ggml_backend_freerknpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t bt, size_t size) {
    return make_buffer(bt, nullptr, size, true);
}

static size_t ggml_backend_freerknpu_buffer_type_get_alignment(ggml_backend_buffer_type_t) {
    return TENSOR_ALIGNMENT;
}

static bool ggml_backend_freerknpu_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_buffer_type();

const freerknpu_weight * find_weight_slice(
        freerknpu_buf_ctx * ctx, const void * data, uint32_t n, uint32_t k, ggml_type type, size_t nbytes) {
    if (auto it = ctx->weights.find(data); it != ctx->weights.end()) {
        const auto & cached = it->second;
        if (cached.n == n && cached.k == k && cached.type == type && cached.nbytes == nbytes &&
                (ctx->read_only || std::memcmp(cached.snapshot.data(), data, cached.nbytes) == 0)) {
            return cached.weight;
        }
        freerknpu_weight_free(ctx->dev.get(), cached.weight);
        ctx->weights.erase(it);
    }
    return nullptr;
}

const freerknpu_weight * find_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w) {
    return find_weight_slice(
        ctx, w->data, static_cast<uint32_t>(w->ne[1]), static_cast<uint32_t>(w->ne[0]), w->type, ggml_nbytes(w));
}

const freerknpu_weight * cache_weight_slice(
        freerknpu_buf_ctx * ctx, const void * data, uint32_t n, uint32_t k, ggml_type type, size_t nbytes,
        freerknpu_weight * pw) {
    freerknpu_device * dev = ctx->dev.get();
    try {
        freerknpu_buf_ctx::entry entry { pw, n, k, type, nbytes, {} };
        if (!ctx->read_only) {
            const auto * src = static_cast<const uint8_t *>(data);
            entry.snapshot.assign(src, src + entry.nbytes);
        }
        ctx->weights.emplace(data, std::move(entry));
    } catch (...) {
        freerknpu_weight_free(dev, pw);
        return nullptr;
    }
    return pw;
}

const freerknpu_weight * cache_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w, freerknpu_weight * pw) {
    return cache_weight_slice(
        ctx, w->data, static_cast<uint32_t>(w->ne[1]), static_cast<uint32_t>(w->ne[0]), w->type, ggml_nbytes(w), pw);
}

const freerknpu_weight * prepare_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w, const ggml_fp16_t * data) {
    freerknpu_device * dev = ctx->dev.get();
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    freerknpu_weight * pw = nullptr;
    if (freerknpu_weight_prepare(dev, n, k, data, &pw) != 0) {
        return nullptr;
    }
    return cache_weight(ctx, w, pw);
}

const freerknpu_weight * prepare_weight_i8_slice(
        freerknpu_buf_ctx * ctx, const void * key_data, uint32_t n, uint32_t k, ggml_type type, size_t nbytes,
        const int8_t * data, const float * scales) {
    freerknpu_device * dev = ctx->dev.get();
    freerknpu_weight * pw = nullptr;
    if (freerknpu_weight_prepare_i8(dev, n, k, data, scales, &pw) != 0) {
        return nullptr;
    }
    return cache_weight_slice(ctx, key_data, n, k, type, nbytes, pw);
}

const freerknpu_weight * prepare_weight_i8(
        freerknpu_buf_ctx * ctx, const ggml_tensor * w, const int8_t * data, const float * scales) {
    return prepare_weight_i8_slice(
        ctx, w->data, static_cast<uint32_t>(w->ne[1]), static_cast<uint32_t>(w->ne[0]), w->type, ggml_nbytes(w),
        data, scales);
}

bool quantize_weight_rows_i8_range(
        const ggml_tensor * w, uint32_t row_start, uint32_t n_rows,
        std::vector<int8_t> & q, std::vector<float> & scales) {
    const uint32_t n = n_rows, k = static_cast<uint32_t>(w->ne[0]);
    if (n > q.max_size() / k) {
        return false;
    }
    try {
        q.resize(size_t(n) * k);
        scales.resize(n);
    } catch (const std::bad_alloc &) {
        return false;
    }
    const auto to_float = ggml_get_type_traits(w->type)->to_float;
    const auto * src = static_cast<const uint8_t *>(w->data) + size_t(row_start) * w->nb[1];
    int alloc_err = 0;
#ifdef GGML_USE_OPENMP
    #pragma omp parallel num_threads(4) if (size_t(n) * k >= 65536) reduction(|:alloc_err)
#endif
    {
        std::vector<float> row;
        try {
            row.resize(k);
        } catch (const std::bad_alloc &) {
            alloc_err = 1;
        }
        if (!alloc_err) {
#ifdef GGML_USE_OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < n; ++i) {
                to_float(src + i * w->nb[1], row.data(), k);
                float amax = 0.0f;
                uint32_t j = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
                for (; j + 8 <= k; j += 8) {
                    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(row.data() + j)));
                    vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(row.data() + j + 4)));
                }
                amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#endif
                for (; j < k; ++j) {
                    amax = std::max(amax, std::fabs(row[j]));
                }
                const float sc = amax / 127.0f;
                const float inv = sc > 1e-30f ? 1.0f / sc : 0.0f;
                scales[i] = sc > 1e-30f ? sc : 0.0f;
                int8_t * dst = q.data() + i * k;
                uint32_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vinv = vdupq_n_f32(inv);
                for (; p + 16 <= k; p += 16) {
                    int16x8_t lo = vqmovn_high_s32(
                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.data() + p), vinv))),
                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.data() + p + 4), vinv)));
                    int16x8_t hi = vqmovn_high_s32(
                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.data() + p + 8), vinv))),
                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(row.data() + p + 12), vinv)));
                    vst1q_s8(dst + p, vmaxq_s8(vqmovn_high_s16(vqmovn_s16(lo), hi), vdupq_n_s8(-127)));
                }
#endif
                for (; p < k; ++p) {
                    dst[p] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, std::nearbyintf(row[p] * inv))));
                }
            }
        }
    }
    return alloc_err == 0;
}

bool quantize_weight_rows_i8(const ggml_tensor * w, std::vector<int8_t> & q, std::vector<float> & scales) {
    return quantize_weight_rows_i8_range(w, 0, static_cast<uint32_t>(w->ne[1]), q, scales);
}

const freerknpu_weight * get_or_prepare_i8_weight_range(
        freerknpu_buf_ctx * cache, const ggml_tensor * w, uint32_t row_start, uint32_t n_rows) {
    const uint32_t k = static_cast<uint32_t>(w->ne[0]);
    const void * ptr = static_cast<const uint8_t *>(w->data) + size_t(row_start) * w->nb[1];
    const size_t nbytes = size_t(n_rows) * w->nb[1];
    if (const freerknpu_weight * pw = find_weight_slice(cache, ptr, n_rows, k, w->type, nbytes)) {
        return pw;
    }
    std::vector<int8_t> q;
    std::vector<float> scales;
    if (!quantize_weight_rows_i8_range(w, row_start, n_rows, q, scales)) {
        return nullptr;
    }
    return prepare_weight_i8_slice(cache, ptr, n_rows, k, w->type, nbytes, q.data(), scales.data());
}

const freerknpu_weight * get_or_prepare_i8_weight_tensor(
        const ggml_tensor * w, uint32_t row_start, uint32_t n_rows) {
    ggml_backend_buffer_t wbuf = w->view_src ? w->view_src->buffer : w->buffer;
    auto * cache = static_cast<freerknpu_buf_ctx *>(wbuf->context);
    std::unique_lock<std::mutex> weight_lock(cache->mu);
    return get_or_prepare_i8_weight_range(cache, w, row_start, n_rows);
}

bool convert_activation_range(const float * src, ggml_fp16_t * dst, uint32_t count) {
    constexpr uint32_t f16_max_bits = 0x477fe000u; // 65504.0f
    uint32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    uint32x4_t peak0 = vdupq_n_u32(0), peak1 = vdupq_n_u32(0);
    for (; count - i >= 8; i += 8) {
        float32x4_t a = vld1q_f32(src + i), b = vld1q_f32(src + i + 4);
        peak0 = vmaxq_u32(peak0, vbicq_u32(vreinterpretq_u32_f32(a), sign_mask));
        peak1 = vmaxq_u32(peak1, vbicq_u32(vreinterpretq_u32_f32(b), sign_mask));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b))));
    }
    if (vmaxvq_u32(vmaxq_u32(peak0, peak1)) > f16_max_bits) {
        return false;
    }
#endif
    for (; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + i, sizeof(bits));
        if ((bits & 0x7fffffffu) > f16_max_bits) {
            return false;
        }
        dst[i] = ggml_compute_fp32_to_fp16(src[i]);
    }
    return true;
}

bool convert_activations(const float * src, ggml_fp16_t * dst, uint32_t count) {
#ifdef GGML_USE_OPENMP
    if (count >= 65536) {
        // Match the four transfer workers and leave the scalar tail to the last range.
        constexpr int workers = 4;
        const uint32_t chunk = (count / workers) & ~7u;
        int invalid = 0;
        #pragma omp parallel for num_threads(workers) reduction(|:invalid)
        for (int i = 0; i < workers; ++i) {
            const uint32_t start = i * chunk;
            const uint32_t length = i == workers - 1 ? count - start : chunk;
            invalid |= !convert_activation_range(src + start, dst + start, length);
        }
        return invalid == 0;
    }
#endif
    return convert_activation_range(src, dst, count);
}

static bool is_i8_weight_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_BF16;
}

static bool freerknpu_supports_mul_mat(const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (!w || !a || (w->type != GGML_TYPE_F16 && !is_i8_weight_type(w->type)) ||
            a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    if (is_i8_weight_type(w->type) && m == 1 && n * k < 262144) {
        const char * force = std::getenv("FREERKNPU_FORCE_MATMUL");
        if (!force || std::strcmp(force, "1") != 0) {
            return false;
        }
    }
    return m >= 1 && m <= UINT32_MAX && n >= 1 && n <= UINT32_MAX && k >= 1 && k <= UINT32_MAX &&
           k % ggml_blck_size(w->type) == 0 &&
           freerknpu_prefers_matmul(static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k)) &&
           a->ne[0] == k && op->ne[0] == n && op->ne[1] == m &&
           ggml_is_matrix(w) && ggml_is_matrix(a) && ggml_is_matrix(op) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(a) && ggml_is_contiguous(op);
}

static ggml_status ggml_backend_freerknpu_compute_mul_mat(freerknpu_ctx * ctx, ggml_tensor * op) {
    if (!freerknpu_supports_mul_mat(op)) {
        GGML_LOG_ERROR("FreeRKNPU: unsupported MUL_MAT configuration\n");
        return GGML_STATUS_FAILED;
    }
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    for (const ggml_tensor * t : { w, a, static_cast<const ggml_tensor *>(op) }) {
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!t->data || (buf && !ggml_backend_buffer_is_host(buf))) {
            return GGML_STATUS_FAILED;
        }
    }
    const uint32_t m = static_cast<uint32_t>(a->ne[1]), n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w->data), out_beg = reinterpret_cast<uintptr_t>(op->data);
    if (w_beg < out_beg ? (out_beg - w_beg) < ggml_nbytes(w)
                        : (w_beg - out_beg) < ggml_nbytes(op)) {
        GGML_LOG_ERROR("FreeRKNPU: weight and output buffers overlap\n");
        return GGML_STATUS_FAILED;
    }
    ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
    std::unique_lock<std::mutex> weight_lock;
    freerknpu_buf_ctx * cache = nullptr;
    if (buf && buf->buft == ggml_backend_freerknpu_buffer_type()) {
        auto * c = static_cast<freerknpu_buf_ctx *>(buf->context);
        weight_lock = std::unique_lock<std::mutex>(c->mu);
        if (ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            cache = c;
        }
    }
    const freerknpu_weight * pw = cache ? find_weight(cache, w) : nullptr;
    int rc = 0;
    if (is_i8_weight_type(w->type)) {
        std::vector<int8_t> q;
        std::vector<float> scales;
        if (!pw) {
            if (!quantize_weight_rows_i8(w, q, scales)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
            if (cache) {
                pw = prepare_weight_i8(cache, w, q.data(), scales.data());
            }
        }
        const auto * act = static_cast<const float *>(a->data);
        rc = pw ? freerknpu_matmul_prepared_i8(dev, m, act, pw, static_cast<float *>(op->data))
                : freerknpu_matmul_i8(dev, m, n, k, act, q.data(), scales.data(), static_cast<float *>(op->data));
    } else {
        const uint32_t act_count = m * k;
        if (ctx->act_buf.size() < act_count) {
            try {
                ctx->act_buf.resize(act_count);
            } catch (const std::bad_alloc &) {
                return GGML_STATUS_ALLOC_FAILED;
            }
        }
        if (!convert_activations(static_cast<const float *>(a->data), ctx->act_buf.data(), act_count)) {
            GGML_LOG_ERROR("FreeRKNPU: activation outside the finite F16 range\n");
            return GGML_STATUS_FAILED;
        }
        const auto * data = static_cast<const ggml_fp16_t *>(w->data);
        if (!pw && cache) {
            pw = prepare_weight(cache, w, data);
        }
        rc = pw ? freerknpu_matmul_prepared(dev, m, ctx->act_buf.data(), pw, static_cast<float *>(op->data))
                : freerknpu_matmul(dev, m, n, k, ctx->act_buf.data(), data, static_cast<float *>(op->data));
    }
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: matmul failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool ranges_overlap(const void * a, size_t a_len, const void * b, size_t b_len) {
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return ab < bb ? (bb - ab) < a_len : (ab - bb) < b_len;
}

static ggml_status ggml_backend_freerknpu_compute_mul_mat_group(
        freerknpu_ctx * ctx, ggml_tensor * const * ops, uint32_t count) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * a = ops[0]->src[1];
    const uint32_t m = static_cast<uint32_t>(a->ne[1]);

    const freerknpu_weight * pws[4]{};
    float * outs[4]{};
    for (uint32_t i = 0; i < count; ++i) {
        const ggml_tensor * w = ops[i]->src[0];
        pws[i] = get_or_prepare_i8_weight_tensor(w, 0, static_cast<uint32_t>(w->ne[1]));
        if (!pws[i]) {
            return GGML_STATUS_FAILED;
        }
        outs[i] = static_cast<float *>(ops[i]->data);
    }
    const int rc = freerknpu_matmul_prepared_i8_multi(dev, m, static_cast<const float *>(a->data), count, pws, outs);
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: matmul failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool can_batch_i8_mul_mat(const ggml_tensor * op) {
    if (!freerknpu_supports_mul_mat(op) || !is_i8_weight_type(op->src[0]->type)) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    for (const ggml_tensor * t : { w, a, op }) {
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!t->data || (buf && !ggml_backend_buffer_is_host(buf))) {
            return false;
        }
    }
    if (ranges_overlap(w->data, ggml_nbytes(w), op->data, ggml_nbytes(op)) ||
        ranges_overlap(a->data, ggml_nbytes(a), op->data, ggml_nbytes(op))) {
        return false;
    }
    ggml_backend_buffer_t wbuf = w->view_src ? w->view_src->buffer : w->buffer;
    return wbuf && wbuf->buft == ggml_backend_freerknpu_buffer_type() &&
           ggml_backend_buffer_get_usage(wbuf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static bool freerknpu_supports_glu(const ggml_tensor * op) {
    if (op->op != GGML_OP_GLU || !op->src[0] || op->src[0]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_glu_op gop = ggml_get_glu_op(op);
    if (gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (!ggml_is_contiguous_1(op->src[0]) || !ggml_is_contiguous_1(op)) {
        return false;
    }
    if (op->src[1]) {
        return op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_1(op->src[1]) &&
               ggml_are_same_shape(op->src[0], op) && ggml_are_same_shape(op->src[1], op);
    }
    return (op->src[0]->ne[0] & 1) == 0 && op->ne[0] == op->src[0]->ne[0] / 2 &&
           ggml_nrows(op) == ggml_nrows(op->src[0]);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t fast_rcp_f32x4(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    return vmulq_f32(r, vrecpsq_f32(d, r));
}

static inline float32x4_t fast_exp2_f32x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(125.0f)), vdupq_n_f32(-125.0f));
    int32x4_t q = vcvtnq_s32_f32(x);
    float32x4_t s = vsubq_f32(x, vcvtq_f32_s32(q));
    float32x4_t y = vfmaq_f32(vdupq_n_f32(0.0013392627006396651f), s, vdupq_n_f32(0.00015359208919107914f));
    y = vfmaq_f32(vdupq_n_f32(0.009618384763598442f), s, y);
    y = vfmaq_f32(vdupq_n_f32(0.055503472685813904f), s, y);
    y = vfmaq_f32(vdupq_n_f32(0.24022644758224487f), s, y);
    y = vfmaq_f32(vdupq_n_f32(0.6931471824645996f), s, y);
    y = vfmaq_f32(vdupq_n_f32(1.0f), s, y);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(q, 23)));
}

static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    return fast_exp2_f32x4(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
}

static inline float32x4_t fast_tanh_f32x4(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t e = fast_exp2_f32x4(vmulq_f32(vabsq_f32(x), vdupq_n_f32(-2.8853900817779268f)));
    float32x4_t t = vmulq_f32(vsubq_f32(one, e), fast_rcp_f32x4(vaddq_f32(one, e)));
    return vbslq_f32(vcltq_f32(x, zero), vnegq_f32(t), t);
}

static inline float32x4_t silu_f32x4(float32x4_t g) {
    return vmulq_f32(g, fast_rcp_f32x4(vaddq_f32(vdupq_n_f32(1.0f),
                                                 fast_exp2_f32x4(vmulq_f32(g, vdupq_n_f32(-1.4426950408889634f))))));
}

static inline float32x4_t gelu_f32x4(float32x4_t g) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t inner = vmulq_f32(vmulq_f32(vdupq_n_f32(0.7978845608028654f), g),
                                  vfmaq_f32(one, vdupq_n_f32(0.044715f), vmulq_f32(g, g)));
    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), g), vaddq_f32(one, fast_tanh_f32x4(inner)));
}
#endif

static ggml_status ggml_backend_freerknpu_compute_glu(ggml_tensor * op) {
    if (!freerknpu_supports_glu(op)) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const bool is_geglu = ggml_get_glu_op(op) == GGML_GLU_OP_GEGLU;
    const int32_t swapped = ggml_get_op_params_i32(op, 1);
    const int64_t nc = op->ne[0];
    const int64_t nr = ggml_nrows(src0);
    const char * s0_base = static_cast<const char *>(src0->data);
    const char * s1_base = static_cast<const char *>(src1 ? src1->data : src0->data);
    const size_t s0_nb1 = src0->nb[1];
    const size_t s1_nb1 = src1 ? src1->nb[1] : src0->nb[1];
    char * d_base = static_cast<char *>(op->data);
    const size_t d_nb1 = op->nb[1];
#ifdef GGML_USE_OPENMP
    #pragma omp parallel for num_threads(4) if (nr * nc >= 32768)
#endif
    for (int64_t r = 0; r < nr; ++r) {
        const float * g = reinterpret_cast<const float *>(s0_base + r * s0_nb1);
        const float * u = reinterpret_cast<const float *>(s1_base + r * s1_nb1);
        if (!src1) {
            g += swapped ? nc : 0;
            u += swapped ? 0 : nc;
        }
        float * d = reinterpret_cast<float *>(d_base + r * d_nb1);
        int64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (is_geglu) {
            for (; i + 4 <= nc; i += 4) {
                vst1q_f32(d + i, vmulq_f32(gelu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
        } else {
            for (; i + 4 <= nc; i += 4) {
                vst1q_f32(d + i, vmulq_f32(silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
        }
#endif
        for (; i < nc; ++i) {
            const float x = g[i];
            const float act = is_geglu
                ? 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)))
                : (x / (1.0f + std::exp(-x)));
            d[i] = act * u[i];
        }
    }
    return GGML_STATUS_SUCCESS;
}

#if defined(__aarch64__) && defined(__ARM_NEON)

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline float hsum_f16x8(float16x8_t v) {
    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
}
#endif

static inline void find_mask_range_8(const uint16_t * const u[8], int n_kv, int & j_lo, int & j_hi) {
    int lo = 0;
    for (; lo < n_kv; ++lo) {
        if ((u[0][lo] != 0xfc00u) | (u[1][lo] != 0xfc00u) | (u[2][lo] != 0xfc00u) | (u[3][lo] != 0xfc00u) |
            (u[4][lo] != 0xfc00u) | (u[5][lo] != 0xfc00u) | (u[6][lo] != 0xfc00u) | (u[7][lo] != 0xfc00u)) {
            break;
        }
    }
    if (lo >= n_kv) {
        j_lo = n_kv;
        j_hi = -1;
        return;
    }
    int hi = n_kv - 1;
    for (; hi >= lo; --hi) {
        if ((u[7][hi] != 0xfc00u) | (u[6][hi] != 0xfc00u) | (u[5][hi] != 0xfc00u) | (u[4][hi] != 0xfc00u) |
            (u[3][hi] != 0xfc00u) | (u[2][hi] != 0xfc00u) | (u[1][hi] != 0xfc00u) | (u[0][hi] != 0xfc00u)) {
            break;
        }
    }
    j_lo = lo;
    j_hi = hi;
}

static inline void find_mask_range_1(const uint16_t * u, int n_kv, int & j_lo, int & j_hi) {
    int lo = 0;
    while (lo < n_kv && u[lo] == 0xfc00u) {
        ++lo;
    }
    if (lo >= n_kv) {
        j_lo = n_kv;
        j_hi = -1;
        return;
    }
    int hi = n_kv - 1;
    while (hi >= lo && u[hi] == 0xfc00u) {
        --hi;
    }
    j_lo = lo;
    j_hi = hi;
}

static bool freerknpu_supports_flash_attn(const ggml_tensor * op) {
    if (op->op != GGML_OP_FLASH_ATTN_EXT || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    if (op->src[4] || op->src[5] || op->src[6] || op->src[7]) {
        return false;
    }
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * mask = op->src[3];
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != 2 || mask->ne[3] != 1)) {
        return false;
    }
    if (op->ne[3] != 1 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) {
        return false;
    }
    if (q->nb[0] != sizeof(float) || k->nb[0] != 2 || v->nb[0] != 2 || op->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t dk = k->ne[0], dv = v->ne[0];
    if (dk < 16 || (dk % 16) != 0 || dk > 512 || dv < 16 || (dv % 16) != 0 || dv > 512) {
        return false;
    }
    if (k->ne[2] <= 0 || v->ne[2] <= 0 || (q->ne[2] % k->ne[2]) != 0 || (q->ne[2] % v->ne[2]) != 0) {
        return false;
    }
    float max_bias = 0.0f;
    std::memcpy(&max_bias, reinterpret_cast<const float *>(op->op_params) + 1, sizeof(float));
    return max_bias == 0.0f;
}

static ggml_status ggml_backend_freerknpu_compute_flash_attn(freerknpu_ctx * ctx, ggml_tensor * dst) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int dk = static_cast<int>(k->ne[0]);
    const int dv = static_cast<int>(v->ne[0]);
    const int n_q = static_cast<int>(q->ne[1]);
    const int n_h = static_cast<int>(q->ne[2]);
    const int n_kv = static_cast<int>(k->ne[1]);
    const int rk2 = n_h / static_cast<int>(k->ne[2]);
    const int rv2 = n_h / static_cast<int>(v->ne[2]);
    const size_t nbk1 = k->nb[1], nbv1 = v->nb[1], nbq1 = q->nb[1], nbm1 = mask ? mask->nb[1] : 0;

    float scale = 1.0f, logit_softcap = 0.0f;
    std::memcpy(&scale, reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));
    std::memcpy(&logit_softcap, reinterpret_cast<const float *>(dst->op_params) + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    if (n_kv <= 0) {
        for (int iq = 0; iq < n_q; ++iq) {
            for (int h = 0; h < n_h; ++h) {
                std::memset(static_cast<char *>(dst->data) + size_t(iq) * dst->nb[2] + size_t(h) * dst->nb[1],
                            0, size_t(dv) * sizeof(float));
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    // Offload large prefill attention (Q*K^T and P*V) to NPU FP16 matmul.
    // GQA heads sharing the same KV head are stacked along M so K and V are packed once per group.
    if (dev && n_q >= 64 && n_kv >= 384 && (!mask || mask->ne[2] == 1)) {
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vsoft = vdupq_n_f32(logit_softcap);
        const float32x4_t vninf = vdupq_n_f32(-INFINITY);
        const float32x4_t vmthr = vdupq_n_f32(-1e30f);
        const float32x4_t vcut = vdupq_n_f32(-88.0f);
        const float32x4_t vzero = vdupq_n_f32(0.0f);

        // Compute active key range across all queries to skip NPU on short prompts (e.g. pp128 in padded KV).
        int all_jlo = 0, all_jhi = n_kv - 1;
        if (mask) {
            all_jlo = n_kv;
            all_jhi = -1;
            const char * m0 = static_cast<const char *>(mask->data);
            for (int qi = 0; qi < n_q; ++qi) {
                const uint16_t * mu = reinterpret_cast<const uint16_t *>(m0 + size_t(qi) * nbm1);
                int lo, hi;
                find_mask_range_1(mu, n_kv, lo, hi);
                if (lo < all_jlo) {
                    all_jlo = lo;
                }
                if (hi > all_jhi) {
                    all_jhi = hi;
                }
            }
        }
        const int all_jlen = all_jhi >= all_jlo ? (all_jhi - all_jlo + 1) : 0;

        auto & q_f16 = ctx->fa_q;
        auto & k_tmp = ctx->fa_k;
        auto & p_f16 = ctx->fa_p;
        auto & vt_f16 = ctx->fa_vt;
        auto & s_f32 = ctx->fa_s;
        auto & o_f32 = ctx->fa_o;
        bool npu_ok = (all_jlen >= 384);

        for (int ha = 0; ha < n_h && npu_ok;) {
            const int ik2 = ha / rk2, iv2 = ha / rv2;
            int hb = ha + 1;
            while (hb < n_h && hb / rk2 == ik2 && hb / rv2 == iv2) {
                ++hb;
            }
            const int gh = hb - ha;
            const char * k_head = static_cast<const char *>(k->data) + size_t(ik2) * k->nb[2];
            const char * v_head = static_cast<const char *>(v->data) + size_t(iv2) * v->nb[2];
            const bool k_contig = (nbk1 == size_t(dk) * sizeof(uint16_t));

            // Keep S_f32 + P_f16 (~2.25 MiB) inside the 3 MiB L3 cache and <= 512 rows (one NPU batch)
            // while skipping masked-out future keys per query block.
            const int max_m_by_l3 = std::max(128, int((1536u << 10) / (size_t(n_kv) * sizeof(float))));
            const int m_limit = std::min(512, max_m_by_l3);
            const int bq_step = std::max(1, std::min(n_q, m_limit / gh));

            for (int iq0 = 0; iq0 < n_q && npu_ok; iq0 += bq_step) {
                const int bq = std::min(bq_step, n_q - iq0);
                int j_lo = 0, j_hi = n_kv - 1;
                if (mask) {
                    j_lo = n_kv;
                    j_hi = -1;
                    const char * m0 = static_cast<const char *>(mask->data);
                    for (int qi = 0; qi < bq; ++qi) {
                        const uint16_t * mu = reinterpret_cast<const uint16_t *>(m0 + size_t(iq0 + qi) * nbm1);
                        int lo, hi;
                        find_mask_range_1(mu, n_kv, lo, hi);
                        if (lo < j_lo) {
                            j_lo = lo;
                        }
                        if (hi > j_hi) {
                            j_hi = hi;
                        }
                    }
                }
                if (j_hi < j_lo) {
                    for (int h = ha; h < hb; ++h) {
                        for (int qi = 0; qi < bq; ++qi) {
                            std::memset(static_cast<char *>(dst->data) + size_t(iq0 + qi) * dst->nb[2] +
                                        size_t(h) * dst->nb[1], 0, size_t(dv) * sizeof(float));
                        }
                    }
                    continue;
                }
                const int j_len = j_hi - j_lo + 1;
                const uint32_t m_mat = static_cast<uint32_t>(gh * bq);
                if (!freerknpu_supports_matmul(m_mat, static_cast<uint32_t>(j_len), static_cast<uint32_t>(dk)) ||
                    !freerknpu_supports_matmul(m_mat, static_cast<uint32_t>(dv), static_cast<uint32_t>(j_len))) {
                    npu_ok = false;
                    break;
                }

                try {
                    q_f16.resize(size_t(m_mat) * dk);
                    s_f32.resize(size_t(m_mat) * j_len);
                    p_f16.resize(size_t(m_mat) * j_len);
                    vt_f16.resize(size_t(dv) * j_len);
                    o_f32.resize(size_t(m_mat) * dv);
                    if (!k_contig) {
                        k_tmp.resize(size_t(j_len) * dk);
                    }
                } catch (const std::bad_alloc &) {
                    npu_ok = false;
                    break;
                }

                // Pack scaled Q [gh, bq, dk] -> FP16.
#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(4) if (size_t(m_mat) * dk >= 32768)
#endif
                for (uint32_t r = 0; r < m_mat; ++r) {
                    const int u = int(r) / bq;
                    const int qi = int(r) % bq;
                    const float * qs = reinterpret_cast<const float *>(
                        static_cast<const char *>(q->data) + size_t(ha + u) * q->nb[2] + size_t(iq0 + qi) * nbq1);
                    uint16_t * qd = q_f16.data() + size_t(r) * dk;
                    for (int d = 0; d < dk; d += 8) {
                        float32x4_t v0 = vmulq_f32(vld1q_f32(qs + d + 0), vscale);
                        float32x4_t v1 = vmulq_f32(vld1q_f32(qs + d + 4), vscale);
                        vst1q_u16(qd + d, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1))));
                    }
                }

                const uint16_t * k_ptr = nullptr;
                if (k_contig) {
                    k_ptr = reinterpret_cast<const uint16_t *>(k_head + size_t(j_lo) * nbk1);
                } else {
                    for (int jj = 0; jj < j_len; ++jj) {
                        std::memcpy(k_tmp.data() + size_t(jj) * dk, k_head + size_t(j_lo + jj) * nbk1,
                                    size_t(dk) * sizeof(uint16_t));
                    }
                    k_ptr = k_tmp.data();
                }

                if (freerknpu_matmul(dev, m_mat, static_cast<uint32_t>(j_len), static_cast<uint32_t>(dk),
                                     q_f16.data(), k_ptr, s_f32.data()) != 0) {
                    npu_ok = false;
                    break;
                }

                // Softmax S_f32 -> P_f16 + transpose V [j_len, dv] -> Vt_f16 [dv, j_len].
                const char * m0 = mask ? static_cast<const char *>(mask->data) : nullptr;
#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(4) if (size_t(m_mat) * j_len >= 32768)
#endif
                for (uint32_t r = 0; r < m_mat; ++r) {
                    const int qi = int(r) % bq;
                    float * s = s_f32.data() + size_t(r) * j_len;
                    uint16_t * p = p_f16.data() + size_t(r) * j_len;
                    const float16_t * mq = m0 ? (reinterpret_cast<const float16_t *>(m0 + size_t(iq0 + qi) * nbm1) + j_lo)
                                              : nullptr;
                    float32x4_t vmx = vninf;
                    int jj = 0;
                    if (mq) {
                        for (; jj + 4 <= j_len; jj += 4) {
                            float32x4_t sv = vld1q_f32(s + jj);
                            if (logit_softcap != 0.0f) {
                                sv = vmulq_f32(vsoft, fast_tanh_f32x4(sv));
                            }
                            float32x4_t mv = vcvt_f32_f16(vld1_f16(mq + jj));
                            float32x4_t vq = vbslq_f32(vcleq_f32(mv, vmthr), vninf, vaddq_f32(sv, mv));
                            vst1q_f32(s + jj, vq);
                            vmx = vmaxq_f32(vmx, vq);
                        }
                        float mx = vmaxvq_f32(vmx);
                        for (; jj < j_len; ++jj) {
                            float sv = logit_softcap != 0.0f ? logit_softcap * std::tanh(s[jj]) : s[jj];
                            float mv = static_cast<float>(mq[jj]);
                            float vq = (mv <= -1e30f) ? -INFINITY : (sv + mv);
                            s[jj] = vq;
                            if (vq > mx) {
                                mx = vq;
                            }
                        }
                        vmx = vdupq_n_f32(mx);
                    } else {
                        for (; jj + 4 <= j_len; jj += 4) {
                            float32x4_t sv = vld1q_f32(s + jj);
                            if (logit_softcap != 0.0f) {
                                sv = vmulq_f32(vsoft, fast_tanh_f32x4(sv));
                                vst1q_f32(s + jj, sv);
                            }
                            vmx = vmaxq_f32(vmx, sv);
                        }
                        float mx = vmaxvq_f32(vmx);
                        for (; jj < j_len; ++jj) {
                            if (logit_softcap != 0.0f) {
                                s[jj] = logit_softcap * std::tanh(s[jj]);
                            }
                            if (s[jj] > mx) {
                                mx = s[jj];
                            }
                        }
                        vmx = vdupq_n_f32(mx);
                    }
                    const float mx = vgetq_lane_f32(vmx, 0);
                    if (!std::isfinite(mx)) {
                        std::memset(p, 0, size_t(j_len) * sizeof(uint16_t));
                        continue;
                    }
                    float32x4_t vsum = vzero;
                    jj = 0;
                    for (; jj + 4 <= j_len; jj += 4) {
                        float32x4_t x = vsubq_f32(vld1q_f32(s + jj), vmx);
                        float32x4_t e = vbslq_f32(vcgtq_f32(x, vcut), fast_exp_f32x4(x), vzero);
                        vst1q_f32(s + jj, e);
                        vsum = vaddq_f32(vsum, e);
                    }
                    float sum = vaddvq_f32(vsum);
                    for (; jj < j_len; ++jj) {
                        float e = (s[jj] - mx > -88.0f) ? std::exp(s[jj] - mx) : 0.0f;
                        s[jj] = e;
                        sum += e;
                    }
                    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    const float32x4_t vinv = vdupq_n_f32(inv_s);
                    jj = 0;
                    for (; jj + 8 <= j_len; jj += 8) {
                        float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vld1q_f32(s + jj + 0), vinv));
                        float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vld1q_f32(s + jj + 4), vinv));
                        vst1q_u16(p + jj, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                    }
                    for (; jj < j_len; ++jj) {
                        p[jj] = ggml_compute_fp32_to_fp16(s[jj] * inv_s);
                    }
                }

#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(4) if (size_t(dv) * j_len >= 32768)
#endif
                for (int d0 = 0; d0 < dv; d0 += 8) {
                    int jj = 0;
                    for (; jj + 8 <= j_len; jj += 8) {
                        uint16x8_t r0 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 0) * nbv1) + d0);
                        uint16x8_t r1 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 1) * nbv1) + d0);
                        uint16x8_t r2 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 2) * nbv1) + d0);
                        uint16x8_t r3 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 3) * nbv1) + d0);
                        uint16x8_t r4 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 4) * nbv1) + d0);
                        uint16x8_t r5 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 5) * nbv1) + d0);
                        uint16x8_t r6 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 6) * nbv1) + d0);
                        uint16x8_t r7 = vld1q_u16(reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj + 7) * nbv1) + d0);
                        uint16x8_t t0 = vtrn1q_u16(r0, r1), t1 = vtrn2q_u16(r0, r1);
                        uint16x8_t t2 = vtrn1q_u16(r2, r3), t3 = vtrn2q_u16(r2, r3);
                        uint16x8_t t4 = vtrn1q_u16(r4, r5), t5 = vtrn2q_u16(r4, r5);
                        uint16x8_t t6 = vtrn1q_u16(r6, r7), t7 = vtrn2q_u16(r6, r7);
                        uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
                        uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
                        uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
                        uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
                        uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
                        uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
                        uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
                        uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
                        uint64x2_t c[8] = {
                            vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)),
                            vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)),
                            vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)),
                            vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)),
                            vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)),
                            vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)),
                            vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)),
                            vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)),
                        };
                        for (int k8 = 0; k8 < 8; ++k8) {
                            vst1q_u16(vt_f16.data() + size_t(d0 + k8) * j_len + jj, vreinterpretq_u16_u64(c[k8]));
                        }
                    }
                    for (; jj < j_len; ++jj) {
                        const uint16_t * vj = reinterpret_cast<const uint16_t *>(v_head + size_t(j_lo + jj) * nbv1) + d0;
                        for (int k8 = 0; k8 < 8; ++k8) {
                            vt_f16[size_t(d0 + k8) * j_len + jj] = vj[k8];
                        }
                    }
                }

                if (freerknpu_matmul(dev, m_mat, static_cast<uint32_t>(dv), static_cast<uint32_t>(j_len),
                                     p_f16.data(), vt_f16.data(), o_f32.data()) != 0) {
                    npu_ok = false;
                    break;
                }

                for (uint32_t r = 0; r < m_mat; ++r) {
                    const int u = int(r) / bq;
                    const int qi = int(r) % bq;
                    std::memcpy(static_cast<char *>(dst->data) + size_t(iq0 + qi) * dst->nb[2] +
                                size_t(ha + u) * dst->nb[1],
                                o_f32.data() + size_t(r) * dv, size_t(dv) * sizeof(float));
                }
            }
            ha = hb;
        }
        if (npu_ok) {
            return GGML_STATUS_SUCCESS;
        }
    }

    const int n_blk = n_q / 8;
    const bool shared_mask = (mask != nullptr && mask->ne[2] == 1);
    int blk_lo_s[64], blk_hi_s[64];
    std::vector<int> blk_lo_v, blk_hi_v;
    int * blk_lo = blk_lo_s, * blk_hi = blk_hi_s;
    if (shared_mask && n_blk > 0) {
        if (n_blk > 64) {
            blk_lo_v.resize(size_t(n_blk));
            blk_hi_v.resize(size_t(n_blk));
            blk_lo = blk_lo_v.data();
            blk_hi = blk_hi_v.data();
        }
        const char * m0 = static_cast<const char *>(mask->data);
        for (int b = 0; b < n_blk; ++b) {
            const uint16_t * mp[8];
            for (int qi = 0; qi < 8; ++qi) {
                mp[qi] = reinterpret_cast<const uint16_t *>(m0 + size_t(b * 8 + qi) * nbm1);
            }
            find_mask_range_8(mp, n_kv, blk_lo[b], blk_hi[b]);
        }
    }

    const bool par = (n_q >= 8 || (n_q > 1 && int64_t(n_h) * n_kv * dk >= 262144) ||
                      (n_q == 1 && int64_t(n_h) * n_kv * dk >= 524288));
    const int n_workers = par ? std::min(4, n_h) : 1;

    auto run_worker = [&](int tid, int nw) {
        const int h_first = n_h * tid / nw;
        const int h_last = n_h * (tid + 1) / nw;

        alignas(16) float sc_stack[8 * 512];
        alignas(16) float16_t sc16_stack[4 * 512 * 8];
        std::vector<float> sc_heap;
        std::vector<float16_t> sc16_heap;
        float * sc_buf = sc_stack;
        float16_t * sc16_buf = sc16_stack;
        if (n_kv > 512) {
            sc_heap.resize(size_t(8) * n_kv);
            sc16_heap.resize(size_t(n_kv) * 8);
            sc_buf = sc_heap.data();
            sc16_buf = sc16_heap.data();
        }

        const float32x4_t vsoft = vdupq_n_f32(logit_softcap);

        for (int ha = h_first; ha < h_last;) {
            const int ik2 = ha / rk2, iv2 = ha / rv2;
            int hb = ha + 1;
            while (hb < h_last && hb / rk2 == ik2 && hb / rv2 == iv2) {
                ++hb;
            }
            const char * k_head = static_cast<const char *>(k->data) + size_t(ik2) * k->nb[2];
            const char * v_head = static_cast<const char *>(v->data) + size_t(iv2) * v->nb[2];

            int iq0 = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vscale = vdupq_n_f32(scale);
            const float32x4_t vninf = vdupq_n_f32(-INFINITY);
            const float32x4_t vmthr = vdupq_n_f32(-1e30f);
            const int g_step = (n_kv <= 512) ? 4 : 1;
            for (int b = 0; b < n_blk; ++b, iq0 += 8) {
                for (int hg = ha; hg < hb; hg += g_step) {
                    const int hg_end = std::min(hb, hg + g_step);
                    int g_jlo[4], g_jhi[4];
                    for (int h = hg; h < hg_end; ++h) {
                        const int slot = h - hg;
                        float16_t * sc16_h = sc16_buf + size_t(slot) * 512 * 8;
                        const char * q_head = static_cast<const char *>(q->data) + size_t(h) * q->nb[2];
                        const char * m_head = mask ? (static_cast<const char *>(mask->data) +
                                                      size_t(h % mask->ne[2]) * mask->nb[2])
                                                   : nullptr;
                        const float16_t * mp[8];
                        const uint16_t * mpu[8];
                        for (int qi = 0; qi < 8; ++qi) {
                            mp[qi] = m_head ? reinterpret_cast<const float16_t *>(m_head + size_t(iq0 + qi) * nbm1) : nullptr;
                            mpu[qi] = reinterpret_cast<const uint16_t *>(mp[qi]);
                        }
                        int j_lo = 0, j_hi = n_kv - 1;
                        if (shared_mask) {
                            j_lo = blk_lo[b];
                            j_hi = blk_hi[b];
                        } else if (m_head) {
                            find_mask_range_8(mpu, n_kv, j_lo, j_hi);
                        }
                        g_jlo[slot] = j_lo;
                        g_jhi[slot] = j_hi;
                        if (j_hi < j_lo) {
                            for (int qi = 0; qi < 8; ++qi) {
                                std::memset(static_cast<char *>(dst->data) + size_t(iq0 + qi) * dst->nb[2] +
                                            size_t(h) * dst->nb[1], 0, size_t(dv) * sizeof(float));
                            }
                            continue;
                        }
                        const int j_len = j_hi - j_lo + 1;
                        alignas(16) float16_t qh[8][512];
                        for (int qi = 0; qi < 8; ++qi) {
                            const float * qs = reinterpret_cast<const float *>(q_head + size_t(iq0 + qi) * nbq1);
                            for (int d = 0; d < dk; d += 4) {
                                vst1_f16(qh[qi] + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vscale)));
                            }
                        }
                        for (int jj = 0; jj < j_len; jj += 2) {
                            const int j = j_lo + jj;
                            const bool two = (jj + 1 < j_len);
                            const float16_t * kj0 = reinterpret_cast<const float16_t *>(k_head + size_t(j) * nbk1);
                            const float16_t * kj1 = two ? reinterpret_cast<const float16_t *>(k_head + size_t(j + 1) * nbk1) : nullptr;
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                            float16x8_t a4 = vdupq_n_f16(0), a5 = vdupq_n_f16(0), a6 = vdupq_n_f16(0), a7 = vdupq_n_f16(0);
                            if (two) {
                                float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0), b2 = vdupq_n_f16(0), b3 = vdupq_n_f16(0);
                                float16x8_t b4 = vdupq_n_f16(0), b5 = vdupq_n_f16(0), b6 = vdupq_n_f16(0), b7 = vdupq_n_f16(0);
                                for (int d = 0; d < dk; d += 8) {
                                    const float16x8_t kv0 = vld1q_f16(kj0 + d), kv1 = vld1q_f16(kj1 + d);
                                    float16x8_t qv;
                                    qv = vld1q_f16(qh[0] + d); a0 = vfmaq_f16(a0, qv, kv0); b0 = vfmaq_f16(b0, qv, kv1);
                                    qv = vld1q_f16(qh[1] + d); a1 = vfmaq_f16(a1, qv, kv0); b1 = vfmaq_f16(b1, qv, kv1);
                                    qv = vld1q_f16(qh[2] + d); a2 = vfmaq_f16(a2, qv, kv0); b2 = vfmaq_f16(b2, qv, kv1);
                                    qv = vld1q_f16(qh[3] + d); a3 = vfmaq_f16(a3, qv, kv0); b3 = vfmaq_f16(b3, qv, kv1);
                                    qv = vld1q_f16(qh[4] + d); a4 = vfmaq_f16(a4, qv, kv0); b4 = vfmaq_f16(b4, qv, kv1);
                                    qv = vld1q_f16(qh[5] + d); a5 = vfmaq_f16(a5, qv, kv0); b5 = vfmaq_f16(b5, qv, kv1);
                                    qv = vld1q_f16(qh[6] + d); a6 = vfmaq_f16(a6, qv, kv0); b6 = vfmaq_f16(b6, qv, kv1);
                                    qv = vld1q_f16(qh[7] + d); a7 = vfmaq_f16(a7, qv, kv0); b7 = vfmaq_f16(b7, qv, kv1);
                                }
                                sc_buf[size_t(0) * n_kv + jj] = hsum_f16x8(a0); sc_buf[size_t(1) * n_kv + jj] = hsum_f16x8(a1);
                                sc_buf[size_t(2) * n_kv + jj] = hsum_f16x8(a2); sc_buf[size_t(3) * n_kv + jj] = hsum_f16x8(a3);
                                sc_buf[size_t(4) * n_kv + jj] = hsum_f16x8(a4); sc_buf[size_t(5) * n_kv + jj] = hsum_f16x8(a5);
                                sc_buf[size_t(6) * n_kv + jj] = hsum_f16x8(a6); sc_buf[size_t(7) * n_kv + jj] = hsum_f16x8(a7);
                                sc_buf[size_t(0) * n_kv + jj + 1] = hsum_f16x8(b0); sc_buf[size_t(1) * n_kv + jj + 1] = hsum_f16x8(b1);
                                sc_buf[size_t(2) * n_kv + jj + 1] = hsum_f16x8(b2); sc_buf[size_t(3) * n_kv + jj + 1] = hsum_f16x8(b3);
                                sc_buf[size_t(4) * n_kv + jj + 1] = hsum_f16x8(b4); sc_buf[size_t(5) * n_kv + jj + 1] = hsum_f16x8(b5);
                                sc_buf[size_t(6) * n_kv + jj + 1] = hsum_f16x8(b6); sc_buf[size_t(7) * n_kv + jj + 1] = hsum_f16x8(b7);
                            } else {
                                for (int d = 0; d < dk; d += 8) {
                                    const float16x8_t kv0 = vld1q_f16(kj0 + d);
                                    a0 = vfmaq_f16(a0, vld1q_f16(qh[0] + d), kv0); a1 = vfmaq_f16(a1, vld1q_f16(qh[1] + d), kv0);
                                    a2 = vfmaq_f16(a2, vld1q_f16(qh[2] + d), kv0); a3 = vfmaq_f16(a3, vld1q_f16(qh[3] + d), kv0);
                                    a4 = vfmaq_f16(a4, vld1q_f16(qh[4] + d), kv0); a5 = vfmaq_f16(a5, vld1q_f16(qh[5] + d), kv0);
                                    a6 = vfmaq_f16(a6, vld1q_f16(qh[6] + d), kv0); a7 = vfmaq_f16(a7, vld1q_f16(qh[7] + d), kv0);
                                }
                                sc_buf[size_t(0) * n_kv + jj] = hsum_f16x8(a0); sc_buf[size_t(1) * n_kv + jj] = hsum_f16x8(a1);
                                sc_buf[size_t(2) * n_kv + jj] = hsum_f16x8(a2); sc_buf[size_t(3) * n_kv + jj] = hsum_f16x8(a3);
                                sc_buf[size_t(4) * n_kv + jj] = hsum_f16x8(a4); sc_buf[size_t(5) * n_kv + jj] = hsum_f16x8(a5);
                                sc_buf[size_t(6) * n_kv + jj] = hsum_f16x8(a6); sc_buf[size_t(7) * n_kv + jj] = hsum_f16x8(a7);
                            }
                        }

                        float inv_s[8];
                        for (int qi = 0; qi < 8; ++qi) {
                            float * s = sc_buf + size_t(qi) * n_kv;
                            float32x4_t vmx = vninf;
                            int jj = 0;
                            if (mp[qi]) {
                                const float16_t * mq = mp[qi] + j_lo;
                                for (; jj + 4 <= j_len; jj += 4) {
                                    float32x4_t sv = vld1q_f32(s + jj);
                                    if (logit_softcap != 0.0f) {
                                        sv = vmulq_f32(vsoft, fast_tanh_f32x4(sv));
                                    }
                                    float32x4_t mv = vcvt_f32_f16(vld1_f16(mq + jj));
                                    float32x4_t vq = vbslq_f32(vcleq_f32(mv, vmthr), vninf, vaddq_f32(sv, mv));
                                    vst1q_f32(s + jj, vq);
                                    vmx = vmaxq_f32(vmx, vq);
                                }
                                float mx = vmaxvq_f32(vmx);
                                for (; jj < j_len; ++jj) {
                                    float sv = s[jj];
                                    if (logit_softcap != 0.0f) {
                                        sv = logit_softcap * std::tanh(sv);
                                    }
                                    float mv = static_cast<float>(mq[jj]);
                                    float vq = (mv <= -1e30f) ? -INFINITY : (sv + mv);
                                    s[jj] = vq;
                                    if (vq > mx) {
                                        mx = vq;
                                    }
                                }
                                vmx = vdupq_n_f32(mx);
                            } else {
                                for (; jj + 4 <= j_len; jj += 4) {
                                    float32x4_t sv = vld1q_f32(s + jj);
                                    if (logit_softcap != 0.0f) {
                                        sv = vmulq_f32(vsoft, fast_tanh_f32x4(sv));
                                        vst1q_f32(s + jj, sv);
                                    }
                                    vmx = vmaxq_f32(vmx, sv);
                                }
                                float mx = vmaxvq_f32(vmx);
                                for (; jj < j_len; ++jj) {
                                    if (logit_softcap != 0.0f) {
                                        s[jj] = logit_softcap * std::tanh(s[jj]);
                                    }
                                    if (s[jj] > mx) {
                                        mx = s[jj];
                                    }
                                }
                                vmx = vdupq_n_f32(mx);
                            }
                            const float mx = vgetq_lane_f32(vmx, 0);
                            if (!std::isfinite(mx)) {
                                std::memset(s, 0, size_t(j_len) * sizeof(float));
                                inv_s[qi] = 0.0f;
                                continue;
                            }
                            float32x4_t vsum = vdupq_n_f32(0.0f);
                            const float32x4_t vcut = vdupq_n_f32(-88.0f), vzero = vdupq_n_f32(0.0f);
                            jj = 0;
                            for (; jj + 4 <= j_len; jj += 4) {
                                float32x4_t x = vsubq_f32(vld1q_f32(s + jj), vmx);
                                float32x4_t e = vbslq_f32(vcgtq_f32(x, vcut), fast_exp_f32x4(x), vzero);
                                vst1q_f32(s + jj, e);
                                vsum = vaddq_f32(vsum, e);
                            }
                            float sum = vaddvq_f32(vsum);
                            for (; jj < j_len; ++jj) {
                                float e = (s[jj] - mx > -88.0f) ? std::exp(s[jj] - mx) : 0.0f;
                                s[jj] = e;
                                sum += e;
                            }
                            inv_s[qi] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        }

                        const float32x4_t vi0 = vdupq_n_f32(inv_s[0]), vi1 = vdupq_n_f32(inv_s[1]);
                        const float32x4_t vi2 = vdupq_n_f32(inv_s[2]), vi3 = vdupq_n_f32(inv_s[3]);
                        const float32x4_t vi4 = vdupq_n_f32(inv_s[4]), vi5 = vdupq_n_f32(inv_s[5]);
                        const float32x4_t vi6 = vdupq_n_f32(inv_s[6]), vi7 = vdupq_n_f32(inv_s[7]);
                        int jj = 0;
                        for (; jj + 4 <= j_len; jj += 4) {
                            float16x4_t r0 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(0) * n_kv + jj), vi0));
                            float16x4_t r1 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(1) * n_kv + jj), vi1));
                            float16x4_t r2 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(2) * n_kv + jj), vi2));
                            float16x4_t r3 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(3) * n_kv + jj), vi3));
                            float16x4_t r4 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(4) * n_kv + jj), vi4));
                            float16x4_t r5 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(5) * n_kv + jj), vi5));
                            float16x4_t r6 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(6) * n_kv + jj), vi6));
                            float16x4_t r7 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + size_t(7) * n_kv + jj), vi7));
                            float16x4x2_t t01 = vzip_f16(r0, r1), t23 = vzip_f16(r2, r3);
                            float16x4x2_t t45 = vzip_f16(r4, r5), t67 = vzip_f16(r6, r7);
                            uint32x2x2_t u0a = vzip_u32(vreinterpret_u32_f16(t01.val[0]), vreinterpret_u32_f16(t23.val[0]));
                            uint32x2x2_t u1a = vzip_u32(vreinterpret_u32_f16(t45.val[0]), vreinterpret_u32_f16(t67.val[0]));
                            uint32x2x2_t u0b = vzip_u32(vreinterpret_u32_f16(t01.val[1]), vreinterpret_u32_f16(t23.val[1]));
                            uint32x2x2_t u1b = vzip_u32(vreinterpret_u32_f16(t45.val[1]), vreinterpret_u32_f16(t67.val[1]));
                            vst1q_f16(sc16_h + size_t(jj + 0) * 8, vcombine_f16(vreinterpret_f16_u32(u0a.val[0]), vreinterpret_f16_u32(u1a.val[0])));
                            vst1q_f16(sc16_h + size_t(jj + 1) * 8, vcombine_f16(vreinterpret_f16_u32(u0a.val[1]), vreinterpret_f16_u32(u1a.val[1])));
                            vst1q_f16(sc16_h + size_t(jj + 2) * 8, vcombine_f16(vreinterpret_f16_u32(u0b.val[0]), vreinterpret_f16_u32(u1b.val[0])));
                            vst1q_f16(sc16_h + size_t(jj + 3) * 8, vcombine_f16(vreinterpret_f16_u32(u0b.val[1]), vreinterpret_f16_u32(u1b.val[1])));
                        }
                        for (; jj < j_len; ++jj) {
                            for (int qi = 0; qi < 8; ++qi) {
                                sc16_h[size_t(jj) * 8 + qi] = static_cast<float16_t>(sc_buf[size_t(qi) * n_kv + jj] * inv_s[qi]);
                            }
                        }
                    }

                    for (int h = hg; h < hg_end; ++h) {
                        const int slot = h - hg;
                        const int j_lo = g_jlo[slot], j_hi = g_jhi[slot];
                        if (j_hi < j_lo) {
                            continue;
                        }
                        const int j_len = j_hi - j_lo + 1;
                        const float16_t * sc16_h = sc16_buf + size_t(slot) * 512 * 8;
                        for (int d0 = 0; d0 < dv; d0 += 16) {
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                            float16x8_t a4 = vdupq_n_f16(0), a5 = vdupq_n_f16(0), a6 = vdupq_n_f16(0), a7 = vdupq_n_f16(0);
                            float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0), b2 = vdupq_n_f16(0), b3 = vdupq_n_f16(0);
                            float16x8_t b4 = vdupq_n_f16(0), b5 = vdupq_n_f16(0), b6 = vdupq_n_f16(0), b7 = vdupq_n_f16(0);
                            for (int kjj = 0; kjj < j_len; ++kjj) {
                                const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1) + d0;
                                const float16x8_t vp = vld1q_f16(sc16_h + size_t(kjj) * 8);
                                const float16x8_t vv0 = vld1q_f16(vj), vv1 = vld1q_f16(vj + 8);
                                a0 = vfmaq_laneq_f16(a0, vv0, vp, 0); b0 = vfmaq_laneq_f16(b0, vv1, vp, 0);
                                a1 = vfmaq_laneq_f16(a1, vv0, vp, 1); b1 = vfmaq_laneq_f16(b1, vv1, vp, 1);
                                a2 = vfmaq_laneq_f16(a2, vv0, vp, 2); b2 = vfmaq_laneq_f16(b2, vv1, vp, 2);
                                a3 = vfmaq_laneq_f16(a3, vv0, vp, 3); b3 = vfmaq_laneq_f16(b3, vv1, vp, 3);
                                a4 = vfmaq_laneq_f16(a4, vv0, vp, 4); b4 = vfmaq_laneq_f16(b4, vv1, vp, 4);
                                a5 = vfmaq_laneq_f16(a5, vv0, vp, 5); b5 = vfmaq_laneq_f16(b5, vv1, vp, 5);
                                a6 = vfmaq_laneq_f16(a6, vv0, vp, 6); b6 = vfmaq_laneq_f16(b6, vv1, vp, 6);
                                a7 = vfmaq_laneq_f16(a7, vv0, vp, 7); b7 = vfmaq_laneq_f16(b7, vv1, vp, 7);
                            }
                            const float16x8_t as[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
                            const float16x8_t bs[8] = { b0, b1, b2, b3, b4, b5, b6, b7 };
                            for (int qi = 0; qi < 8; ++qi) {
                                float * oi = reinterpret_cast<float *>(
                                    static_cast<char *>(dst->data) + size_t(iq0 + qi) * dst->nb[2] + size_t(h) * dst->nb[1]) + d0;
                                vst1q_f32(oi +  0, vcvt_f32_f16(vget_low_f16(as[qi])));
                                vst1q_f32(oi +  4, vcvt_f32_f16(vget_high_f16(as[qi])));
                                vst1q_f32(oi +  8, vcvt_f32_f16(vget_low_f16(bs[qi])));
                                vst1q_f32(oi + 12, vcvt_f32_f16(vget_high_f16(bs[qi])));
                            }
                        }
                    }
                }
            }
#endif

            for (int iq = iq0; iq < n_q; ++iq) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                if ((!mask || mask->ne[2] == 1) && (hb - ha) >= 2) {
                    const float16_t * mp = mask ? reinterpret_cast<const float16_t *>(
                        static_cast<const char *>(mask->data) + size_t(iq) * nbm1) : nullptr;
                    const uint16_t * mu = reinterpret_cast<const uint16_t *>(mp);
                    int j_lo = 0, j_hi = n_kv - 1;
                    if (mu) {
                        find_mask_range_1(mu, n_kv, j_lo, j_hi);
                    }
                    if (j_hi < j_lo) {
                        for (int h = ha; h < hb; ++h) {
                            std::memset(static_cast<char *>(dst->data) + size_t(iq) * dst->nb[2] + size_t(h) * dst->nb[1],
                                        0, size_t(dv) * sizeof(float));
                        }
                        continue;
                    }
                    const int j_len = j_hi - j_lo + 1;
                    const float32x4_t vs = vdupq_n_f32(scale);
                    for (int hg = ha; hg < hb; hg += 8) {
                        const int gh = std::min(8, hb - hg);
                        alignas(16) float16_t qh[8][512];
                        float mx[8];
                        for (int u = 0; u < gh; ++u) {
                            mx[u] = -INFINITY;
                            const float * qs = reinterpret_cast<const float *>(
                                static_cast<const char *>(q->data) + size_t(hg + u) * q->nb[2] + size_t(iq) * nbq1);
                            for (int d = 0; d < dk; d += 4) {
                                vst1_f16(qh[u] + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vs)));
                            }
                        }
                        for (int jj = 0; jj < j_len; ++jj) {
                            const int j = j_lo + jj;
                            if (mu && mu[j] == 0xfc00u) {
                                for (int u = 0; u < gh; ++u) {
                                    sc_buf[size_t(u) * n_kv + jj] = -INFINITY;
                                }
                                continue;
                            }
                            const float16_t * kj = reinterpret_cast<const float16_t *>(k_head + size_t(j) * nbk1);
                            const float mv = mp ? static_cast<float>(mp[j]) : 0.0f;
                            float16x8_t a0[8], a1[8];
                            for (int u = 0; u < gh; ++u) {
                                a0[u] = vdupq_n_f16(0);
                                a1[u] = vdupq_n_f16(0);
                            }
                            for (int d = 0; d < dk; d += 16) {
                                const float16x8_t kv0 = vld1q_f16(kj + d), kv1 = vld1q_f16(kj + d + 8);
                                for (int u = 0; u < gh; ++u) {
                                    a0[u] = vfmaq_f16(a0[u], vld1q_f16(qh[u] + d), kv0);
                                    a1[u] = vfmaq_f16(a1[u], vld1q_f16(qh[u] + d + 8), kv1);
                                }
                            }
                            for (int u = 0; u < gh; ++u) {
                                float dot = hsum_f16x8(vaddq_f16(a0[u], a1[u]));
                                if (logit_softcap != 0.0f) {
                                    dot = logit_softcap * std::tanh(dot);
                                }
                                float vq = dot + mv;
                                sc_buf[size_t(u) * n_kv + jj] = vq;
                                if (vq > mx[u]) {
                                    mx[u] = vq;
                                }
                            }
                        }
                        float inv_s[8] = {};
                        const float32x4_t vcut = vdupq_n_f32(-88.0f), vzero = vdupq_n_f32(0.0f);
                        for (int u = 0; u < gh; ++u) {
                            float * s = sc_buf + size_t(u) * n_kv;
                            if (!std::isfinite(mx[u])) {
                                std::memset(s, 0, size_t(j_len) * sizeof(float));
                                continue;
                            }
                            float32x4_t vsum = vdupq_n_f32(0.0f), vmx = vdupq_n_f32(mx[u]);
                            int jj = 0;
                            for (; jj + 4 <= j_len; jj += 4) {
                                float32x4_t x = vsubq_f32(vld1q_f32(s + jj), vmx);
                                float32x4_t e = vbslq_f32(vcgtq_f32(x, vcut), fast_exp_f32x4(x), vzero);
                                vst1q_f32(s + jj, e);
                                vsum = vaddq_f32(vsum, e);
                            }
                            float sum = vaddvq_f32(vsum);
                            for (; jj < j_len; ++jj) {
                                float e = (s[jj] - mx[u] > -88.0f) ? std::exp(s[jj] - mx[u]) : 0.0f;
                                s[jj] = e;
                                sum += e;
                            }
                            inv_s[u] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        }
                        for (int jj = 0; jj < j_len; ++jj) {
                            float16_t * p8 = sc16_buf + size_t(jj) * 8;
                            for (int u = 0; u < gh; ++u) {
                                p8[u] = static_cast<float16_t>(sc_buf[size_t(u) * n_kv + jj] * inv_s[u]);
                            }
                            for (int u = gh; u < 8; ++u) {
                                p8[u] = static_cast<float16_t>(0.0f);
                            }
                        }
                        for (int d0 = 0; d0 < dv; d0 += 16) {
                            float16x8_t b0[8], b1[8];
                            for (int u = 0; u < gh; ++u) {
                                b0[u] = vdupq_n_f16(0);
                                b1[u] = vdupq_n_f16(0);
                            }
                            for (int kjj = 0; kjj < j_len; ++kjj) {
                                const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1) + d0;
                                const float16x8_t vp = vld1q_f16(sc16_buf + size_t(kjj) * 8);
                                const float16x8_t vv0 = vld1q_f16(vj), vv1 = vld1q_f16(vj + 8);
                                switch (gh) {
                                    case 8: b0[7] = vfmaq_laneq_f16(b0[7], vv0, vp, 7); b1[7] = vfmaq_laneq_f16(b1[7], vv1, vp, 7); [[fallthrough]];
                                    case 7: b0[6] = vfmaq_laneq_f16(b0[6], vv0, vp, 6); b1[6] = vfmaq_laneq_f16(b1[6], vv1, vp, 6); [[fallthrough]];
                                    case 6: b0[5] = vfmaq_laneq_f16(b0[5], vv0, vp, 5); b1[5] = vfmaq_laneq_f16(b1[5], vv1, vp, 5); [[fallthrough]];
                                    case 5: b0[4] = vfmaq_laneq_f16(b0[4], vv0, vp, 4); b1[4] = vfmaq_laneq_f16(b1[4], vv1, vp, 4); [[fallthrough]];
                                    case 4: b0[3] = vfmaq_laneq_f16(b0[3], vv0, vp, 3); b1[3] = vfmaq_laneq_f16(b1[3], vv1, vp, 3); [[fallthrough]];
                                    case 3: b0[2] = vfmaq_laneq_f16(b0[2], vv0, vp, 2); b1[2] = vfmaq_laneq_f16(b1[2], vv1, vp, 2); [[fallthrough]];
                                    default:
                                        b0[1] = vfmaq_laneq_f16(b0[1], vv0, vp, 1); b1[1] = vfmaq_laneq_f16(b1[1], vv1, vp, 1);
                                        b0[0] = vfmaq_laneq_f16(b0[0], vv0, vp, 0); b1[0] = vfmaq_laneq_f16(b1[0], vv1, vp, 0);
                                        break;
                                }
                            }
                            for (int u = 0; u < gh; ++u) {
                                float * oi = reinterpret_cast<float *>(
                                    static_cast<char *>(dst->data) + size_t(iq) * dst->nb[2] + size_t(hg + u) * dst->nb[1]) + d0;
                                vst1q_f32(oi +  0, vcvt_f32_f16(vget_low_f16(b0[u])));
                                vst1q_f32(oi +  4, vcvt_f32_f16(vget_high_f16(b0[u])));
                                vst1q_f32(oi +  8, vcvt_f32_f16(vget_low_f16(b1[u])));
                                vst1q_f32(oi + 12, vcvt_f32_f16(vget_high_f16(b1[u])));
                            }
                        }
                    }
                    continue;
                }
#endif
                for (int h = ha; h < hb; ++h) {
                    const char * q_head = static_cast<const char *>(q->data) + size_t(h) * q->nb[2];
                    const char * m_head = mask ? (static_cast<const char *>(mask->data) +
                                                  size_t(h % mask->ne[2]) * mask->nb[2])
                                               : nullptr;
                    const float * qs = reinterpret_cast<const float *>(q_head + size_t(iq) * nbq1);
                    const float16_t * mp = m_head ? reinterpret_cast<const float16_t *>(m_head + size_t(iq) * nbm1) : nullptr;
                    const uint16_t * mu = reinterpret_cast<const uint16_t *>(mp);
                    float * oi = reinterpret_cast<float *>(
                        static_cast<char *>(dst->data) + size_t(iq) * dst->nb[2] + size_t(h) * dst->nb[1]);
                    int j_lo = 0, j_hi = n_kv - 1;
                    if (mu) {
                        find_mask_range_1(mu, n_kv, j_lo, j_hi);
                    }
                    if (j_hi < j_lo) {
                        std::memset(oi, 0, size_t(dv) * sizeof(float));
                        continue;
                    }
                    const int j_len = j_hi - j_lo + 1;
                    float * s = sc_buf;
                    float mx = -INFINITY;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    alignas(16) float16_t qh[512];
                    const float32x4_t vs = vdupq_n_f32(scale);
                    for (int d = 0; d < dk; d += 4) {
                        vst1_f16(qh + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vs)));
                    }
#endif
                    for (int jj = 0; jj < j_len; ++jj) {
                        const int j = j_lo + jj;
                        if (mu && mu[j] == 0xfc00u) {
                            s[jj] = -INFINITY;
                            continue;
                        }
                        const float16_t * kj = reinterpret_cast<const float16_t *>(k_head + size_t(j) * nbk1);
                        float dot;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
                        for (int d = 0; d < dk; d += 16) {
                            a0 = vfmaq_f16(a0, vld1q_f16(qh + d), vld1q_f16(kj + d));
                            a1 = vfmaq_f16(a1, vld1q_f16(qh + d + 8), vld1q_f16(kj + d + 8));
                        }
                        dot = hsum_f16x8(vaddq_f16(a0, a1));
#else
                        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
                        for (int d = 0; d < dk; d += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(qs + d), vcvt_f32_f16(vld1_f16(kj + d)));
                            a1 = vfmaq_f32(a1, vld1q_f32(qs + d + 4), vcvt_f32_f16(vld1_f16(kj + d + 4)));
                        }
                        dot = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
#endif
                        if (logit_softcap != 0.0f) {
                            dot = logit_softcap * std::tanh(dot);
                        }
                        float vq = dot + (mp ? static_cast<float>(mp[j]) : 0.0f);
                        s[jj] = vq;
                        if (vq > mx) {
                            mx = vq;
                        }
                    }
                    if (!std::isfinite(mx)) {
                        std::memset(oi, 0, size_t(dv) * sizeof(float));
                        continue;
                    }
                    float32x4_t vsum = vdupq_n_f32(0.0f);
                    const float32x4_t vmx = vdupq_n_f32(mx), vcut = vdupq_n_f32(-88.0f), vzero = vdupq_n_f32(0.0f);
                    int jj = 0;
                    for (; jj + 4 <= j_len; jj += 4) {
                        float32x4_t x = vsubq_f32(vld1q_f32(s + jj), vmx);
                        float32x4_t e = vbslq_f32(vcgtq_f32(x, vcut), fast_exp_f32x4(x), vzero);
                        vst1q_f32(s + jj, e);
                        vsum = vaddq_f32(vsum, e);
                    }
                    float sum = vaddvq_f32(vsum);
                    for (; jj < j_len; ++jj) {
                        float e = (s[jj] - mx > -88.0f) ? std::exp(s[jj] - mx) : 0.0f;
                        s[jj] = e;
                        sum += e;
                    }
                    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (int d0 = 0; d0 < dv; d0 += 16) {
                        float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0);
                        for (int kjj = 0; kjj < j_len; ++kjj) {
                            if (s[kjj] == 0.0f) {
                                continue;
                            }
                            const float16_t p = static_cast<float16_t>(s[kjj] * inv_s);
                            const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1) + d0;
                            b0 = vfmaq_n_f16(b0, vld1q_f16(vj), p);
                            b1 = vfmaq_n_f16(b1, vld1q_f16(vj + 8), p);
                        }
                        vst1q_f32(oi + d0 +  0, vcvt_f32_f16(vget_low_f16(b0)));
                        vst1q_f32(oi + d0 +  4, vcvt_f32_f16(vget_high_f16(b0)));
                        vst1q_f32(oi + d0 +  8, vcvt_f32_f16(vget_low_f16(b1)));
                        vst1q_f32(oi + d0 + 12, vcvt_f32_f16(vget_high_f16(b1)));
                    }
#else
                    for (int d0 = 0; d0 < dv; d0 += 8) {
                        float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
                        for (int kjj = 0; kjj < j_len; ++kjj) {
                            if (s[kjj] == 0.0f) {
                                continue;
                            }
                            const float32x4_t vp = vdupq_n_f32(s[kjj] * inv_s);
                            const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1) + d0;
                            b0 = vfmaq_f32(b0, vp, vcvt_f32_f16(vld1_f16(vj)));
                            b1 = vfmaq_f32(b1, vp, vcvt_f32_f16(vld1_f16(vj + 4)));
                        }
                        vst1q_f32(oi + d0 + 0, b0);
                        vst1q_f32(oi + d0 + 4, b1);
                    }
#endif
                }
            }
            ha = hb;
        }
    };

#ifdef GGML_USE_OPENMP
    if (n_workers > 1) {
        #pragma omp parallel num_threads(n_workers)
        {
            run_worker(omp_get_thread_num(), omp_get_num_threads());
        }
    } else
#endif
    {
        run_worker(0, 1);
    }
    return GGML_STATUS_SUCCESS;
}

static bool freerknpu_supports_l2_norm(const ggml_tensor * op) {
    if (op->op != GGML_OP_L2_NORM || op->type != GGML_TYPE_F32 || !op->src[0] || op->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    return op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
}

static ggml_status ggml_backend_freerknpu_compute_l2_norm(ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    float eps = 0.0f;
    std::memcpy(&eps, dst->op_params, sizeof(float));
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const size_t nb01 = src->nb[1], nb02 = src->nb[2], nb03 = src->nb[3];
    const size_t nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 16384) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x = reinterpret_cast<const float *>(
                static_cast<const char *>(src->data) + i1 * nb01 + i2 * nb02 + i3 * nb03);
            float * y = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * nb1 + i2 * nb2 + i3 * nb3);
            float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
            int64_t i = 0;
            for (; i + 8 <= ne0; i += 8) {
                float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
                vs0 = vfmaq_f32(vs0, a, a);
                vs1 = vfmaq_f32(vs1, b, b);
            }
            float sum = vaddvq_f32(vaddq_f32(vs0, vs1));
            for (; i < ne0; ++i) {
                sum += x[i] * x[i];
            }
            const float scale = 1.0f / std::fmax(std::sqrt(sum), eps);
            const float32x4_t vsc = vdupq_n_f32(scale);
            i = 0;
            for (; i + 8 <= ne0; i += 8) {
                vst1q_f32(y + i,     vmulq_f32(vld1q_f32(x + i),     vsc));
                vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vsc));
            }
            for (; i < ne0; ++i) {
                y[i] = x[i] * scale;
            }
        }
    };

#ifdef GGML_USE_OPENMP
    if (nw > 1) {
        #pragma omp parallel num_threads(nw)
        {
            run_worker(omp_get_thread_num(), omp_get_num_threads());
        }
    } else
#endif
    {
        run_worker(0, 1);
    }
    return GGML_STATUS_SUCCESS;
}

static bool freerknpu_supports_gdn(const ggml_tensor * op) {
    if (op->op != GGML_OP_GATED_DELTA_NET || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || !op->src[4] || !op->src[5]) {
        return false;
    }
    if (op->src[6] != nullptr || ggml_get_op_params_i32(op, 0) != 1) {
        return false;
    }
    for (int s = 0; s < 6; ++s) {
        if (op->src[s]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2];
    const ggml_tensor * g = op->src[3], * b = op->src[4], * st = op->src[5];
    const int64_t s_v = v->ne[0];
    if (s_v < 16 || (s_v & 3) != 0 || s_v > 256) {
        return false;
    }
    if (g->ne[0] != 1 || b->ne[0] != 1) {
        return false;
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v)) {
        return false;
    }
    return ggml_is_contiguous(g) && ggml_is_contiguous(b) && ggml_is_contiguous(st);
}

// L1-tiled 4-row-outer / token-inner NEON GatedDeltaNet: keeps 4 state rows (2 KB) L1D-resident across tokens.
static ggml_status ggml_backend_freerknpu_compute_gdn(ggml_tensor * dst) {
    const ggml_tensor * src_q = dst->src[0], * src_k = dst->src[1], * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3], * src_beta = dst->src[4], * src_state = dst->src[5];
    const int64_t s_v = src_v->ne[0], n_h = src_v->ne[1], n_tokens = src_v->ne[2], n_seqs = src_v->ne[3];
    const int64_t neq1 = src_q->ne[1], nek1 = src_k->ne[1];
    const int64_t rq3 = n_seqs / src_q->ne[3], rk3 = n_seqs / src_k->ne[3];
    const size_t nbq1 = src_q->nb[1], nbq2 = src_q->nb[2], nbq3 = src_q->nb[3];
    const size_t nbk1 = src_k->nb[1], nbk2 = src_k->nb[2], nbk3 = src_k->nb[3];
    const size_t nbv1 = src_v->nb[1], nbv2 = src_v->nb[2], nbv3 = src_v->nb[3];
    const size_t nbg1 = src_g->nb[1], nbg2 = src_g->nb[2], nbg3 = src_g->nb[3];
    const size_t nbb1 = src_beta->nb[1], nbb2 = src_beta->nb[2], nbb3 = src_beta->nb[3];
    const int64_t state_seq_stride = static_cast<int64_t>(src_state->nb[3] / sizeof(float));
    const float * state_in_base = static_cast<const float *>(src_state->data);
    float * attn_out_base = static_cast<float *>(dst->data);
    float * state_out_base = attn_out_base + s_v * n_h * n_tokens * n_seqs;
    const float scale = 1.0f / std::sqrt(static_cast<float>(s_v));
    const int64_t total_heads = n_h * n_seqs;
    const int nw = total_heads > 1 ? std::min(4, static_cast<int>(total_heads)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t ir0 = total_heads * tid / n_w;
        const int64_t ir1 = total_heads * (tid + 1) / n_w;
        std::vector<float> decay_v, beta_v, q_loc, k_loc, v_loc;
        alignas(16) float sbuf[4][256];
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t iv1 = ir % n_h, iv3 = ir / n_h;
            const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1;
            const int64_t iq3 = iv3 / rq3, ik3 = iv3 / rk3;
            const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * s_v * s_v;
            float * s_out = state_out_base + (iv3 * n_h + iv1) * s_v * s_v;
            float * attn0 = attn_out_base + (iv3 * n_tokens * n_h + iv1) * s_v;
            const char * q_h = static_cast<const char *>(src_q->data) + iq3 * nbq3 + iq1 * nbq1;
            const char * k_h = static_cast<const char *>(src_k->data) + ik3 * nbk3 + ik1 * nbk1;
            const char * v_h = static_cast<const char *>(src_v->data) + iv3 * nbv3 + iv1 * nbv1;
            const char * g_h = static_cast<const char *>(src_g->data) + iv3 * nbg3 + iv1 * nbg1;
            const char * b_h = static_cast<const char *>(src_beta->data) + iv3 * nbb3 + iv1 * nbb1;

            if (n_tokens == 1) {
                const float * q_d = reinterpret_cast<const float *>(q_h);
                const float * k_d = reinterpret_cast<const float *>(k_h);
                const float * v_d = reinterpret_cast<const float *>(v_h);
                const float dc = std::exp(*reinterpret_cast<const float *>(g_h));
                const float bt = *reinterpret_cast<const float *>(b_h);
                const float32x4_t vdc = vdupq_n_f32(dc);
                for (int64_t j = 0; j < s_v; j += 4) {
                    const float * r0 = s_in + (j + 0) * s_v, * r1 = s_in + (j + 1) * s_v;
                    const float * r2 = s_in + (j + 2) * s_v, * r3 = s_in + (j + 3) * s_v;
                    float32x4_t p0 = vdupq_n_f32(0), p1 = vdupq_n_f32(0), p2 = vdupq_n_f32(0), p3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < s_v; i += 4) {
                        const float32x4_t vk = vld1q_f32(k_d + i);
                        p0 = vfmaq_f32(p0, vld1q_f32(r0 + i), vk);
                        p1 = vfmaq_f32(p1, vld1q_f32(r1 + i), vk);
                        p2 = vfmaq_f32(p2, vld1q_f32(r2 + i), vk);
                        p3 = vfmaq_f32(p3, vld1q_f32(r3 + i), vk);
                    }
                    const float32x4_t vd0 = vdupq_n_f32((v_d[j + 0] - vaddvq_f32(p0) * dc) * bt);
                    const float32x4_t vd1 = vdupq_n_f32((v_d[j + 1] - vaddvq_f32(p1) * dc) * bt);
                    const float32x4_t vd2 = vdupq_n_f32((v_d[j + 2] - vaddvq_f32(p2) * dc) * bt);
                    const float32x4_t vd3 = vdupq_n_f32((v_d[j + 3] - vaddvq_f32(p3) * dc) * bt);
                    float * w0 = s_out + (j + 0) * s_v, * w1 = s_out + (j + 1) * s_v;
                    float * w2 = s_out + (j + 2) * s_v, * w3 = s_out + (j + 3) * s_v;
                    float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0), o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < s_v; i += 4) {
                        const float32x4_t vk = vld1q_f32(k_d + i), vq = vld1q_f32(q_d + i);
                        float32x4_t u0 = vfmaq_f32(vmulq_f32(vld1q_f32(r0 + i), vdc), vk, vd0);
                        float32x4_t u1 = vfmaq_f32(vmulq_f32(vld1q_f32(r1 + i), vdc), vk, vd1);
                        float32x4_t u2 = vfmaq_f32(vmulq_f32(vld1q_f32(r2 + i), vdc), vk, vd2);
                        float32x4_t u3 = vfmaq_f32(vmulq_f32(vld1q_f32(r3 + i), vdc), vk, vd3);
                        vst1q_f32(w0 + i, u0); vst1q_f32(w1 + i, u1);
                        vst1q_f32(w2 + i, u2); vst1q_f32(w3 + i, u3);
                        o0 = vfmaq_f32(o0, u0, vq); o1 = vfmaq_f32(o1, u1, vq);
                        o2 = vfmaq_f32(o2, u2, vq); o3 = vfmaq_f32(o3, u3, vq);
                    }
                    attn0[j + 0] = vaddvq_f32(o0) * scale;
                    attn0[j + 1] = vaddvq_f32(o1) * scale;
                    attn0[j + 2] = vaddvq_f32(o2) * scale;
                    attn0[j + 3] = vaddvq_f32(o3) * scale;
                }
                continue;
            }

            decay_v.resize(size_t(n_tokens));
            beta_v.resize(size_t(n_tokens));
            q_loc.resize(size_t(n_tokens) * s_v);
            k_loc.resize(size_t(n_tokens) * s_v);
            v_loc.resize(size_t(n_tokens) * s_v);
            for (int64_t t = 0; t < n_tokens; ++t) {
                decay_v[t] = std::exp(*reinterpret_cast<const float *>(g_h + t * nbg2));
                beta_v[t] = *reinterpret_cast<const float *>(b_h + t * nbb2);
                std::memcpy(q_loc.data() + t * s_v, q_h + t * nbq2, size_t(s_v) * sizeof(float));
                std::memcpy(k_loc.data() + t * s_v, k_h + t * nbk2, size_t(s_v) * sizeof(float));
                std::memcpy(v_loc.data() + t * s_v, v_h + t * nbv2, size_t(s_v) * sizeof(float));
            }
            for (int64_t j = 0; j < s_v; j += 4) {
                for (int r = 0; r < 4; ++r) {
                    std::memcpy(sbuf[r], s_in + (j + r) * s_v, size_t(s_v) * sizeof(float));
                }
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float * q_d = q_loc.data() + t * s_v;
                    const float * k_d = k_loc.data() + t * s_v;
                    const float * v_d = v_loc.data() + t * s_v;
                    const float dc = decay_v[t], bt = beta_v[t];
                    const float32x4_t vdc = vdupq_n_f32(dc);
                    float32x4_t p0 = vdupq_n_f32(0), p1 = vdupq_n_f32(0), p2 = vdupq_n_f32(0), p3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < s_v; i += 4) {
                        const float32x4_t vk = vld1q_f32(k_d + i);
                        p0 = vfmaq_f32(p0, vld1q_f32(sbuf[0] + i), vk);
                        p1 = vfmaq_f32(p1, vld1q_f32(sbuf[1] + i), vk);
                        p2 = vfmaq_f32(p2, vld1q_f32(sbuf[2] + i), vk);
                        p3 = vfmaq_f32(p3, vld1q_f32(sbuf[3] + i), vk);
                    }
                    const float32x4_t vd0 = vdupq_n_f32((v_d[j + 0] - vaddvq_f32(p0) * dc) * bt);
                    const float32x4_t vd1 = vdupq_n_f32((v_d[j + 1] - vaddvq_f32(p1) * dc) * bt);
                    const float32x4_t vd2 = vdupq_n_f32((v_d[j + 2] - vaddvq_f32(p2) * dc) * bt);
                    const float32x4_t vd3 = vdupq_n_f32((v_d[j + 3] - vaddvq_f32(p3) * dc) * bt);
                    float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0), o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < s_v; i += 4) {
                        const float32x4_t vk = vld1q_f32(k_d + i), vq = vld1q_f32(q_d + i);
                        float32x4_t u0 = vfmaq_f32(vmulq_f32(vld1q_f32(sbuf[0] + i), vdc), vk, vd0);
                        float32x4_t u1 = vfmaq_f32(vmulq_f32(vld1q_f32(sbuf[1] + i), vdc), vk, vd1);
                        float32x4_t u2 = vfmaq_f32(vmulq_f32(vld1q_f32(sbuf[2] + i), vdc), vk, vd2);
                        float32x4_t u3 = vfmaq_f32(vmulq_f32(vld1q_f32(sbuf[3] + i), vdc), vk, vd3);
                        vst1q_f32(sbuf[0] + i, u0); vst1q_f32(sbuf[1] + i, u1);
                        vst1q_f32(sbuf[2] + i, u2); vst1q_f32(sbuf[3] + i, u3);
                        o0 = vfmaq_f32(o0, u0, vq); o1 = vfmaq_f32(o1, u1, vq);
                        o2 = vfmaq_f32(o2, u2, vq); o3 = vfmaq_f32(o3, u3, vq);
                    }
                    float * ao = attn0 + t * s_v * n_h + j;
                    ao[0] = vaddvq_f32(o0) * scale;
                    ao[1] = vaddvq_f32(o1) * scale;
                    ao[2] = vaddvq_f32(o2) * scale;
                    ao[3] = vaddvq_f32(o3) * scale;
                }
                for (int r = 0; r < 4; ++r) {
                    std::memcpy(s_out + (j + r) * s_v, sbuf[r], size_t(s_v) * sizeof(float));
                }
            }
        }
    };

#ifdef GGML_USE_OPENMP
    if (nw > 1) {
        #pragma omp parallel num_threads(nw)
        {
            run_worker(omp_get_thread_num(), omp_get_num_threads());
        }
    } else
#endif
    {
        run_worker(0, 1);
    }
    return GGML_STATUS_SUCCESS;
}
#endif

static ggml_status ggml_backend_freerknpu_compute_ffn_glu(
        freerknpu_ctx * ctx, ggml_tensor * op_g, ggml_tensor * op_u, ggml_tensor * op_d, int glu_op) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * a = op_g->src[1];
    const uint32_t m = static_cast<uint32_t>(a->ne[1]);

    const ggml_tensor * ws[3] = { op_g->src[0], op_u->src[0], op_d->src[0] };
    const freerknpu_weight * pws[3]{};
    for (int i = 0; i < 3; ++i) {
        pws[i] = get_or_prepare_i8_weight_tensor(ws[i], 0, static_cast<uint32_t>(ws[i]->ne[1]));
        if (!pws[i]) {
            return GGML_STATUS_FAILED;
        }
    }
    const float * a_ptr = static_cast<const float *>(a->data);
    if (ranges_overlap(a->data, ggml_nbytes(a), op_d->data, ggml_nbytes(op_d))) {
        const size_t n_el = static_cast<size_t>(ggml_nelements(a));
        ctx->ffn_in_buf.resize(n_el);
        std::memcpy(ctx->ffn_in_buf.data(), a_ptr, n_el * sizeof(float));
        a_ptr = ctx->ffn_in_buf.data();
    }
    const int rc = freerknpu_ffn_glu_i8(
        dev, m, a_ptr, pws[0], pws[1], pws[2], glu_op,
        static_cast<float *>(op_d->data));
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: fused ffn glu failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freerknpu_compute_ffn_glu_split(
        freerknpu_ctx * ctx, ggml_tensor * op_gu, ggml_tensor * op_d,
        uint32_t gate_row0, uint32_t up_row0, uint32_t n_ff, int glu_op) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * a = op_gu->src[1];
    const uint32_t m = static_cast<uint32_t>(a->ne[1]);

    const freerknpu_weight * pw_g = get_or_prepare_i8_weight_tensor(op_gu->src[0], gate_row0, n_ff);
    const freerknpu_weight * pw_u = get_or_prepare_i8_weight_tensor(op_gu->src[0], up_row0, n_ff);
    const freerknpu_weight * pw_d = get_or_prepare_i8_weight_tensor(
        op_d->src[0], 0, static_cast<uint32_t>(op_d->src[0]->ne[1]));
    if (!pw_g || !pw_u || !pw_d) {
        return GGML_STATUS_FAILED;
    }
    const float * a_ptr = static_cast<const float *>(a->data);
    if (ranges_overlap(a->data, ggml_nbytes(a), op_d->data, ggml_nbytes(op_d))) {
        const size_t n_el = static_cast<size_t>(ggml_nelements(a));
        ctx->ffn_in_buf.resize(n_el);
        std::memcpy(ctx->ffn_in_buf.data(), a_ptr, n_el * sizeof(float));
        a_ptr = ctx->ffn_in_buf.data();
    }
    const int rc = freerknpu_ffn_glu_i8(
        dev, m, a_ptr, pw_g, pw_u, pw_d, glu_op,
        static_cast<float *>(op_d->data));
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: fused split ffn glu failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool tensor_used_after(const ggml_cgraph * graph, int after, const ggml_tensor * t) {
    for (int k = after + 1; k < graph->n_nodes; ++k) {
        const ggml_tensor * node = graph->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] == t) {
                return true;
            }
        }
    }
    return false;
}

static ggml_status ggml_backend_freerknpu_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<freerknpu_ctx *>(backend->context);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * op = graph->nodes[i];
        if (ggml_is_empty(op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        switch (op->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                continue;
            case GGML_OP_GLU: {
                const ggml_status status = ggml_backend_freerknpu_compute_glu(op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
#if defined(__aarch64__) && defined(__ARM_NEON)
            case GGML_OP_FLASH_ATTN_EXT: {
                const ggml_status status = ggml_backend_freerknpu_compute_flash_attn(ctx, op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            case GGML_OP_L2_NORM: {
                const ggml_status status = ggml_backend_freerknpu_compute_l2_norm(op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            case GGML_OP_GATED_DELTA_NET: {
                const ggml_status status = ggml_backend_freerknpu_compute_gdn(op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
#endif
            case GGML_OP_MUL_MAT: {
                // Match fused GLU FFN: gate(w_g, x) + up(w_u, x) -> glu(gate, up) -> down(w_d, glu).
                if (i + 3 < graph->n_nodes && can_batch_i8_mul_mat(op)) {
                    ggml_tensor * op1 = graph->nodes[i + 1];
                    ggml_tensor * op2 = graph->nodes[i + 2];
                    ggml_tensor * op3 = graph->nodes[i + 3];
                    if (op1->op == GGML_OP_MUL_MAT && (op1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op2->op == GGML_OP_GLU && (op2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op3->op == GGML_OP_MUL_MAT && (op3->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op1->src[1]->data == op->src[1]->data &&
                        op1->src[1]->ne[0] == op->src[1]->ne[0] && op1->src[1]->ne[1] == op->src[1]->ne[1] &&
                        op->src[0]->ne[1] == op1->src[0]->ne[1] &&
                        freerknpu_supports_glu(op2) && op2->src[1] != nullptr &&
                        ((op2->src[0] == op && op2->src[1] == op1) || (op2->src[0] == op1 && op2->src[1] == op)) &&
                        op3->src[1] == op2 &&
                        can_batch_i8_mul_mat(op1) && can_batch_i8_mul_mat(op3) &&
                        !tensor_used_after(graph, i + 2, op) &&
                        !tensor_used_after(graph, i + 2, op1) &&
                        !tensor_used_after(graph, i + 3, op2)) {
                        ggml_tensor * op_g = (op2->src[0] == op) ? op : op1;
                        ggml_tensor * op_u = (op2->src[0] == op) ? op1 : op;
                        const int glu_op = ggml_get_glu_op(op2) == GGML_GLU_OP_GEGLU
                            ? FREERKNPU_GLU_GEGLU : FREERKNPU_GLU_SWIGLU;
                        const ggml_status status = ggml_backend_freerknpu_compute_ffn_glu(ctx, op_g, op_u, op3, glu_op);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        i += 3;
                        break;
                    }
                }
                // Match single-tensor split GLU FFN (Phi-3, ChatGLM3): gate_up(w_gu, x) -> glu(gu) -> down(w_d, glu).
                if (i + 2 < graph->n_nodes && can_batch_i8_mul_mat(op) && (op->src[0]->ne[1] & 1) == 0) {
                    ggml_tensor * op1 = graph->nodes[i + 1];
                    ggml_tensor * op2 = graph->nodes[i + 2];
                    if (op1->op == GGML_OP_GLU && (op1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op2->op == GGML_OP_MUL_MAT && (op2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        freerknpu_supports_glu(op1) && op1->src[0] == op && op1->src[1] == nullptr &&
                        op2->src[1] == op1 && can_batch_i8_mul_mat(op2) &&
                        !tensor_used_after(graph, i + 1, op) &&
                        !tensor_used_after(graph, i + 2, op1)) {
                        const uint32_t n_ff = static_cast<uint32_t>(op->src[0]->ne[1] / 2);
                        const int32_t swapped = ggml_get_op_params_i32(op1, 1);
                        const uint32_t gate_row0 = swapped ? n_ff : 0;
                        const uint32_t up_row0 = swapped ? 0 : n_ff;
                        const int glu_op = ggml_get_glu_op(op1) == GGML_GLU_OP_GEGLU
                            ? FREERKNPU_GLU_GEGLU : FREERKNPU_GLU_SWIGLU;
                        const ggml_status status = ggml_backend_freerknpu_compute_ffn_glu_split(
                            ctx, op, op2, gate_row0, up_row0, n_ff, glu_op);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        i += 2;
                        break;
                    }
                }
                if (can_batch_i8_mul_mat(op)) {
                    ggml_tensor * group[4] = { op };
                    uint32_t count = 1;
                    int last_idx = i;
                    for (int j = i + 1; j < graph->n_nodes && count < 4; ++j) {
                        ggml_tensor * nxt = graph->nodes[j];
                        if (ggml_is_empty(nxt) || !(nxt->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                            nxt->op == GGML_OP_NONE || nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW ||
                            nxt->op == GGML_OP_TRANSPOSE || nxt->op == GGML_OP_PERMUTE) {
                            continue;
                        }
                        if (nxt->op != GGML_OP_MUL_MAT || nxt->src[1]->data != op->src[1]->data ||
                            nxt->src[1]->ne[0] != op->src[1]->ne[0] || nxt->src[1]->ne[1] != op->src[1]->ne[1] ||
                            !can_batch_i8_mul_mat(nxt)) {
                            break;
                        }
                        bool overlap = false;
                        for (uint32_t g = 0; g < count; ++g) {
                            if (ranges_overlap(group[g]->data, ggml_nbytes(group[g]), nxt->data, ggml_nbytes(nxt))) {
                                overlap = true;
                                break;
                            }
                        }
                        if (overlap) {
                            break;
                        }
                        group[count++] = nxt;
                        last_idx = j;
                    }
                    if (count > 1) {
                        const ggml_status status = ggml_backend_freerknpu_compute_mul_mat_group(ctx, group, count);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        i = last_idx;
                        break;
                    }
                }
                const ggml_status status = ggml_backend_freerknpu_compute_mul_mat(ctx, op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            default:
                GGML_LOG_ERROR("FreeRKNPU: unsupported op %s\n", ggml_op_name(op->op));
                return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const char * ggml_backend_freerknpu_get_name(ggml_backend_t) {
    return "FreeRKNPU";
}

static void ggml_backend_freerknpu_free(ggml_backend_t backend) {
    delete static_cast<freerknpu_ctx *>(backend->context);
    delete backend;
}

static const ggml_backend_i ggml_backend_freerknpu_i = {
    /* .get_name            = */ ggml_backend_freerknpu_get_name,
    /* .free                = */ ggml_backend_freerknpu_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ ggml_backend_freerknpu_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

static const char * ggml_backend_freerknpu_device_get_name(ggml_backend_dev_t) {
    return "FreeRKNPU";
}

static const char * ggml_backend_freerknpu_device_get_description(ggml_backend_dev_t) {
    return "Rockchip RK3588 NPU";
}

static void ggml_backend_freerknpu_device_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_freerknpu_device_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_freerknpu_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_freerknpu_device_get_name(dev);
    props->description = ggml_backend_freerknpu_device_get_description(dev);
    props->type        = ggml_backend_freerknpu_device_get_type(dev);
    ggml_backend_freerknpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.buffer_from_host_ptr = true;
    props->caps.mmap_support         = true;
}

static ggml_backend_t ggml_backend_freerknpu_device_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x36, 0x33, 0xe3, 0x97, 0x4d, 0x23, 0x48, 0x20, 0x81, 0x6e, 0x6b, 0xec, 0x86, 0xa2, 0x70, 0x50 };
    auto device = acquire_device();
    auto * ctx = device ? new (std::nothrow) freerknpu_ctx { std::move(device), {}, {}, {}, {}, {}, {}, {}, {} } : nullptr;
    if (!ctx) {
        return nullptr;
    }
    auto * backend = new (std::nothrow) ggml_backend { &guid, ggml_backend_freerknpu_i, dev, ctx };
    if (!backend) {
        delete ctx;
    }
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_device_get_buffer_type(ggml_backend_dev_t) {
    return ggml_backend_freerknpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_freerknpu_device_buffer_from_host_ptr(
        ggml_backend_dev_t, void * ptr, size_t size, size_t) {
    return make_buffer(ggml_backend_freerknpu_buffer_type(), ptr, size, false);
}

static bool ggml_backend_freerknpu_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_MUL_MAT:
            return freerknpu_supports_mul_mat(op);
        case GGML_OP_GLU:
            return freerknpu_supports_glu(op);
#if defined(__aarch64__) && defined(__ARM_NEON)
        case GGML_OP_FLASH_ATTN_EXT:
            return freerknpu_supports_flash_attn(op);
        case GGML_OP_L2_NORM:
            return freerknpu_supports_l2_norm(op);
        case GGML_OP_GATED_DELTA_NET:
            return freerknpu_supports_gdn(op);
#endif
        default:
            return false;
    }
}

static bool ggml_backend_freerknpu_device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_freerknpu_device_i = {
    /* .get_name             = */ ggml_backend_freerknpu_device_get_name,
    /* .get_description      = */ ggml_backend_freerknpu_device_get_description,
    /* .get_memory           = */ ggml_backend_freerknpu_device_get_memory,
    /* .get_type             = */ ggml_backend_freerknpu_device_get_type,
    /* .get_props            = */ ggml_backend_freerknpu_device_get_props,
    /* .init_backend         = */ ggml_backend_freerknpu_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freerknpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_freerknpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_freerknpu_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freerknpu_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_freerknpu_reg_get_name(ggml_backend_reg_t) {
    return "FreeRKNPU";
}

static size_t ggml_backend_freerknpu_reg_get_device_count(ggml_backend_reg_t) {
    static const int status = [] {
        const int rc = freerknpu_probe();
        if (rc && rc != -ENODEV) {
            GGML_LOG_ERROR("FreeRKNPU: device probe failed (%d)\n", rc);
        }
        return rc;
    }();
    return status == 0 ? 1 : 0;
}

static ggml_backend_dev_t ggml_backend_freerknpu_reg_get_device(ggml_backend_reg_t, size_t index);

static ggml_backend_reg g_ggml_backend_freerknpu_reg = {
    GGML_BACKEND_API_VERSION,
    {
        /* .get_name         = */ ggml_backend_freerknpu_reg_get_name,
        /* .get_device_count = */ ggml_backend_freerknpu_reg_get_device_count,
        /* .get_device       = */ ggml_backend_freerknpu_reg_get_device,
        /* .get_proc_address = */ nullptr,
    },
    nullptr,
};

static ggml_backend_device g_ggml_backend_freerknpu_device = {
    ggml_backend_freerknpu_device_i,
    &g_ggml_backend_freerknpu_reg,
    nullptr,
};

static ggml_backend_dev_t ggml_backend_freerknpu_reg_get_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return &g_ggml_backend_freerknpu_device;
}

static ggml_backend_buffer_type_t ggml_backend_freerknpu_buffer_type() {
    static ggml_backend_buffer_type buft = {
        {
            /* .get_name         = */ ggml_backend_freerknpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freerknpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_freerknpu_buffer_type_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_freerknpu_buffer_type_is_host,
        },
        &g_ggml_backend_freerknpu_device,
        nullptr,
    };
    return &buft;
}

} // namespace

ggml_backend_reg_t ggml_backend_freerknpu_reg(void) {
    return &g_ggml_backend_freerknpu_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freerknpu_reg)
