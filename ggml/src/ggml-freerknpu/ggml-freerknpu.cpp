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

const freerknpu_weight * find_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w) {
    if (auto it = ctx->weights.find(w->data); it != ctx->weights.end()) {
        const auto & cached = it->second;
        if (cached.n == w->ne[1] && cached.k == w->ne[0] && cached.type == w->type && cached.nbytes == ggml_nbytes(w) &&
                (ctx->read_only || std::memcmp(cached.snapshot.data(), w->data, cached.nbytes) == 0)) {
            return cached.weight;
        }
        freerknpu_weight_free(ctx->dev.get(), cached.weight);
        ctx->weights.erase(it);
    }
    return nullptr;
}

const freerknpu_weight * cache_weight(freerknpu_buf_ctx * ctx, const ggml_tensor * w, freerknpu_weight * pw) {
    freerknpu_device * dev = ctx->dev.get();
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    try {
        freerknpu_buf_ctx::entry entry { pw, n, k, w->type, ggml_nbytes(w), {} };
        if (!ctx->read_only) {
            const auto * src = static_cast<const uint8_t *>(w->data);
            entry.snapshot.assign(src, src + entry.nbytes);
        }
        ctx->weights.emplace(w->data, std::move(entry));
    } catch (...) {
        freerknpu_weight_free(dev, pw);
        return nullptr;
    }
    return pw;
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

const freerknpu_weight * prepare_weight_i8(
        freerknpu_buf_ctx * ctx, const ggml_tensor * w, const int8_t * data, const float * scales) {
    freerknpu_device * dev = ctx->dev.get();
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    freerknpu_weight * pw = nullptr;
    if (freerknpu_weight_prepare_i8(dev, n, k, data, scales, &pw) != 0) {
        return nullptr;
    }
    return cache_weight(ctx, w, pw);
}

bool quantize_weight_rows_i8(const ggml_tensor * w, std::vector<int8_t> & q, std::vector<float> & scales) {
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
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
    const auto * src = static_cast<const uint8_t *>(w->data);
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

static bool freerknpu_supports_mul_mat(const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (!w || !a || (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_Q8_0) ||
            a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    if (w->type == GGML_TYPE_Q8_0 && m == 1 && n * k < 262144) {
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
    if (w->type == GGML_TYPE_Q8_0) {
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
    ggml_backend_buffer_t wbuf = ops[0]->src[0]->view_src ? ops[0]->src[0]->view_src->buffer : ops[0]->src[0]->buffer;
    auto * cache = static_cast<freerknpu_buf_ctx *>(wbuf->context);
    std::unique_lock<std::mutex> weight_lock(cache->mu);

    const freerknpu_weight * pws[4]{};
    float * outs[4]{};
    for (uint32_t i = 0; i < count; ++i) {
        const ggml_tensor * w = ops[i]->src[0];
        const freerknpu_weight * pw = find_weight(cache, w);
        if (!pw) {
            std::vector<int8_t> q;
            std::vector<float> scales;
            if (!quantize_weight_rows_i8(w, q, scales)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
            pw = prepare_weight_i8(cache, w, q.data(), scales.data());
            if (!pw) {
                return GGML_STATUS_FAILED;
            }
        }
        pws[i] = pw;
        outs[i] = static_cast<float *>(ops[i]->data);
    }
    const int rc = freerknpu_matmul_prepared_i8_multi(dev, m, static_cast<const float *>(a->data), count, pws, outs);
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: matmul failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool can_batch_q8_mul_mat(const ggml_tensor * op, ggml_backend_buffer_t & shared_wbuf) {
    if (!freerknpu_supports_mul_mat(op) || op->src[0]->type != GGML_TYPE_Q8_0) {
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
    if (!wbuf || wbuf->buft != ggml_backend_freerknpu_buffer_type() ||
        ggml_backend_buffer_get_usage(wbuf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (!shared_wbuf) {
        shared_wbuf = wbuf;
    }
    return wbuf == shared_wbuf;
}

static bool freerknpu_supports_swiglu(const ggml_tensor * op) {
    return op->op == GGML_OP_GLU && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU &&
           op->src[0] && op->src[1] &&
           op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(op->src[0], op) && ggml_are_same_shape(op->src[1], op);
}

static ggml_status ggml_backend_freerknpu_compute_swiglu(ggml_tensor * op) {
    if (!freerknpu_supports_swiglu(op)) {
        return GGML_STATUS_FAILED;
    }
    const auto * g = static_cast<const float *>(op->src[0]->data);
    const auto * u = static_cast<const float *>(op->src[1]->data);
    auto * d = static_cast<float *>(op->data);
    const size_t total = static_cast<size_t>(ggml_nelements(op));
#ifdef GGML_USE_OPENMP
    #pragma omp parallel for num_threads(4) if (total >= 32768)
#endif
    for (size_t idx = 0; idx < total; ++idx) {
        d[idx] = (g[idx] / (1.0f + std::exp(-g[idx]))) * u[idx];
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_freerknpu_compute_ffn_swiglu(
        freerknpu_ctx * ctx, ggml_tensor * op_g, ggml_tensor * op_u, ggml_tensor * op_d) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * a = op_g->src[1];
    const uint32_t m = static_cast<uint32_t>(a->ne[1]);
    ggml_backend_buffer_t wbuf = op_g->src[0]->view_src ? op_g->src[0]->view_src->buffer : op_g->src[0]->buffer;
    auto * cache = static_cast<freerknpu_buf_ctx *>(wbuf->context);
    std::unique_lock<std::mutex> weight_lock(cache->mu);

    const ggml_tensor * ws[3] = { op_g->src[0], op_u->src[0], op_d->src[0] };
    const freerknpu_weight * pws[3]{};
    for (int i = 0; i < 3; ++i) {
        const freerknpu_weight * pw = find_weight(cache, ws[i]);
        if (!pw) {
            std::vector<int8_t> q;
            std::vector<float> scales;
            if (!quantize_weight_rows_i8(ws[i], q, scales)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
            pw = prepare_weight_i8(cache, ws[i], q.data(), scales.data());
            if (!pw) {
                return GGML_STATUS_FAILED;
            }
        }
        pws[i] = pw;
    }
    const int rc = freerknpu_ffn_swiglu_i8(
        dev, m, static_cast<const float *>(a->data), pws[0], pws[1], pws[2], static_cast<float *>(op_d->data));
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: fused ffn swiglu failed (%d)\n", rc);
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
                const ggml_status status = ggml_backend_freerknpu_compute_swiglu(op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            case GGML_OP_MUL_MAT: {
                // Match fused SwiGLU FFN: gate(w_g, x) -> up(w_u, x) -> swiglu(gate, up) -> down(w_d, swiglu).
                ggml_backend_buffer_t ffn_wbuf = nullptr;
                if (i + 3 < graph->n_nodes && can_batch_q8_mul_mat(op, ffn_wbuf)) {
                    ggml_tensor * op1 = graph->nodes[i + 1];
                    ggml_tensor * op2 = graph->nodes[i + 2];
                    ggml_tensor * op3 = graph->nodes[i + 3];
                    if (op1->op == GGML_OP_MUL_MAT && (op1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op2->op == GGML_OP_GLU && (op2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op3->op == GGML_OP_MUL_MAT && (op3->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        op1->src[1]->data == op->src[1]->data &&
                        op1->src[1]->ne[0] == op->src[1]->ne[0] && op1->src[1]->ne[1] == op->src[1]->ne[1] &&
                        op->src[0]->ne[1] == op1->src[0]->ne[1] &&
                        freerknpu_supports_swiglu(op2) &&
                        ((op2->src[0] == op && op2->src[1] == op1) || (op2->src[0] == op1 && op2->src[1] == op)) &&
                        op3->src[1] == op2 &&
                        can_batch_q8_mul_mat(op1, ffn_wbuf) && can_batch_q8_mul_mat(op3, ffn_wbuf) &&
                        !ranges_overlap(op->src[1]->data, ggml_nbytes(op->src[1]), op3->data, ggml_nbytes(op3)) &&
                        !tensor_used_after(graph, i + 2, op) &&
                        !tensor_used_after(graph, i + 2, op1) &&
                        !tensor_used_after(graph, i + 3, op2)) {
                        ggml_tensor * op_g = (op2->src[0] == op) ? op : op1;
                        ggml_tensor * op_u = (op2->src[0] == op) ? op1 : op;
                        const ggml_status status = ggml_backend_freerknpu_compute_ffn_swiglu(ctx, op_g, op_u, op3);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        i += 3;
                        break;
                    }
                }
                ggml_backend_buffer_t shared_wbuf = nullptr;
                if (can_batch_q8_mul_mat(op, shared_wbuf)) {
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
                            !can_batch_q8_mul_mat(nxt, shared_wbuf)) {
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
    auto * ctx = device ? new (std::nothrow) freerknpu_ctx { std::move(device), {} } : nullptr;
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
            return freerknpu_supports_swiglu(op);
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
