#include "ggml-freerknpu.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freerknpu.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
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
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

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
    std::unordered_set<const void *> prefaulted;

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
        if (!ptr) {
            prefaulted.clear();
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

struct freerknpu_rope_cache {
    int n_dims = 0;
    float freq_base = 0.0f;
    float freq_scale = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast = 0.0f;
    float beta_slow = 0.0f;
    int n_ctx_orig = 0;
    bool truncate = false;
    const void * ff_ptr = nullptr;
    std::vector<float> ff_snap;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;
};

struct freerknpu_ctx {
    std::shared_ptr<freerknpu_device> dev;
    std::vector<ggml_fp16_t> act_buf;
    std::vector<uint16_t> fa_q, fa_k, fa_p, fa_vt;
    std::vector<float> fa_s, fa_o, ffn_in_buf, moe_in_buf, moe_out_buf;
    std::vector<freerknpu_rope_cache> rope_caches;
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
    auto * ctx = new (std::nothrow) freerknpu_buf_ctx { std::move(dev), base, size, owns_mem, read_only, {}, {}, {} };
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

bool quantize_weight_rows_i8_ptr(
        const uint8_t * src, ggml_type type, size_t row_stride, uint32_t n, uint32_t k,
        std::vector<int8_t> & q, std::vector<float> & scales) {
    if (n > q.max_size() / k) {
        return false;
    }
    try {
        q.resize(size_t(n) * k);
        scales.resize(n);
    } catch (const std::bad_alloc &) {
        return false;
    }
    const auto to_float = ggml_get_type_traits(type)->to_float;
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
                to_float(src + i * row_stride, row.data(), k);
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

const freerknpu_weight * get_or_prepare_i8_expert(const ggml_tensor * w, int32_t expert) {
    ggml_backend_buffer_t wbuf = w->view_src ? w->view_src->buffer : w->buffer;
    if (!wbuf || wbuf->buft != ggml_backend_freerknpu_buffer_type() ||
        ggml_backend_buffer_get_usage(wbuf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return nullptr;
    }
    auto * cache = static_cast<freerknpu_buf_ctx *>(wbuf->context);
    std::unique_lock<std::mutex> weight_lock(cache->mu);
    const uint32_t n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    const uint8_t * ptr = static_cast<const uint8_t *>(w->data) + size_t(expert) * w->nb[2];
    const size_t nbytes = size_t(n) * w->nb[1];
    if (const freerknpu_weight * pw = find_weight_slice(cache, ptr, n, k, w->type, nbytes)) {
        return pw;
    }
    std::vector<int8_t> q;
    std::vector<float> scales;
    if (!quantize_weight_rows_i8_ptr(ptr, w->type, w->nb[1], n, k, q, scales)) {
        return nullptr;
    }
    return prepare_weight_i8_slice(cache, ptr, n, k, w->type, nbytes, q.data(), scales.data());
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

static bool is_small_f32_mul_mat(const ggml_tensor * w, const ggml_tensor * a, const ggml_tensor * op) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!w || !a || w->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    return m >= 1 && n >= 1 && k >= 1 && k <= 32 &&
           a->ne[0] == k && op->ne[0] == n && op->ne[1] == m &&
           w->ne[2] >= 1 && w->ne[3] >= 1 &&
           a->ne[2] == op->ne[2] && a->ne[3] == op->ne[3] &&
           (a->ne[2] % w->ne[2]) == 0 && (a->ne[3] % w->ne[3]) == 0 &&
           w->nb[0] == sizeof(float) && a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
#else
    GGML_UNUSED(w);
    GGML_UNUSED(a);
    GGML_UNUSED(op);
    return false;
#endif
}

static bool freerknpu_supports_mul_mat(const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (is_small_f32_mul_mat(w, a, op)) {
        return true;
    }
    if (!w || !a || (w->type != GGML_TYPE_F16 && !is_i8_weight_type(w->type)) ||
            a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    if (m < 1 || m > UINT32_MAX || n < 1 || n > UINT32_MAX || k < 1 || k > UINT32_MAX ||
        k % ggml_blck_size(w->type) != 0 ||
        !freerknpu_prefers_matmul(static_cast<uint32_t>(m), static_cast<uint32_t>(n), static_cast<uint32_t>(k)) ||
        a->ne[0] != k || op->ne[0] != n || op->ne[1] != m) {
        return false;
    }
    if (ggml_is_matrix(w) && ggml_is_matrix(a) && ggml_is_matrix(op)) {
        return ggml_is_contiguous(w) && ggml_is_contiguous(a) && ggml_is_contiguous(op);
    }
    // 3D batched MUL_MAT for INT8 weights (e.g. Gemma-3n altup_proj [2048, 2048, 3]).
    return is_i8_weight_type(w->type) &&
           w->ne[3] == 1 && a->ne[3] == 1 && op->ne[3] == 1 &&
           w->ne[2] >= 1 && a->ne[2] == op->ne[2] && (a->ne[2] % w->ne[2]) == 0 &&
           w->nb[0] == ggml_type_size(w->type) && w->nb[1] == ggml_row_size(w->type, k) &&
           a->nb[0] == sizeof(float) && a->nb[1] == size_t(k) * sizeof(float) &&
           op->nb[0] == sizeof(float) && op->nb[1] == size_t(n) * sizeof(float);
}

static bool use_inline_tiny_gemv(const ggml_tensor * w, const ggml_tensor * a) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (!is_i8_weight_type(w->type) || a->ne[1] != 1 || w->ne[1] * w->ne[0] * a->ne[2] > 524288) {
        return false;
    }
    const char * force = std::getenv("FREERKNPU_FORCE_MATMUL");
    return !force || std::strcmp(force, "1") != 0;
#else
    GGML_UNUSED(w);
    GGML_UNUSED(a);
    return false;
#endif
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static void compute_inline_gemv_slice(
        ggml_type w_type, const uint8_t * w_ptr, size_t w_nb1,
        const float * act, float * dst, uint32_t n, uint32_t k) {
    const int nw = (size_t(n) * k >= 65536) ? std::min<int>(4, static_cast<int>(n)) : 1;
    if (w_type == GGML_TYPE_Q8_0) {
        const uint32_t nb = k / 32u;
        alignas(16) int8_t qa_stack[4096];
        float sa_stack[128];
        std::vector<int8_t> qa_heap;
        std::vector<float> sa_heap;
        int8_t * qa = qa_stack;
        float * sa = sa_stack;
        if (k > 4096u) {
            qa_heap.resize(k);
            sa_heap.resize(nb);
            qa = qa_heap.data();
            sa = sa_heap.data();
        }
        for (uint32_t b = 0; b < nb; ++b) {
            const float * xp = act + size_t(b) * 32u;
            float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
            for (uint32_t j = 0; j < 32; j += 8) {
                vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xp + j)));
                vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xp + j + 4)));
            }
            const float amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
            const float d = amax / 127.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            sa[b] = d;
            const float32x4_t vinv = vdupq_n_f32(inv);
            int8_t * qd = qa + size_t(b) * 32u;
            for (uint32_t j = 0; j < 32; j += 16) {
                int16x8_t lo = vqmovn_high_s32(
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j), vinv))),
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j + 4), vinv)));
                int16x8_t hi = vqmovn_high_s32(
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j + 8), vinv))),
                    vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + j + 12), vinv)));
                vst1q_s8(qd + j, vqmovn_high_s16(vqmovn_s16(lo), hi));
            }
        }
#ifdef GGML_USE_OPENMP
        #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
        for (uint32_t row = 0; row < n; ++row) {
            const uint8_t * wp = w_ptr + size_t(row) * w_nb1;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t * blk = wp + size_t(b) * 34u;
                ggml_fp16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const int8_t * wq = reinterpret_cast<const int8_t *>(blk + 2);
                const int8_t * aq = qa + size_t(b) * 32u;
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t acc = vdupq_n_s32(0);
                acc = vdotq_s32(acc, vld1q_s8(wq),      vld1q_s8(aq));
                acc = vdotq_s32(acc, vld1q_s8(wq + 16), vld1q_s8(aq + 16));
                const int32_t isum = vaddvq_s32(acc);
#else
                int16x8_t p0 = vmull_s8(vld1_s8(wq),      vld1_s8(aq));
                int16x8_t p1 = vmull_s8(vld1_s8(wq + 8),  vld1_s8(aq + 8));
                int16x8_t p2 = vmull_s8(vld1_s8(wq + 16), vld1_s8(aq + 16));
                int16x8_t p3 = vmull_s8(vld1_s8(wq + 24), vld1_s8(aq + 24));
                const int32_t isum = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))) +
                                     vaddvq_s32(vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
#endif
                sum += static_cast<float>(isum) * (ggml_compute_fp16_to_fp32(dh) * sa[b]);
            }
            dst[row] = sum;
        }
        return;
    }
    // BF16 GEMV
#ifdef GGML_USE_OPENMP
    #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
    for (uint32_t row = 0; row < n; ++row) {
        const uint16_t * wp = reinterpret_cast<const uint16_t *>(w_ptr + size_t(row) * w_nb1);
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 8 <= k; j += 8) {
            uint16x8_t wb = vld1q_u16(wp + j);
            float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(wb), 16));
            float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(wb), 16));
            s0 = vfmaq_f32(s0, w0, vld1q_f32(act + j));
            s1 = vfmaq_f32(s1, w1, vld1q_f32(act + j + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(s0, s1));
        for (; j < k; ++j) {
            uint32_t bits = static_cast<uint32_t>(wp[j]) << 16;
            float wf;
            std::memcpy(&wf, &bits, sizeof(wf));
            sum += wf * act[j];
        }
        dst[row] = sum;
    }
}
static void compute_mul_mat_f32_small_k(const ggml_tensor * w, const ggml_tensor * a, ggml_tensor * op) {
    const int64_t k = w->ne[0], n = w->ne[1], m = a->ne[1];
    const int64_t ne2 = a->ne[2], ne3 = a->ne[3];
    const int64_t r2 = ne2 / w->ne[2], r3 = ne3 / w->ne[3];
    const int64_t n_batch = ne2 * ne3;
    const size_t w_nb1 = w->nb[1], a_nb1 = a->nb[1], o_nb1 = op->nb[1];
    const int64_t total_ops = n_batch * m * n * k;

    auto compute_slice = [&](int64_t b, int64_t m0, int64_t m1) {
        const int64_t i3 = b / ne2, i2 = b % ne2;
        const int64_t iw3 = i3 / r3, iw2 = i2 / r2;
        const char * wp = static_cast<const char *>(w->data) + iw2 * w->nb[2] + iw3 * w->nb[3];
        const char * ap = static_cast<const char *>(a->data) + i2 * a->nb[2] + i3 * a->nb[3];
        char * dp = static_cast<char *>(op->data) + i2 * op->nb[2] + i3 * op->nb[3];
        if (k == 4) {
            int64_t j = 0;
            for (; j + 4 <= n; j += 4) {
                float32x4_t w0 = vld1q_f32(reinterpret_cast<const float *>(wp + (j + 0) * w_nb1));
                float32x4_t w1 = vld1q_f32(reinterpret_cast<const float *>(wp + (j + 1) * w_nb1));
                float32x4_t w2 = vld1q_f32(reinterpret_cast<const float *>(wp + (j + 2) * w_nb1));
                float32x4_t w3 = vld1q_f32(reinterpret_cast<const float *>(wp + (j + 3) * w_nb1));
                float32x4_t t0 = vtrn1q_f32(w0, w1);
                float32x4_t t1 = vtrn2q_f32(w0, w1);
                float32x4_t t2 = vtrn1q_f32(w2, w3);
                float32x4_t t3 = vtrn2q_f32(w2, w3);
                float32x4_t wc0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
                float32x4_t wc1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
                float32x4_t wc2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                float32x4_t wc3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
                for (int64_t row = m0; row < m1; ++row) {
                    const float * ar = reinterpret_cast<const float *>(ap + row * a_nb1);
                    float * dr = reinterpret_cast<float *>(dp + row * o_nb1);
                    float32x4_t acc = vmulq_n_f32(wc0, ar[0]);
                    acc = vfmaq_n_f32(acc, wc1, ar[1]);
                    acc = vfmaq_n_f32(acc, wc2, ar[2]);
                    acc = vfmaq_n_f32(acc, wc3, ar[3]);
                    vst1q_f32(dr + j, acc);
                }
            }
            for (; j < n; ++j) {
                const float * wr = reinterpret_cast<const float *>(wp + j * w_nb1);
                const float w0 = wr[0], w1 = wr[1], w2 = wr[2], w3 = wr[3];
                for (int64_t row = m0; row < m1; ++row) {
                    const float * ar = reinterpret_cast<const float *>(ap + row * a_nb1);
                    float * dr = reinterpret_cast<float *>(dp + row * o_nb1);
                    dr[j] = w0 * ar[0] + w1 * ar[1] + w2 * ar[2] + w3 * ar[3];
                }
            }
            return;
        }
        for (int64_t row = m0; row < m1; ++row) {
            const float * ar = reinterpret_cast<const float *>(ap + row * a_nb1);
            float * dr = reinterpret_cast<float *>(dp + row * o_nb1);
            for (int64_t j = 0; j < n; ++j) {
                const float * wr = reinterpret_cast<const float *>(wp + j * w_nb1);
                float32x4_t s0 = vdupq_n_f32(0.0f);
                int64_t t = 0;
                for (; t + 4 <= k; t += 4) {
                    s0 = vfmaq_f32(s0, vld1q_f32(wr + t), vld1q_f32(ar + t));
                }
                float sum = vaddvq_f32(s0);
                for (; t < k; ++t) {
                    sum += wr[t] * ar[t];
                }
                dr[j] = sum;
            }
        }
    };

    const int nw = total_ops >= 32768 ? 4 : 1;
#ifdef GGML_USE_OPENMP
    if (nw > 1 && n_batch >= 4) {
        #pragma omp parallel for num_threads(nw) schedule(static)
        for (int64_t b = 0; b < n_batch; ++b) {
            compute_slice(b, 0, m);
        }
        return;
    }
    if (nw > 1 && m >= 4) {
        #pragma omp parallel num_threads(nw)
        {
            const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            const int64_t m0 = m * tid / nt, m1 = m * (tid + 1) / nt;
            for (int64_t b = 0; b < n_batch; ++b) {
                compute_slice(b, m0, m1);
            }
        }
        return;
    }
#endif
    for (int64_t b = 0; b < n_batch; ++b) {
        compute_slice(b, 0, m);
    }
}
#endif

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
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (w->type == GGML_TYPE_F32) {
        compute_mul_mat_f32_small_k(w, a, op);
        return GGML_STATUS_SUCCESS;
    }
#endif
    const uint32_t m = static_cast<uint32_t>(a->ne[1]), n = static_cast<uint32_t>(w->ne[1]), k = static_cast<uint32_t>(w->ne[0]);
    const uintptr_t w_beg = reinterpret_cast<uintptr_t>(w->data), out_beg = reinterpret_cast<uintptr_t>(op->data);
    if (w_beg < out_beg ? (out_beg - w_beg) < ggml_nbytes(w)
                        : (w_beg - out_beg) < ggml_nbytes(op)) {
        GGML_LOG_ERROR("FreeRKNPU: weight and output buffers overlap\n");
        return GGML_STATUS_FAILED;
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (use_inline_tiny_gemv(w, a)) {
        const int64_t r2 = a->ne[2] / w->ne[2];
        for (int64_t i2 = 0; i2 < a->ne[2]; ++i2) {
            const int64_t iw2 = i2 / r2;
            const auto * wptr = static_cast<const uint8_t *>(w->data) + size_t(iw2) * w->nb[2];
            const auto * act = reinterpret_cast<const float *>(static_cast<const char *>(a->data) + i2 * a->nb[2]);
            auto * dst = reinterpret_cast<float *>(static_cast<char *>(op->data) + i2 * op->nb[2]);
            compute_inline_gemv_slice(w->type, wptr, w->nb[1], act, dst, n, k);
        }
        return GGML_STATUS_SUCCESS;
    }
#endif
    if (a->ne[2] > 1) {
        const int64_t r2 = a->ne[2] / w->ne[2];
        for (int64_t i2 = 0; i2 < a->ne[2]; ++i2) {
            const int32_t iw2 = static_cast<int32_t>(i2 / r2);
            const auto * act = reinterpret_cast<const float *>(static_cast<const char *>(a->data) + i2 * a->nb[2]);
            auto * dst = reinterpret_cast<float *>(static_cast<char *>(op->data) + i2 * op->nb[2]);
            const freerknpu_weight * pw = get_or_prepare_i8_expert(w, iw2);
            int rc = 0;
            if (pw) {
                rc = freerknpu_matmul_prepared_i8(dev, m, act, pw, dst);
            } else {
                std::vector<int8_t> q;
                std::vector<float> scales;
                const uint8_t * wptr = static_cast<const uint8_t *>(w->data) + size_t(iw2) * w->nb[2];
                if (!quantize_weight_rows_i8_ptr(wptr, w->type, w->nb[1], n, k, q, scales)) {
                    return GGML_STATUS_ALLOC_FAILED;
                }
                rc = freerknpu_matmul_i8(dev, m, n, k, act, q.data(), scales.data(), dst);
            }
            if (rc != 0) {
                GGML_LOG_ERROR("FreeRKNPU: batched matmul failed (%d)\n", rc);
                return GGML_STATUS_FAILED;
            }
        }
        return GGML_STATUS_SUCCESS;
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

static bool can_batch_i8_mul_mat(const ggml_tensor * op, bool allow_tiny = false) {
    if (!freerknpu_supports_mul_mat(op) || !is_i8_weight_type(op->src[0]->type) ||
        op->src[0]->ne[1] <= 64 ||
        (!allow_tiny && use_inline_tiny_gemv(op->src[0], op->src[1])) ||
        !ggml_is_matrix(op->src[0]) || !ggml_is_matrix(op->src[1]) || !ggml_is_matrix(op)) {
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
    if (gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_GEGLU && gop != GGML_GLU_OP_GEGLU_ERF) {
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
static inline float32x4_t gelu_erf_f32x4(float32x4_t g) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t z = vmulq_f32(vabsq_f32(g), vdupq_n_f32(0.7071067811865475f));
    float32x4_t d = vfmaq_f32(one, z, vdupq_n_f32(0.3275911f));
    float32x4_t t = fast_rcp_f32x4(d);
    t = vmulq_f32(t, vrecpsq_f32(d, t));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), t, vdupq_n_f32(1.061405429f));
    p = vfmaq_f32(vdupq_n_f32(1.421413741f), t, p);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), t, p);
    p = vfmaq_f32(vdupq_n_f32(0.254829592f), t, p);
    float32x4_t erfc_z =
        vmulq_f32(vmulq_f32(t, p), fast_exp2_f32x4(vmulq_f32(vmulq_f32(z, z), vdupq_n_f32(-1.4426950408889634f))));
    float32x4_t factor = vbslq_f32(vcltq_f32(g, vdupq_n_f32(0.0f)), erfc_z, vsubq_f32(vdupq_n_f32(2.0f), erfc_z));
    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), g), factor);
}

static inline float32x4_t sigmoid_f32x4(float32x4_t x) {
    return fast_rcp_f32x4(vaddq_f32(vdupq_n_f32(1.0f),
                                    fast_exp2_f32x4(vmulq_f32(x, vdupq_n_f32(-1.4426950408889634f)))));
}

static inline float32x4_t fast_log_f32x4(float32x4_t y) {
    const int32x4_t xi = vreinterpretq_s32_f32(y);
    const int32x4_t e_i = vsubq_s32(vshrq_n_s32(vaddq_s32(xi, vdupq_n_s32(0x004afb0d)), 23), vdupq_n_s32(127));
    const float32x4_t m = vreinterpretq_f32_s32(vsubq_s32(xi, vshlq_n_s32(e_i, 23)));
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t d = vaddq_f32(m, one);
    float32x4_t inv = vrecpeq_f32(d);
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
    const float32x4_t u = vmulq_f32(vsubq_f32(m, one), inv);
    const float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.2f), u2, vdupq_n_f32(0.142857149f));
    p = vfmaq_f32(vdupq_n_f32(0.333333343f), u2, p);
    p = vfmaq_f32(one, u2, p);
    return vfmaq_f32(vmulq_f32(vcvtq_f32_s32(e_i), vdupq_n_f32(0.6931471805599453f)),
                     vmulq_f32(vaddq_f32(u, u), p), one);
}

static inline float32x4_t softplus_f32x4(float32x4_t x) {
    const float32x4_t e = fast_exp_f32x4(vminq_f32(x, vdupq_n_f32(20.0f)));
    const float32x4_t lp = fast_log_f32x4(vaddq_f32(vdupq_n_f32(1.0f), e));
    const float32x4_t mid = vbslq_f32(vcltq_f32(x, vdupq_n_f32(-15.0f)), e, lp);
    return vbslq_f32(vcgtq_f32(x, vdupq_n_f32(20.0f)), x, mid);
}
#endif

static int to_freerknpu_glu_op(ggml_glu_op gop) {
    if (gop == GGML_GLU_OP_GEGLU) {
        return FREERKNPU_GLU_GEGLU;
    }
    if (gop == GGML_GLU_OP_GEGLU_ERF) {
        return FREERKNPU_GLU_GEGLU_ERF;
    }
    return FREERKNPU_GLU_SWIGLU;
}

static ggml_status ggml_backend_freerknpu_compute_glu(ggml_tensor * op) {
    if (!freerknpu_supports_glu(op)) {
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_glu_op gop = ggml_get_glu_op(op);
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
        if (gop == GGML_GLU_OP_GEGLU) {
            for (; i + 4 <= nc; i += 4) {
                vst1q_f32(d + i, vmulq_f32(gelu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
        } else if (gop == GGML_GLU_OP_GEGLU_ERF) {
            for (; i + 4 <= nc; i += 4) {
                vst1q_f32(d + i, vmulq_f32(gelu_erf_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
        } else {
            for (; i + 4 <= nc; i += 4) {
                vst1q_f32(d + i, vmulq_f32(silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
            }
        }
#endif
        for (; i < nc; ++i) {
            const float x = g[i];
            const float act = gop == GGML_GLU_OP_GEGLU
                ? 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)))
                : gop == GGML_GLU_OP_GEGLU_ERF
                ? (x < -5.5f ? 0.5f * x * std::erfc(-x * 0.7071067811865475f)
                             : 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f)))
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

        // Compute active key range and detect pure zero-bias causal mask once per layer.
        int all_jlo = 0, all_jhi = n_kv - 1;
        int32_t causal_base = -1;
        if (mask) {
            all_jlo = n_kv;
            all_jhi = -1;
            const char * m0 = static_cast<const char *>(mask->data);
            int lo0 = n_kv, causal_hi0 = -1;
            if (n_q > 0) {
                find_mask_range_1(reinterpret_cast<const uint16_t *>(m0), n_kv, lo0, causal_hi0);
            }
            int pure_causal = (lo0 == 0 && causal_hi0 >= 0) ? 1 : 0;
#ifdef GGML_USE_OPENMP
            #pragma omp parallel for num_threads(4) reduction(min:all_jlo) reduction(max:all_jhi) reduction(&:pure_causal) if (size_t(n_q) * n_kv >= 32768)
#endif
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
                if (pure_causal) {
                    const int exp_hi = std::min(n_kv - 1, causal_hi0 + qi);
                    if (lo != 0 || hi < 0 || hi != exp_hi) {
                        pure_causal = 0;
                    } else {
                        uint16x8_t o0 = vdupq_n_u16(0), o1 = vdupq_n_u16(0);
                        int c = 0;
                        const int lim = hi + 1;
                        for (; c + 16 <= lim; c += 16) {
                            o0 = vorrq_u16(o0, vld1q_u16(mu + c));
                            o1 = vorrq_u16(o1, vld1q_u16(mu + c + 8));
                        }
                        o0 = vorrq_u16(o0, o1);
                        for (; c + 8 <= lim; c += 8) {
                            o0 = vorrq_u16(o0, vld1q_u16(mu + c));
                        }
                        uint16_t acc = vmaxvq_u16(o0);
                        for (; c < lim; ++c) {
                            acc |= mu[c];
                        }
                        if (acc != 0) {
                            pure_causal = 0;
                        }
                    }
                }
            }
            if (pure_causal && all_jlo == 0 && causal_hi0 >= 0) {
                causal_base = causal_hi0;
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
        const bool k_contig = (nbk1 == size_t(dk) * sizeof(uint16_t));
        const int n_kv_h = n_h / rk2;
        const bool direct_dst = (dst->nb[0] == sizeof(float)) &&
                                ((dst->nb[1] % sizeof(float)) == 0) &&
                                ((dst->nb[2] % sizeof(float)) == 0);
        if (npu_ok && direct_dst && (rk2 == rv2) && (n_h % rk2 == 0) && (all_jlen <= 4096) &&
            (!mask || (nbm1 % sizeof(uint16_t)) == 0) &&
            (q->nb[0] == sizeof(float)) && ((nbq1 % sizeof(float)) == 0) && ((q->nb[2] % sizeof(float)) == 0) &&
            (k->nb[0] == sizeof(uint16_t)) && ((nbk1 % sizeof(uint16_t)) == 0) && ((k->nb[2] % sizeof(uint16_t)) == 0) &&
            (v->nb[0] == sizeof(uint16_t)) && ((nbv1 % sizeof(uint16_t)) == 0) && ((v->nb[2] % sizeof(uint16_t)) == 0)) {
            const uint32_t q_h_stride = static_cast<uint32_t>(q->nb[2] / sizeof(float));
            const uint32_t q_q_stride = static_cast<uint32_t>(nbq1 / sizeof(float));
            const uint32_t k_h_stride = static_cast<uint32_t>(k->nb[2] / sizeof(uint16_t));
            const uint32_t k_tok_stride = static_cast<uint32_t>(nbk1 / sizeof(uint16_t));
            const uint32_t v_h_stride = static_cast<uint32_t>(v->nb[2] / sizeof(uint16_t));
            const uint32_t v_tok_stride = static_cast<uint32_t>(nbv1 / sizeof(uint16_t));
            if (q_h_stride && q_q_stride && k_tok_stride && v_tok_stride &&
                (n_kv_h == 1 || (k_h_stride && v_h_stride))) {
                const uint16_t * k_ptr = reinterpret_cast<const uint16_t *>(
                    static_cast<const char *>(k->data) + size_t(all_jlo) * nbk1);
                const uint16_t * v_ptr = reinterpret_cast<const uint16_t *>(
                    static_cast<const char *>(v->data) + size_t(all_jlo) * nbv1);
                const uint16_t * mask_ptr = mask
                    ? (reinterpret_cast<const uint16_t *>(mask->data) + all_jlo)
                    : nullptr;
                const uint32_t mask_stride = mask ? static_cast<uint32_t>(nbm1 / sizeof(uint16_t)) : 0;
                const uint32_t out_h_stride = static_cast<uint32_t>(dst->nb[1] / sizeof(float));
                const uint32_t out_q_stride = static_cast<uint32_t>(dst->nb[2] / sizeof(float));
                const int fa_rc = freerknpu_flash_attn_strided(
                    dev, static_cast<uint32_t>(n_kv_h), static_cast<uint32_t>(rk2),
                    static_cast<uint32_t>(n_q), static_cast<uint32_t>(dk), static_cast<uint32_t>(dv),
                    static_cast<uint32_t>(all_jlen), reinterpret_cast<const float *>(q->data),
                    q_h_stride, q_q_stride, scale, k_ptr, k_h_stride, k_tok_stride,
                    v_ptr, v_h_stride, v_tok_stride, mask_ptr, mask_stride, causal_base, logit_softcap,
                    reinterpret_cast<float *>(dst->data), out_h_stride, out_q_stride);
                if (fa_rc == 0) {
                    return GGML_STATUS_SUCCESS;
                }
            }
        }
        const bool batch_kv = npu_ok && (n_kv_h > 1) && (rk2 == rv2) && (n_h % rk2 == 0) &&
                              (all_jlen <= 4096) && (!mask || (nbm1 % sizeof(uint16_t)) == 0);
        const size_t k_head_elems = size_t(all_jlen) * dk;
        const size_t vt_head_elems = size_t(dv) * all_jlen;
        const bool k_batch_contig = k_contig && (k->nb[2] == k_head_elems * sizeof(uint16_t));

        // Single token-major pass over K/V for all KV heads avoids n_kv_h strided cache scans.
        if (batch_kv) {
            try {
                if (!k_batch_contig) {
                    k_tmp.resize(size_t(n_kv_h) * k_head_elems);
                }
                vt_f16.resize(size_t(n_kv_h) * vt_head_elems);
            } catch (const std::bad_alloc &) {
                npu_ok = false;
            }
            if (npu_ok) {
                const int n_j8 = all_jlen / 8;
#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(4) if (size_t(n_kv_h) * dv * all_jlen >= 32768)
#endif
                for (int jb = 0; jb < n_j8; ++jb) {
                    const int jj = jb * 8;
                    if (!k_batch_contig) {
                        for (int j8 = 0; j8 < 8; ++j8) {
                            const char * k_tok = static_cast<const char *>(k->data) + size_t(all_jlo + jj + j8) * nbk1;
                            for (int ik = 0; ik < n_kv_h; ++ik) {
                                std::memcpy(k_tmp.data() + size_t(ik) * k_head_elems + size_t(jj + j8) * dk,
                                            k_tok + size_t(ik) * k->nb[2], size_t(dk) * sizeof(uint16_t));
                            }
                        }
                    }
                    const char * v_t0 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 0) * nbv1;
                    const char * v_t1 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 1) * nbv1;
                    const char * v_t2 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 2) * nbv1;
                    const char * v_t3 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 3) * nbv1;
                    const char * v_t4 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 4) * nbv1;
                    const char * v_t5 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 5) * nbv1;
                    const char * v_t6 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 6) * nbv1;
                    const char * v_t7 = static_cast<const char *>(v->data) + size_t(all_jlo + jj + 7) * nbv1;
                    for (int iv = 0; iv < n_kv_h; ++iv) {
                        const size_t h_off = size_t(iv) * v->nb[2];
                        const uint16_t * vr0 = reinterpret_cast<const uint16_t *>(v_t0 + h_off);
                        const uint16_t * vr1 = reinterpret_cast<const uint16_t *>(v_t1 + h_off);
                        const uint16_t * vr2 = reinterpret_cast<const uint16_t *>(v_t2 + h_off);
                        const uint16_t * vr3 = reinterpret_cast<const uint16_t *>(v_t3 + h_off);
                        const uint16_t * vr4 = reinterpret_cast<const uint16_t *>(v_t4 + h_off);
                        const uint16_t * vr5 = reinterpret_cast<const uint16_t *>(v_t5 + h_off);
                        const uint16_t * vr6 = reinterpret_cast<const uint16_t *>(v_t6 + h_off);
                        const uint16_t * vr7 = reinterpret_cast<const uint16_t *>(v_t7 + h_off);
                        uint16_t * vt_dst = vt_f16.data() + size_t(iv) * vt_head_elems;
                        for (int d0 = 0; d0 < dv; d0 += 8) {
                            uint16x8_t r0 = vld1q_u16(vr0 + d0), r1 = vld1q_u16(vr1 + d0);
                            uint16x8_t r2 = vld1q_u16(vr2 + d0), r3 = vld1q_u16(vr3 + d0);
                            uint16x8_t r4 = vld1q_u16(vr4 + d0), r5 = vld1q_u16(vr5 + d0);
                            uint16x8_t r6 = vld1q_u16(vr6 + d0), r7 = vld1q_u16(vr7 + d0);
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
                                vst1q_u16(vt_dst + size_t(d0 + k8) * all_jlen + jj, vreinterpretq_u16_u64(c[k8]));
                            }
                        }
                    }
                }
                for (int jj = n_j8 * 8; jj < all_jlen; ++jj) {
                    if (!k_batch_contig) {
                        const char * k_tok = static_cast<const char *>(k->data) + size_t(all_jlo + jj) * nbk1;
                        for (int ik = 0; ik < n_kv_h; ++ik) {
                            std::memcpy(k_tmp.data() + size_t(ik) * k_head_elems + size_t(jj) * dk,
                                        k_tok + size_t(ik) * k->nb[2], size_t(dk) * sizeof(uint16_t));
                        }
                    }
                    const char * v_tok = static_cast<const char *>(v->data) + size_t(all_jlo + jj) * nbv1;
                    for (int iv = 0; iv < n_kv_h; ++iv) {
                        const uint16_t * vj = reinterpret_cast<const uint16_t *>(v_tok + size_t(iv) * v->nb[2]);
                        uint16_t * vt_dst = vt_f16.data() + size_t(iv) * vt_head_elems;
                        for (int d0 = 0; d0 < dv; ++d0) {
                            vt_dst[size_t(d0) * all_jlen + jj] = vj[d0];
                        }
                    }
                }
                // Run all n_kv_h KV heads in one continuous NPU/CPU pipeline call.
                const bool direct_dst = (dst->nb[0] == sizeof(float)) &&
                                        ((dst->nb[1] % sizeof(float)) == 0) &&
                                        ((dst->nb[2] % sizeof(float)) == 0);
                if (direct_dst) {
                    bool alloc_ok = true;
                    try {
                        q_f16.resize(size_t(n_h) * n_q * dk);
                    } catch (const std::bad_alloc &) {
                        alloc_ok = false;
                    }
                    if (alloc_ok) {
                        const uint32_t total_q = static_cast<uint32_t>(n_h * n_q);
#ifdef GGML_USE_OPENMP
                        #pragma omp parallel for num_threads(4) if (size_t(total_q) * dk >= 32768)
#endif
                        for (uint32_t r = 0; r < total_q; ++r) {
                            const int h = int(r) / n_q;
                            const int qi = int(r) % n_q;
                            const float * qs = reinterpret_cast<const float *>(
                                static_cast<const char *>(q->data) + size_t(h) * q->nb[2] + size_t(qi) * nbq1);
                            uint16_t * qd = q_f16.data() + size_t(r) * dk;
                            for (int d = 0; d < dk; d += 8) {
                                float32x4_t v0 = vmulq_f32(vld1q_f32(qs + d + 0), vscale);
                                float32x4_t v1 = vmulq_f32(vld1q_f32(qs + d + 4), vscale);
                                vst1q_u16(qd + d, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1))));
                            }
                        }
                        const uint16_t * k_batch_ptr = k_batch_contig
                            ? reinterpret_cast<const uint16_t *>(static_cast<const char *>(k->data) + size_t(all_jlo) * nbk1)
                            : k_tmp.data();
                        const uint16_t * mask_ptr = mask
                            ? (reinterpret_cast<const uint16_t *>(mask->data) + all_jlo)
                            : nullptr;
                        const uint32_t mask_stride = mask ? static_cast<uint32_t>(nbm1 / sizeof(uint16_t)) : 0;
                        const uint32_t out_h_stride = static_cast<uint32_t>(dst->nb[1] / sizeof(float));
                        const uint32_t out_q_stride = static_cast<uint32_t>(dst->nb[2] / sizeof(float));
                        const int fa_rc = freerknpu_flash_attn_f16(
                            dev, static_cast<uint32_t>(n_kv_h), static_cast<uint32_t>(rk2),
                            static_cast<uint32_t>(n_q), static_cast<uint32_t>(dk), static_cast<uint32_t>(dv),
                            static_cast<uint32_t>(all_jlen), q_f16.data(), k_batch_ptr,
                            vt_f16.data(), mask_ptr, mask_stride, causal_base, logit_softcap,
                            reinterpret_cast<float *>(dst->data), out_h_stride, out_q_stride);
                        if (fa_rc == 0) {
                            return GGML_STATUS_SUCCESS;
                        }
                    }
                }
            }
        }

        for (int ha = 0; ha < n_h && npu_ok;) {
            const int ik2 = ha / rk2, iv2 = ha / rv2;
            int hb = ha + 1;
            while (hb < n_h && hb / rk2 == ik2 && hb / rv2 == iv2) {
                ++hb;
            }
            const int gh = hb - ha;
            const char * k_head = static_cast<const char *>(k->data) + size_t(ik2) * k->nb[2];
            const char * v_head = static_cast<const char *>(v->data) + size_t(iv2) * v->nb[2];

            if (!batch_kv) {
                // Extract K and transpose V once per KV head (jj-outer to stream each V row once).
                try {
                    if (!k_contig) {
                        k_tmp.resize(k_head_elems);
                    }
                    vt_f16.resize(vt_head_elems);
                } catch (const std::bad_alloc &) {
                    npu_ok = false;
                    break;
                }
                if (!k_contig) {
#ifdef GGML_USE_OPENMP
                    #pragma omp parallel for num_threads(4) if (size_t(all_jlen) * dk >= 32768)
#endif
                    for (int jj = 0; jj < all_jlen; ++jj) {
                        std::memcpy(k_tmp.data() + size_t(jj) * dk, k_head + size_t(all_jlo + jj) * nbk1,
                                    size_t(dk) * sizeof(uint16_t));
                    }
                }
                const int n_j8 = all_jlen / 8;
#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(4) if (size_t(dv) * all_jlen >= 32768)
#endif
                for (int jb = 0; jb < n_j8; ++jb) {
                    const int jj = jb * 8;
                    const uint16_t * vr0 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 0) * nbv1);
                    const uint16_t * vr1 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 1) * nbv1);
                    const uint16_t * vr2 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 2) * nbv1);
                    const uint16_t * vr3 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 3) * nbv1);
                    const uint16_t * vr4 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 4) * nbv1);
                    const uint16_t * vr5 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 5) * nbv1);
                    const uint16_t * vr6 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 6) * nbv1);
                    const uint16_t * vr7 = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj + 7) * nbv1);
                    for (int d0 = 0; d0 < dv; d0 += 8) {
                        uint16x8_t r0 = vld1q_u16(vr0 + d0), r1 = vld1q_u16(vr1 + d0);
                        uint16x8_t r2 = vld1q_u16(vr2 + d0), r3 = vld1q_u16(vr3 + d0);
                        uint16x8_t r4 = vld1q_u16(vr4 + d0), r5 = vld1q_u16(vr5 + d0);
                        uint16x8_t r6 = vld1q_u16(vr6 + d0), r7 = vld1q_u16(vr7 + d0);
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
                            vst1q_u16(vt_f16.data() + size_t(d0 + k8) * all_jlen + jj, vreinterpretq_u16_u64(c[k8]));
                        }
                    }
                }
                for (int jj = n_j8 * 8; jj < all_jlen; ++jj) {
                    const uint16_t * vj = reinterpret_cast<const uint16_t *>(v_head + size_t(all_jlo + jj) * nbv1);
                    for (int d0 = 0; d0 < dv; ++d0) {
                        vt_f16[size_t(d0) * all_jlen + jj] = vj[d0];
                    }
                }
            }
            const uint16_t * k_all_ptr = k_contig
                ? reinterpret_cast<const uint16_t *>(k_head + size_t(all_jlo) * nbk1)
                : (k_tmp.data() + (batch_kv ? size_t(ik2) * k_head_elems : 0));
            const uint16_t * vt_head_ptr = vt_f16.data() + (batch_kv ? size_t(iv2) * vt_head_elems : 0);

            // Try fused freerknpu_flash_attn_f16 (packs K/Vt once, writes directly into dst).
            if (all_jlen <= 4096 && (!mask || (nbm1 % sizeof(uint16_t)) == 0)) {
                const bool direct_dst = (dst->nb[0] == sizeof(float)) &&
                                        ((dst->nb[1] % sizeof(float)) == 0) &&
                                        ((dst->nb[2] % sizeof(float)) == 0);
                bool alloc_ok = true;
                try {
                    q_f16.resize(size_t(gh) * n_q * dk);
                    if (!direct_dst) {
                        o_f32.resize(size_t(gh) * n_q * dv);
                    }
                } catch (const std::bad_alloc &) {
                    alloc_ok = false;
                }
                if (alloc_ok) {
                    const uint32_t total_q = static_cast<uint32_t>(gh * n_q);
#ifdef GGML_USE_OPENMP
                    #pragma omp parallel for num_threads(4) if (size_t(total_q) * dk >= 32768)
#endif
                    for (uint32_t r = 0; r < total_q; ++r) {
                        const int u = int(r) / n_q;
                        const int qi = int(r) % n_q;
                        const float * qs = reinterpret_cast<const float *>(
                            static_cast<const char *>(q->data) + size_t(ha + u) * q->nb[2] + size_t(qi) * nbq1);
                        uint16_t * qd = q_f16.data() + size_t(r) * dk;
                        for (int d = 0; d < dk; d += 8) {
                            float32x4_t v0 = vmulq_f32(vld1q_f32(qs + d + 0), vscale);
                            float32x4_t v1 = vmulq_f32(vld1q_f32(qs + d + 4), vscale);
                            vst1q_u16(qd + d, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1))));
                        }
                    }
                    const uint16_t * mask_ptr = mask
                        ? (reinterpret_cast<const uint16_t *>(mask->data) + all_jlo)
                        : nullptr;
                    const uint32_t mask_stride = mask ? static_cast<uint32_t>(nbm1 / sizeof(uint16_t)) : 0;
                    const uint32_t out_h_stride = direct_dst ? static_cast<uint32_t>(dst->nb[1] / sizeof(float)) : 0u;
                    const uint32_t out_q_stride = direct_dst ? static_cast<uint32_t>(dst->nb[2] / sizeof(float)) : 0u;
                    float * out_ptr = direct_dst
                        ? (reinterpret_cast<float *>(dst->data) + size_t(ha) * out_h_stride)
                        : o_f32.data();
                    const int fa_rc = freerknpu_flash_attn_f16(
                        dev, 1u, static_cast<uint32_t>(gh), static_cast<uint32_t>(n_q),
                        static_cast<uint32_t>(dk), static_cast<uint32_t>(dv),
                        static_cast<uint32_t>(all_jlen), q_f16.data(), k_all_ptr,
                        vt_head_ptr, mask_ptr, mask_stride, causal_base, logit_softcap,
                        out_ptr, out_h_stride, out_q_stride);
                    if (fa_rc == 0) {
                        if (!direct_dst) {
                            for (int u = 0; u < gh; ++u) {
                                for (int qi = 0; qi < n_q; ++qi) {
                                    std::memcpy(static_cast<char *>(dst->data) + size_t(qi) * dst->nb[2] +
                                                size_t(ha + u) * dst->nb[1],
                                                o_f32.data() + (size_t(u) * n_q + qi) * dv,
                                                size_t(dv) * sizeof(float));
                                }
                            }
                        }
                        ha = hb;
                        continue;
                    }
                }
            }
            std::vector<uint16_t> vt_slice;

            // Cap at 256 rows so S_f32 stays inside 3 MiB L3 and Q*K^T avoids 512-row overhead.
            const int bq_step = std::max(1, std::min(n_q, 256 / gh));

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
                const bool swap_pv = (m_mat > static_cast<uint32_t>(dv)) &&
                    freerknpu_supports_matmul(static_cast<uint32_t>(dv), m_mat, static_cast<uint32_t>(j_len));
                if (!freerknpu_supports_matmul(m_mat, static_cast<uint32_t>(j_len), static_cast<uint32_t>(dk)) ||
                    (!swap_pv && !freerknpu_supports_matmul(m_mat, static_cast<uint32_t>(dv), static_cast<uint32_t>(j_len)))) {
                    npu_ok = false;
                    break;
                }

                try {
                    q_f16.resize(size_t(m_mat) * dk);
                    s_f32.resize(size_t(m_mat) * j_len);
                    p_f16.resize(size_t(m_mat) * j_len);
                    o_f32.resize(size_t(m_mat) * dv);
                    if (j_len != all_jlen) {
                        vt_slice.resize(size_t(dv) * j_len);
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

                const uint16_t * k_ptr = k_all_ptr + size_t(j_lo - all_jlo) * dk;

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

                const uint16_t * vt_ptr = vt_head_ptr;
                if (j_len != all_jlen) {
                    const int j_off = j_lo - all_jlo;
                    for (int d0 = 0; d0 < dv; ++d0) {
                        std::memcpy(vt_slice.data() + size_t(d0) * j_len,
                                    vt_head_ptr + size_t(d0) * all_jlen + j_off,
                                    size_t(j_len) * sizeof(uint16_t));
                    }
                    vt_ptr = vt_slice.data();
                }

                if (swap_pv) {
                    // Compute O^T [dv, m_mat] = Vt [dv, j_len] @ P^T [m_mat, j_len]^T so N=m_mat uses all 3 NPU cores.
                    if (freerknpu_matmul(dev, static_cast<uint32_t>(dv), m_mat, static_cast<uint32_t>(j_len),
                                         vt_ptr, p_f16.data(), o_f32.data()) != 0) {
                        npu_ok = false;
                        break;
                    }
                    for (int u = 0; u < gh; ++u) {
                        int qi = 0;
                        for (; qi + 4 <= bq; qi += 4) {
                            const uint32_t r = static_cast<uint32_t>(u * bq + qi);
                            float * dst0 = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq0 + qi + 0) * dst->nb[2] + size_t(ha + u) * dst->nb[1]);
                            float * dst1 = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq0 + qi + 1) * dst->nb[2] + size_t(ha + u) * dst->nb[1]);
                            float * dst2 = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq0 + qi + 2) * dst->nb[2] + size_t(ha + u) * dst->nb[1]);
                            float * dst3 = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq0 + qi + 3) * dst->nb[2] + size_t(ha + u) * dst->nb[1]);
                            for (int d = 0; d < dv; d += 4) {
                                float32x4_t a0 = vld1q_f32(o_f32.data() + size_t(d + 0) * m_mat + r);
                                float32x4_t a1 = vld1q_f32(o_f32.data() + size_t(d + 1) * m_mat + r);
                                float32x4_t a2 = vld1q_f32(o_f32.data() + size_t(d + 2) * m_mat + r);
                                float32x4_t a3 = vld1q_f32(o_f32.data() + size_t(d + 3) * m_mat + r);
                                float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                                float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                                vst1q_f32(dst0 + d, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                                vst1q_f32(dst1 + d, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                                vst1q_f32(dst2 + d, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                                vst1q_f32(dst3 + d, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                            }
                        }
                        for (; qi < bq; ++qi) {
                            const uint32_t r = static_cast<uint32_t>(u * bq + qi);
                            float * dstr = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq0 + qi) * dst->nb[2] + size_t(ha + u) * dst->nb[1]);
                            for (int d = 0; d < dv; ++d) {
                                dstr[d] = o_f32[size_t(d) * m_mat + r];
                            }
                        }
                    }
                } else {
                    if (freerknpu_matmul(dev, m_mat, static_cast<uint32_t>(dv), static_cast<uint32_t>(j_len),
                                         p_f16.data(), vt_ptr, o_f32.data()) != 0) {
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
            }
            ha = hb;
        }
        if (npu_ok) {
            return GGML_STATUS_SUCCESS;
        }
    }

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    // Split-K token-major FlashDecoding: streams all KV heads of each token contiguously across 4 threads.
    if (n_q == 1 && (!mask || mask->ne[2] == 1) && k->ne[2] >= 1 && v->ne[2] >= 1 && n_h <= 64 &&
        rk2 <= 16 && rv2 <= 16 && (dk % 16) == 0 && (dv % 16) == 0 &&
        (k->ne[2] == 1 || (k->nb[2] >= size_t(dk) * sizeof(uint16_t) && (k->nb[2] % sizeof(uint16_t)) == 0 &&
                           nbk1 >= size_t(k->ne[2]) * k->nb[2])) &&
        (v->ne[2] == 1 || (v->nb[2] >= size_t(dv) * sizeof(uint16_t) && (v->nb[2] % sizeof(uint16_t)) == 0 &&
                           nbv1 >= size_t(v->ne[2]) * v->nb[2]))) {
        const float16_t * mp = mask ? reinterpret_cast<const float16_t *>(mask->data) : nullptr;
        const uint16_t * mu = reinterpret_cast<const uint16_t *>(mp);
        int j_lo = 0, j_hi = n_kv - 1;
        if (mu) {
            find_mask_range_1(mu, n_kv, j_lo, j_hi);
        }
        const int j_len = j_hi >= j_lo ? (j_hi - j_lo + 1) : 0;
        if (j_len == 0) {
            for (int h = 0; h < n_h; ++h) {
                std::memset(static_cast<char *>(dst->data) + size_t(h) * dst->nb[1], 0, size_t(dv) * sizeof(float));
            }
            return GGML_STATUS_SUCCESS;
        }
        if (j_len >= 64) {
            const int n_kv_k = static_cast<int>(k->ne[2]);
            const int n_kv_v = static_cast<int>(v->ne[2]);
            const size_t k_h_stride = (n_kv_k > 1) ? (k->nb[2] / sizeof(uint16_t)) : 0u;
            const size_t v_h_stride = (n_kv_v > 1) ? (v->nb[2] / sizeof(uint16_t)) : 0u;
            alignas(16) float16_t qh[64 * 512];
            const float32x4_t vs = vdupq_n_f32(scale);
            for (int h = 0; h < n_h; ++h) {
                const float * qs = reinterpret_cast<const float *>(static_cast<const char *>(q->data) + size_t(h) * q->nb[2]);
                float16_t * qd = qh + size_t(h) * dk;
                for (int d = 0; d < dk; d += 4) {
                    vst1_f16(qd + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vs)));
                }
            }
            constexpr int MAX_T = 4;
            const int nt = (int64_t(j_len) * n_h * dk >= 131072) ? MAX_T : 1;
            float mx_t[MAX_T][64];
            float l_t[MAX_T][64];
            ctx->fa_s.resize(size_t(j_len) * n_h);
            ctx->fa_o.resize(size_t(nt) * n_h * dv);
            float * sc_all = ctx->fa_s.data();
            float * o_t = ctx->fa_o.data();

            auto run_splitk = [&](int tid, int nw) {
                const int jj0 = j_len * tid / nw;
                const int jj1 = j_len * (tid + 1) / nw;
                const int j_cnt = jj1 - jj0;
                for (int h = 0; h < n_h; ++h) {
                    mx_t[tid][h] = -INFINITY;
                    l_t[tid][h] = 0.0f;
                }
                if (j_cnt <= 0) {
                    return;
                }
                float * sc_loc = sc_all + size_t(jj0) * n_h;
                const char * k_base = static_cast<const char *>(k->data);
                for (int jj = 0; jj < j_cnt; ) {
                    const int j = j_lo + jj0 + jj;
                    if (jj + 4 < j_cnt) {
                        const char * k_pf = k_base + size_t(j + 4) * nbk1;
                        for (int ik = 0; ik < n_kv_k; ++ik) {
                            __builtin_prefetch(k_pf + size_t(ik) * k_h_stride * sizeof(uint16_t), 0, 0);
                        }
                    }
                    if (jj + 1 < j_cnt && (!mu || (mu[j] != 0xfc00u && mu[j + 1] != 0xfc00u))) {
                        float * sc_row0 = sc_loc + size_t(jj) * n_h;
                        float * sc_row1 = sc_loc + size_t(jj + 1) * n_h;
                        const float mv0 = mp ? static_cast<float>(mp[j]) : 0.0f;
                        const float mv1 = mp ? static_cast<float>(mp[j + 1]) : 0.0f;
                        const float16_t * k_row0 = reinterpret_cast<const float16_t *>(k_base + size_t(j) * nbk1);
                        const float16_t * k_row1 = reinterpret_cast<const float16_t *>(k_base + size_t(j + 1) * nbk1);
                        for (int ik = 0; ik < n_kv_k; ++ik) {
                            const float16_t * kj0 = k_row0 + size_t(ik) * k_h_stride;
                            const float16_t * kj1 = k_row1 + size_t(ik) * k_h_stride;
                            for (int u0 = 0; u0 < rk2; u0 += 4) {
                                const int nu = std::min(4, rk2 - u0);
                                const int h0 = ik * rk2 + u0;
                                float16x8_t a0[4], a1[4], b0[4], b1[4];
                                for (int u = 0; u < nu; ++u) {
                                    a0[u] = vdupq_n_f16(0); a1[u] = vdupq_n_f16(0);
                                    b0[u] = vdupq_n_f16(0); b1[u] = vdupq_n_f16(0);
                                }
                                for (int d = 0; d < dk; d += 16) {
                                    const float16x8_t kv00 = vld1q_f16(kj0 + d), kv01 = vld1q_f16(kj0 + d + 8);
                                    const float16x8_t kv10 = vld1q_f16(kj1 + d), kv11 = vld1q_f16(kj1 + d + 8);
                                    for (int u = 0; u < nu; ++u) {
                                        const float16_t * qhu = qh + size_t(h0 + u) * dk + d;
                                        const float16x8_t qv0 = vld1q_f16(qhu), qv1 = vld1q_f16(qhu + 8);
                                        a0[u] = vfmaq_f16(a0[u], qv0, kv00);
                                        a1[u] = vfmaq_f16(a1[u], qv1, kv01);
                                        b0[u] = vfmaq_f16(b0[u], qv0, kv10);
                                        b1[u] = vfmaq_f16(b1[u], qv1, kv11);
                                    }
                                }
                                for (int u = 0; u < nu; ++u) {
                                    float d0 = hsum_f16x8(vaddq_f16(a0[u], a1[u]));
                                    float d1 = hsum_f16x8(vaddq_f16(b0[u], b1[u]));
                                    if (logit_softcap != 0.0f) {
                                        d0 = logit_softcap * std::tanh(d0);
                                        d1 = logit_softcap * std::tanh(d1);
                                    }
                                    const float vq0 = d0 + mv0, vq1 = d1 + mv1;
                                    sc_row0[h0 + u] = vq0;
                                    sc_row1[h0 + u] = vq1;
                                    const float m01 = vq0 > vq1 ? vq0 : vq1;
                                    if (m01 > mx_t[tid][h0 + u]) {
                                        mx_t[tid][h0 + u] = m01;
                                    }
                                }
                            }
                        }
                        jj += 2;
                        continue;
                    }
                    float * sc_row = sc_loc + size_t(jj) * n_h;
                    if (mu && mu[j] == 0xfc00u) {
                        for (int h = 0; h < n_h; ++h) {
                            sc_row[h] = -INFINITY;
                        }
                        ++jj;
                        continue;
                    }
                    const float mv = mp ? static_cast<float>(mp[j]) : 0.0f;
                    const float16_t * k_row = reinterpret_cast<const float16_t *>(k_base + size_t(j) * nbk1);
                    for (int ik = 0; ik < n_kv_k; ++ik) {
                        const float16_t * kj = k_row + size_t(ik) * k_h_stride;
                        for (int u0 = 0; u0 < rk2; u0 += 8) {
                            const int nu = std::min(8, rk2 - u0);
                            const int h0 = ik * rk2 + u0;
                            float16x8_t a0[8], a1[8];
                            for (int u = 0; u < nu; ++u) {
                                a0[u] = vdupq_n_f16(0);
                                a1[u] = vdupq_n_f16(0);
                            }
                            for (int d = 0; d < dk; d += 16) {
                                const float16x8_t kv0 = vld1q_f16(kj + d), kv1 = vld1q_f16(kj + d + 8);
                                for (int u = 0; u < nu; ++u) {
                                    const float16_t * qhu = qh + size_t(h0 + u) * dk + d;
                                    a0[u] = vfmaq_f16(a0[u], vld1q_f16(qhu), kv0);
                                    a1[u] = vfmaq_f16(a1[u], vld1q_f16(qhu + 8), kv1);
                                }
                            }
                            for (int u = 0; u < nu; ++u) {
                                float dot = hsum_f16x8(vaddq_f16(a0[u], a1[u]));
                                if (logit_softcap != 0.0f) {
                                    dot = logit_softcap * std::tanh(dot);
                                }
                                const float vq = dot + mv;
                                sc_row[h0 + u] = vq;
                                if (vq > mx_t[tid][h0 + u]) {
                                    mx_t[tid][h0 + u] = vq;
                                }
                            }
                        }
                    }
                    ++jj;
                }
                const float32x4_t vcut = vdupq_n_f32(-88.0f), vzero = vdupq_n_f32(0.0f);
                float inv_l[64] = {};
                for (int jj = 0; jj < j_cnt; ++jj) {
                    const int j = j_lo + jj0 + jj;
                    if (mu && mu[j] == 0xfc00u) {
                        continue;
                    }
                    float * sc_row = sc_loc + size_t(jj) * n_h;
                    int h = 0;
                    for (; h + 4 <= n_h; h += 4) {
                        float32x4_t vmx = vld1q_f32(mx_t[tid] + h);
                        float32x4_t x = vsubq_f32(vld1q_f32(sc_row + h), vmx);
                        float32x4_t e = vbslq_f32(vcgtq_f32(x, vcut), fast_exp_f32x4(x), vzero);
                        vst1q_f32(sc_row + h, e);
                        vst1q_f32(l_t[tid] + h, vaddq_f32(vld1q_f32(l_t[tid] + h), e));
                    }
                    for (; h < n_h; ++h) {
                        const float x = sc_row[h] - mx_t[tid][h];
                        const float e = (std::isfinite(mx_t[tid][h]) && x > -88.0f) ? std::exp(x) : 0.0f;
                        sc_row[h] = e;
                        l_t[tid][h] += e;
                    }
                }
                for (int h = 0; h < n_h; ++h) {
                    if (!std::isfinite(mx_t[tid][h])) {
                        l_t[tid][h] = 0.0f;
                    }
                    inv_l[h] = (l_t[tid][h] > 0.0f) ? (1.0f / l_t[tid][h]) : 0.0f;
                }

                alignas(16) float16_t acc_stack[8192];
                std::vector<float16_t> acc_heap;
                float16_t * acc_h = acc_stack;
                const size_t acc_n = size_t(n_h) * dv;
                if (acc_n > 8192) {
                    acc_heap.resize(acc_n);
                    acc_h = acc_heap.data();
                }
                std::memset(acc_h, 0, acc_n * sizeof(float16_t));
                const char * v_base = static_cast<const char *>(v->data);
                for (int jb = 0; jb < j_cnt; jb += 4) {
                    const float * sc_blk[4];
                    const float16_t * vr_blk[4];
                    int nb_tok = 0;
                    const int j_lim = std::min(j_cnt, jb + 4);
                    for (int jj = jb; jj < j_lim; ++jj) {
                        const int j = j_lo + jj0 + jj;
                        if (mu && mu[j] == 0xfc00u) {
                            continue;
                        }
                        sc_blk[nb_tok] = sc_loc + size_t(jj) * n_h;
                        vr_blk[nb_tok] = reinterpret_cast<const float16_t *>(v_base + size_t(j) * nbv1);
                        ++nb_tok;
                    }
                    if (nb_tok == 0) {
                        continue;
                    }
                    if (jb + 4 < j_cnt) {
                        const int j_pf0 = j_lo + jj0 + jb + 4;
                        if (!mu || mu[j_pf0] != 0xfc00u) {
                            const char * v_pf = v_base + size_t(j_pf0) * nbv1;
                            for (int iv = 0; iv < n_kv_v; ++iv) {
                                __builtin_prefetch(v_pf + size_t(iv) * v_h_stride * sizeof(uint16_t), 0, 0);
                            }
                        }
                    }
                    for (int iv = 0; iv < n_kv_v; ++iv) {
                        const int h0 = iv * rv2;
                        if (rv2 == 1) {
                            const float16_t * vp[4];
                            float16_t pv[4];
                            int nz = 0;
                            for (int b = 0; b < nb_tok; ++b) {
                                const float16_t p = static_cast<float16_t>(sc_blk[b][h0] * inv_l[h0]);
                                if (p != static_cast<float16_t>(0.0f)) {
                                    vp[nz] = vr_blk[b] + size_t(iv) * v_h_stride;
                                    pv[nz] = p;
                                    ++nz;
                                }
                            }
                            if (nz == 0) {
                                continue;
                            }
                            float16_t * ah = acc_h + size_t(h0) * dv;
                            for (int d0 = 0; d0 < dv; d0 += 16) {
                                float16x8_t a0 = vld1q_f16(ah + d0), a1 = vld1q_f16(ah + d0 + 8);
                                for (int k = 0; k < nz; ++k) {
                                    a0 = vfmaq_n_f16(a0, vld1q_f16(vp[k] + d0), pv[k]);
                                    a1 = vfmaq_n_f16(a1, vld1q_f16(vp[k] + d0 + 8), pv[k]);
                                }
                                vst1q_f16(ah + d0, a0);
                                vst1q_f16(ah + d0 + 8, a1);
                            }
                        } else if (rv2 == 2) {
                            const float16_t * vp[4];
                            float16_t p0v[4], p1v[4];
                            int nz = 0;
                            for (int b = 0; b < nb_tok; ++b) {
                                const float16_t p0 = static_cast<float16_t>(sc_blk[b][h0 + 0] * inv_l[h0 + 0]);
                                const float16_t p1 = static_cast<float16_t>(sc_blk[b][h0 + 1] * inv_l[h0 + 1]);
                                if (p0 != static_cast<float16_t>(0.0f) || p1 != static_cast<float16_t>(0.0f)) {
                                    vp[nz] = vr_blk[b] + size_t(iv) * v_h_stride;
                                    p0v[nz] = p0;
                                    p1v[nz] = p1;
                                    ++nz;
                                }
                            }
                            if (nz == 0) {
                                continue;
                            }
                            float16_t * ah0 = acc_h + size_t(h0 + 0) * dv;
                            float16_t * ah1 = acc_h + size_t(h0 + 1) * dv;
                            for (int d0 = 0; d0 < dv; d0 += 16) {
                                float16x8_t a00 = vld1q_f16(ah0 + d0), a01 = vld1q_f16(ah0 + d0 + 8);
                                float16x8_t a10 = vld1q_f16(ah1 + d0), a11 = vld1q_f16(ah1 + d0 + 8);
                                for (int k = 0; k < nz; ++k) {
                                    const float16x8_t vv0 = vld1q_f16(vp[k] + d0), vv1 = vld1q_f16(vp[k] + d0 + 8);
                                    a00 = vfmaq_n_f16(a00, vv0, p0v[k]);
                                    a01 = vfmaq_n_f16(a01, vv1, p0v[k]);
                                    a10 = vfmaq_n_f16(a10, vv0, p1v[k]);
                                    a11 = vfmaq_n_f16(a11, vv1, p1v[k]);
                                }
                                vst1q_f16(ah0 + d0, a00);
                                vst1q_f16(ah0 + d0 + 8, a01);
                                vst1q_f16(ah1 + d0, a10);
                                vst1q_f16(ah1 + d0 + 8, a11);
                            }
                        } else {
                            for (int b = 0; b < nb_tok; ++b) {
                                const float * sc_row = sc_blk[b];
                                const float16_t * vj = vr_blk[b] + size_t(iv) * v_h_stride;
                                float16_t p_loc[16];
                                int u_nz[16];
                                int n_nz = 0;
                                for (int u = 0; u < rv2; ++u) {
                                    const float16_t p = static_cast<float16_t>(sc_row[h0 + u] * inv_l[h0 + u]);
                                    if (p != static_cast<float16_t>(0.0f)) {
                                        p_loc[n_nz] = p;
                                        u_nz[n_nz] = u;
                                        ++n_nz;
                                    }
                                }
                                if (n_nz == 0) {
                                    continue;
                                }
                                if (n_nz == 1) {
                                    const float16_t p0 = p_loc[0];
                                    float16_t * ah0 = acc_h + size_t(h0 + u_nz[0]) * dv;
                                    for (int d0 = 0; d0 < dv; d0 += 16) {
                                        vst1q_f16(ah0 + d0, vfmaq_n_f16(vld1q_f16(ah0 + d0), vld1q_f16(vj + d0), p0));
                                        vst1q_f16(ah0 + d0 + 8, vfmaq_n_f16(vld1q_f16(ah0 + d0 + 8), vld1q_f16(vj + d0 + 8), p0));
                                    }
                                } else {
                                    for (int d0 = 0; d0 < dv; d0 += 16) {
                                        const float16x8_t vv0 = vld1q_f16(vj + d0), vv1 = vld1q_f16(vj + d0 + 8);
                                        for (int k_nz = 0; k_nz < n_nz; ++k_nz) {
                                            float16_t * ah = acc_h + size_t(h0 + u_nz[k_nz]) * dv + d0;
                                            vst1q_f16(ah, vfmaq_n_f16(vld1q_f16(ah), vv0, p_loc[k_nz]));
                                            vst1q_f16(ah + 8, vfmaq_n_f16(vld1q_f16(ah + 8), vv1, p_loc[k_nz]));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                float * ot_base = o_t + size_t(tid) * n_h * dv;
                for (int h = 0; h < n_h; ++h) {
                    const float16_t * ah = acc_h + size_t(h) * dv;
                    float * od = ot_base + size_t(h) * dv;
                    for (int d0 = 0; d0 < dv; d0 += 8) {
                        const float16x8_t vh = vld1q_f16(ah + d0);
                        vst1q_f32(od + d0 + 0, vcvt_f32_f16(vget_low_f16(vh)));
                        vst1q_f32(od + d0 + 4, vcvt_f32_f16(vget_high_f16(vh)));
                    }
                }
            };

#ifdef GGML_USE_OPENMP
            if (nt > 1) {
                #pragma omp parallel for num_threads(nt)
                for (int t = 0; t < nt; ++t) {
                    run_splitk(t, nt);
                }
            } else
#endif
            {
                for (int t = 0; t < nt; ++t) {
                    run_splitk(t, nt);
                }
            }

            for (int h = 0; h < n_h; ++h) {
                float m_all = -INFINITY;
                for (int t = 0; t < nt; ++t) {
                    if (l_t[t][h] > 0.0f && mx_t[t][h] > m_all) {
                        m_all = mx_t[t][h];
                    }
                }
                float * oi = reinterpret_cast<float *>(static_cast<char *>(dst->data) + size_t(h) * dst->nb[1]);
                if (!std::isfinite(m_all)) {
                    std::memset(oi, 0, size_t(dv) * sizeof(float));
                    continue;
                }
                float wt[MAX_T];
                float w_sum = 0.0f;
                for (int t = 0; t < nt; ++t) {
                    wt[t] = (l_t[t][h] > 0.0f && mx_t[t][h] - m_all > -88.0f)
                        ? l_t[t][h] * std::exp(mx_t[t][h] - m_all) : 0.0f;
                    w_sum += wt[t];
                }
                const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
                for (int t = 0; t < nt; ++t) {
                    wt[t] *= inv_w;
                }
                for (int d0 = 0; d0 < dv; d0 += 4) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int t = 0; t < nt; ++t) {
                        if (wt[t] > 0.0f) {
                            acc = vfmaq_n_f32(acc, vld1q_f32(o_t + (size_t(t) * n_h + h) * dv + d0), wt[t]);
                        }
                    }
                    vst1q_f32(oi + d0, acc);
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }
#endif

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
                            if (jj + 4 < j_len) {
                                __builtin_prefetch(k_head + size_t(j + 4) * nbk1, 0, 0);
                            }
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
                        // Stream each V row once across all dv lanes to avoid nbv1-stride cache thrashing.
                        alignas(16) float16_t acc_v[8][512];
                        for (int u = 0; u < gh; ++u) {
                            std::memset(acc_v[u], 0, size_t(dv) * sizeof(float16_t));
                        }
                        for (int kjj = 0; kjj < j_len; ++kjj) {
                            if (kjj + 4 < j_len) {
                                __builtin_prefetch(v_head + size_t(j_lo + kjj + 4) * nbv1, 0, 0);
                            }
                            const float16x8_t vp = vld1q_f16(sc16_buf + size_t(kjj) * 8);
                            if (vmaxvq_u16(vreinterpretq_u16_f16(vp)) == 0) {
                                continue;
                            }
                            const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1);
                            for (int d0 = 0; d0 < dv; d0 += 16) {
                                const float16x8_t vv0 = vld1q_f16(vj + d0), vv1 = vld1q_f16(vj + d0 + 8);
                                switch (gh) {
                                    case 8:
                                        vst1q_f16(acc_v[7] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[7] + d0), vv0, vp, 7));
                                        vst1q_f16(acc_v[7] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[7] + d0 + 8), vv1, vp, 7));
                                        [[fallthrough]];
                                    case 7:
                                        vst1q_f16(acc_v[6] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[6] + d0), vv0, vp, 6));
                                        vst1q_f16(acc_v[6] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[6] + d0 + 8), vv1, vp, 6));
                                        [[fallthrough]];
                                    case 6:
                                        vst1q_f16(acc_v[5] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[5] + d0), vv0, vp, 5));
                                        vst1q_f16(acc_v[5] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[5] + d0 + 8), vv1, vp, 5));
                                        [[fallthrough]];
                                    case 5:
                                        vst1q_f16(acc_v[4] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[4] + d0), vv0, vp, 4));
                                        vst1q_f16(acc_v[4] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[4] + d0 + 8), vv1, vp, 4));
                                        [[fallthrough]];
                                    case 4:
                                        vst1q_f16(acc_v[3] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[3] + d0), vv0, vp, 3));
                                        vst1q_f16(acc_v[3] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[3] + d0 + 8), vv1, vp, 3));
                                        [[fallthrough]];
                                    case 3:
                                        vst1q_f16(acc_v[2] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[2] + d0), vv0, vp, 2));
                                        vst1q_f16(acc_v[2] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[2] + d0 + 8), vv1, vp, 2));
                                        [[fallthrough]];
                                    default:
                                        vst1q_f16(acc_v[1] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[1] + d0), vv0, vp, 1));
                                        vst1q_f16(acc_v[1] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[1] + d0 + 8), vv1, vp, 1));
                                        vst1q_f16(acc_v[0] + d0, vfmaq_laneq_f16(vld1q_f16(acc_v[0] + d0), vv0, vp, 0));
                                        vst1q_f16(acc_v[0] + d0 + 8, vfmaq_laneq_f16(vld1q_f16(acc_v[0] + d0 + 8), vv1, vp, 0));
                                        break;
                                }
                            }
                        }
                        for (int u = 0; u < gh; ++u) {
                            float * oi = reinterpret_cast<float *>(
                                static_cast<char *>(dst->data) + size_t(iq) * dst->nb[2] + size_t(hg + u) * dst->nb[1]);
                            for (int d0 = 0; d0 < dv; d0 += 16) {
                                float16x8_t b0 = vld1q_f16(acc_v[u] + d0);
                                float16x8_t b1 = vld1q_f16(acc_v[u] + d0 + 8);
                                vst1q_f32(oi + d0 +  0, vcvt_f32_f16(vget_low_f16(b0)));
                                vst1q_f32(oi + d0 +  4, vcvt_f32_f16(vget_high_f16(b0)));
                                vst1q_f32(oi + d0 +  8, vcvt_f32_f16(vget_low_f16(b1)));
                                vst1q_f32(oi + d0 + 12, vcvt_f32_f16(vget_high_f16(b1)));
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
                        if (jj + 4 < j_len) {
                            __builtin_prefetch(k_head + size_t(j + 4) * nbk1, 0, 0);
                        }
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
                    alignas(16) float16_t acc_v[512];
                    std::memset(acc_v, 0, size_t(dv) * sizeof(float16_t));
                    for (int kjj = 0; kjj < j_len; ++kjj) {
                        if (kjj + 4 < j_len) {
                            __builtin_prefetch(v_head + size_t(j_lo + kjj + 4) * nbv1, 0, 0);
                        }
                        if (s[kjj] == 0.0f) {
                            continue;
                        }
                        const float16_t p = static_cast<float16_t>(s[kjj] * inv_s);
                        if (p == static_cast<float16_t>(0.0f)) {
                            continue;
                        }
                        const float16_t * vj = reinterpret_cast<const float16_t *>(v_head + size_t(j_lo + kjj) * nbv1);
                        for (int d0 = 0; d0 < dv; d0 += 16) {
                            vst1q_f16(acc_v + d0, vfmaq_n_f16(vld1q_f16(acc_v + d0), vld1q_f16(vj + d0), p));
                            vst1q_f16(acc_v + d0 + 8, vfmaq_n_f16(vld1q_f16(acc_v + d0 + 8), vld1q_f16(vj + d0 + 8), p));
                        }
                    }
                    for (int d0 = 0; d0 < dv; d0 += 16) {
                        float16x8_t b0 = vld1q_f16(acc_v + d0), b1 = vld1q_f16(acc_v + d0 + 8);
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

static bool freerknpu_supports_rms_norm(const ggml_tensor * op) {
    return op->op == GGML_OP_RMS_NORM && op->src[0] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
           ggml_are_same_shape(op->src[0], op);
}

static ggml_status ggml_backend_freerknpu_compute_rms_norm(
        const ggml_tensor * op, const ggml_tensor * mul_w, ggml_tensor * dst,
        const ggml_tensor * gate_silu = nullptr) {
    const ggml_tensor * src = op->src[0];
    float eps = 0.0f;
    std::memcpy(&eps, op->op_params, sizeof(float));
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const size_t nb01 = src->nb[1], nb02 = src->nb[2], nb03 = src->nb[3];
    const size_t nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];
    const size_t gnb1 = gate_silu ? gate_silu->nb[1] : 0;
    const size_t gnb2 = gate_silu ? gate_silu->nb[2] : 0;
    const size_t gnb3 = gate_silu ? gate_silu->nb[3] : 0;
    const float * w = mul_w ? static_cast<const float *>(mul_w->data) : nullptr;
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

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
            const float scale = 1.0f / std::sqrt(sum / static_cast<float>(ne0) + eps);
            const float32x4_t vsc = vdupq_n_f32(scale);
            i = 0;
            if (gate_silu) {
                const float * g = reinterpret_cast<const float *>(
                    static_cast<const char *>(gate_silu->data) + i1 * gnb1 + i2 * gnb2 + i3 * gnb3);
                if (w) {
                    for (; i + 8 <= ne0; i += 8) {
                        float32x4_t n0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vsc), vld1q_f32(w + i));
                        float32x4_t n1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vsc), vld1q_f32(w + i + 4));
                        vst1q_f32(y + i,     vmulq_f32(n0, silu_f32x4(vld1q_f32(g + i))));
                        vst1q_f32(y + i + 4, vmulq_f32(n1, silu_f32x4(vld1q_f32(g + i + 4))));
                    }
                    for (; i < ne0; ++i) {
                        const float gv = g[i];
                        y[i] = ((x[i] * scale) * w[i]) * (gv / (1.0f + std::exp(-gv)));
                    }
                } else {
                    for (; i + 8 <= ne0; i += 8) {
                        float32x4_t n0 = vmulq_f32(vld1q_f32(x + i),     vsc);
                        float32x4_t n1 = vmulq_f32(vld1q_f32(x + i + 4), vsc);
                        vst1q_f32(y + i,     vmulq_f32(n0, silu_f32x4(vld1q_f32(g + i))));
                        vst1q_f32(y + i + 4, vmulq_f32(n1, silu_f32x4(vld1q_f32(g + i + 4))));
                    }
                    for (; i < ne0; ++i) {
                        const float gv = g[i];
                        y[i] = (x[i] * scale) * (gv / (1.0f + std::exp(-gv)));
                    }
                }
            } else if (w) {
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(y + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vsc), vld1q_f32(w + i)));
                    vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vsc), vld1q_f32(w + i + 4)));
                }
                for (; i < ne0; ++i) {
                    y[i] = (x[i] * scale) * w[i];
                }
            } else {
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(y + i,     vmulq_f32(vld1q_f32(x + i),     vsc));
                    vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vsc));
                }
                for (; i < ne0; ++i) {
                    y[i] = x[i] * scale;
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

static bool freerknpu_supports_bin_f32(const ggml_tensor * op) {
    if (!op->src[0] || !op->src[1]) {
        return false;
    }
    const ggml_tensor * a = op->src[0], * b = op->src[1];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(a, op) || !ggml_can_repeat(b, a)) {
        return false;
    }
    if (a->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    return (b->ne[0] == a->ne[0] && b->nb[0] == sizeof(float)) || b->ne[0] == 1;
}

template <int BinOp>
static ggml_status ggml_backend_freerknpu_compute_bin_f32(ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int64_t ne0 = a->ne[0], ne1 = a->ne[1], ne2 = a->ne[2], ne3 = a->ne[3];
    const int64_t nb10 = b->ne[0], nb11 = b->ne[1], nb12 = b->ne[2], nb13 = b->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * pa = reinterpret_cast<const float *>(
                static_cast<const char *>(a->data) + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
            const float * pb = reinterpret_cast<const float *>(
                static_cast<const char *>(b->data) + (i1 % nb11) * b->nb[1] +
                (i2 % nb12) * b->nb[2] + (i3 % nb13) * b->nb[3]);
            float * pd = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            int64_t i = 0;
            if (nb10 == 1) {
                const float bv = pb[0];
                const float32x4_t vb = vdupq_n_f32(bv);
                for (; i + 8 <= ne0; i += 8) {
                    if constexpr (BinOp == 1) {
                        vst1q_f32(pd + i,     vmulq_f32(vld1q_f32(pa + i),     vb));
                        vst1q_f32(pd + i + 4, vmulq_f32(vld1q_f32(pa + i + 4), vb));
                    } else if constexpr (BinOp == 2) {
                        vst1q_f32(pd + i,     vsubq_f32(vld1q_f32(pa + i),     vb));
                        vst1q_f32(pd + i + 4, vsubq_f32(vld1q_f32(pa + i + 4), vb));
                    } else if constexpr (BinOp == 3) {
                        vst1q_f32(pd + i,     vdivq_f32(vld1q_f32(pa + i),     vb));
                        vst1q_f32(pd + i + 4, vdivq_f32(vld1q_f32(pa + i + 4), vb));
                    } else {
                        vst1q_f32(pd + i,     vaddq_f32(vld1q_f32(pa + i),     vb));
                        vst1q_f32(pd + i + 4, vaddq_f32(vld1q_f32(pa + i + 4), vb));
                    }
                }
                for (; i < ne0; ++i) {
                    pd[i] = BinOp == 1 ? (pa[i] * bv) : BinOp == 2 ? (pa[i] - bv) : BinOp == 3 ? (pa[i] / bv) : (pa[i] + bv);
                }
            } else {
                for (; i + 8 <= ne0; i += 8) {
                    if constexpr (BinOp == 1) {
                        vst1q_f32(pd + i,     vmulq_f32(vld1q_f32(pa + i),     vld1q_f32(pb + i)));
                        vst1q_f32(pd + i + 4, vmulq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4)));
                    } else if constexpr (BinOp == 2) {
                        vst1q_f32(pd + i,     vsubq_f32(vld1q_f32(pa + i),     vld1q_f32(pb + i)));
                        vst1q_f32(pd + i + 4, vsubq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4)));
                    } else if constexpr (BinOp == 3) {
                        vst1q_f32(pd + i,     vdivq_f32(vld1q_f32(pa + i),     vld1q_f32(pb + i)));
                        vst1q_f32(pd + i + 4, vdivq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4)));
                    } else {
                        vst1q_f32(pd + i,     vaddq_f32(vld1q_f32(pa + i),     vld1q_f32(pb + i)));
                        vst1q_f32(pd + i + 4, vaddq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4)));
                    }
                }
                for (; i < ne0; ++i) {
                    pd[i] = BinOp == 1 ? (pa[i] * pb[i]) : BinOp == 2 ? (pa[i] - pb[i]) : BinOp == 3 ? (pa[i] / pb[i]) : (pa[i] + pb[i]);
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

static bool freerknpu_supports_elem_f32(const ggml_tensor * op) {
    return op->src[0] && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
           ggml_are_same_shape(op->src[0], op);
}

template <bool IsSqrt>
static ggml_status ggml_backend_freerknpu_compute_sqr_sqrt(ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x = reinterpret_cast<const float *>(
                static_cast<const char *>(src->data) + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
            float * y = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            int64_t i = 0;
            for (; i + 8 <= ne0; i += 8) {
                float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
                if constexpr (IsSqrt) {
                    vst1q_f32(y + i,     vsqrtq_f32(v0));
                    vst1q_f32(y + i + 4, vsqrtq_f32(v1));
                } else {
                    vst1q_f32(y + i,     vmulq_f32(v0, v0));
                    vst1q_f32(y + i + 4, vmulq_f32(v1, v1));
                }
            }
            for (; i < ne0; ++i) {
                y[i] = IsSqrt ? std::sqrt(x[i]) : (x[i] * x[i]);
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

static bool freerknpu_supports_sum_rows_mean(const ggml_tensor * op) {
    return op->src[0] && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
           op->ne[0] == 1 && op->ne[1] == op->src[0]->ne[1] &&
           op->ne[2] == op->src[0]->ne[2] && op->ne[3] == op->src[0]->ne[3];
}

template <bool IsMean>
static ggml_status ggml_backend_freerknpu_compute_sum_rows_mean(ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const float inv_ne0 = IsMean && ne0 > 0 ? 1.0f / static_cast<float>(ne0) : 1.0f;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x = reinterpret_cast<const float *>(
                static_cast<const char *>(src->data) + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
            float * y = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            int64_t i = 0;
            for (; i + 16 <= ne0; i += 16) {
                s0 = vaddq_f32(s0, vld1q_f32(x + i));
                s1 = vaddq_f32(s1, vld1q_f32(x + i + 4));
                s2 = vaddq_f32(s2, vld1q_f32(x + i + 8));
                s3 = vaddq_f32(s3, vld1q_f32(x + i + 12));
            }
            s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            for (; i + 4 <= ne0; i += 4) {
                s0 = vaddq_f32(s0, vld1q_f32(x + i));
            }
            float sum = vaddvq_f32(s0);
            for (; i < ne0; ++i) {
                sum += x[i];
            }
            y[0] = IsMean ? (sum * inv_ne0) : sum;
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

static bool freerknpu_supports_scale(const ggml_tensor * op) {
    return op->op == GGML_OP_SCALE && op->src[0] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
           ggml_are_same_shape(op->src[0], op);
}

static ggml_status ggml_backend_freerknpu_compute_scale(ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    float s = 1.0f, b = 0.0f;
    std::memcpy(&s, reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));
    std::memcpy(&b, reinterpret_cast<const float *>(dst->op_params) + 1, sizeof(float));
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        const float32x4_t vs = vdupq_n_f32(s), vb = vdupq_n_f32(b);
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x = reinterpret_cast<const float *>(
                static_cast<const char *>(src->data) + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
            float * y = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            int64_t i = 0;
            if (b == 0.0f) {
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(y + i,     vmulq_f32(vld1q_f32(x + i),     vs));
                    vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vs));
                }
                for (; i < ne0; ++i) {
                    y[i] = x[i] * s;
                }
            } else {
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(y + i,     vfmaq_f32(vb, vld1q_f32(x + i),     vs));
                    vst1q_f32(y + i + 4, vfmaq_f32(vb, vld1q_f32(x + i + 4), vs));
                }
                for (; i < ne0; ++i) {
                    y[i] = x[i] * s + b;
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

static bool freerknpu_supports_unary(const ggml_tensor * op) {
    if (op->op != GGML_OP_UNARY || !op->src[0] ||
        op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 ||
        op->src[0]->nb[0] != sizeof(float) || op->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(op->src[0], op)) {
        return false;
    }
    const ggml_unary_op uop = ggml_get_unary_op(op);
    return uop == GGML_UNARY_OP_GELU || uop == GGML_UNARY_OP_SILU ||
           uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SOFTPLUS ||
           uop == GGML_UNARY_OP_TANH || uop == GGML_UNARY_OP_RELU;
}

static ggml_status ggml_backend_freerknpu_compute_unary(ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const ggml_unary_op uop = ggml_get_unary_op(dst);
    const int64_t ne0 = src->ne[0], ne1 = src->ne[1], ne2 = src->ne[2], ne3 = src->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * ne0 >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1;
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i3 = r / (ne1 * ne2);
            const float * x = reinterpret_cast<const float *>(
                static_cast<const char *>(src->data) + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
            float * y = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
            int64_t i = 0;
            if (uop == GGML_UNARY_OP_GELU) {
                for (; i + 4 <= ne0; i += 4) {
                    vst1q_f32(y + i, gelu_f32x4(vld1q_f32(x + i)));
                }
                for (; i < ne0; ++i) {
                    const float v = x[i];
                    y[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
                }
            } else if (uop == GGML_UNARY_OP_SILU) {
                for (; i + 4 <= ne0; i += 4) {
                    vst1q_f32(y + i, silu_f32x4(vld1q_f32(x + i)));
                }
                for (; i < ne0; ++i) {
                    const float v = x[i];
                    y[i] = v / (1.0f + std::exp(-v));
                }
            } else if (uop == GGML_UNARY_OP_SIGMOID) {
                for (; i + 4 <= ne0; i += 4) {
                    vst1q_f32(y + i, sigmoid_f32x4(vld1q_f32(x + i)));
                }
                for (; i < ne0; ++i) {
                    y[i] = 1.0f / (1.0f + std::exp(-x[i]));
                }
            } else if (uop == GGML_UNARY_OP_TANH) {
                for (; i + 4 <= ne0; i += 4) {
                    vst1q_f32(y + i, fast_tanh_f32x4(vld1q_f32(x + i)));
                }
                for (; i < ne0; ++i) {
                    y[i] = std::tanh(x[i]);
                }
            } else if (uop == GGML_UNARY_OP_RELU) {
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(y + i,     vmaxq_f32(vld1q_f32(x + i),     vzero));
                    vst1q_f32(y + i + 4, vmaxq_f32(vld1q_f32(x + i + 4), vzero));
                }
                for (; i < ne0; ++i) {
                    y[i] = x[i] > 0.0f ? x[i] : 0.0f;
                }
            } else {
                for (; i + 4 <= ne0; i += 4) {
                    vst1q_f32(y + i, softplus_f32x4(vld1q_f32(x + i)));
                }
                for (; i < ne0; ++i) {
                    const float v = x[i];
                    y[i] = v > 20.0f ? v : std::log1p(std::exp(v));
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

static bool freerknpu_supports_ssm_conv(const ggml_tensor * op) {
    if (op->op != GGML_OP_SSM_CONV || !op->src[0] || !op->src[1]) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0], * s1 = op->src[1];
    return op->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
           s0->nb[0] == sizeof(float) && s1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
           s0->nb[1] == size_t(s0->ne[0]) * sizeof(float) &&
           s1->nb[1] == size_t(s1->ne[0]) * sizeof(float);
}

static ggml_status ggml_backend_freerknpu_compute_ssm_conv(ggml_tensor * op, ggml_tensor * silu_out = nullptr) {
    const ggml_tensor * src0 = op->src[0], * src1 = op->src[1];
    ggml_tensor * dst = silu_out ? silu_out : op;
    const bool apply_silu = silu_out != nullptr;
    const int64_t nc = src1->ne[0], nr = src0->ne[1];
    const int64_t n_t = dst->ne[1], n_s = dst->ne[2];
    const int nw = (n_s * n_t * nr * nc >= 32768) ? std::min<int>(4, static_cast<int>(nr)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t nq = nr / 4;
        const int64_t q0 = nq * tid / n_w;
        const int64_t q1 = nq * (tid + 1) / n_w;
        const int64_t r0 = q0 * 4;
        const int64_t r1 = (tid + 1 == n_w) ? nr : q1 * 4;
        const size_t s_nb1 = src0->nb[1], c_nb1 = src1->nb[1], d_nb1 = dst->nb[1];
        const char * c_base = static_cast<const char *>(src1->data);
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            const char * s_seq = static_cast<const char *>(src0->data) + i3 * src0->nb[2];
            char * d_seq = static_cast<char *>(dst->data) + i3 * dst->nb[2];
            if (nc == 4) {
                const int64_t r1_4 = r0 + ((r1 - r0) & ~int64_t(3));
                if (n_t == 1) {
                    float * d0 = reinterpret_cast<float *>(d_seq);
                    for (int64_t i1 = r0; i1 < r1_4; i1 += 4) {
                        const float32x4_t p0 = vmulq_f32(
                            vld1q_f32(reinterpret_cast<const float *>(s_seq + (i1 + 0) * s_nb1)),
                            vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 0) * c_nb1)));
                        const float32x4_t p1 = vmulq_f32(
                            vld1q_f32(reinterpret_cast<const float *>(s_seq + (i1 + 1) * s_nb1)),
                            vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 1) * c_nb1)));
                        const float32x4_t p2 = vmulq_f32(
                            vld1q_f32(reinterpret_cast<const float *>(s_seq + (i1 + 2) * s_nb1)),
                            vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 2) * c_nb1)));
                        const float32x4_t p3 = vmulq_f32(
                            vld1q_f32(reinterpret_cast<const float *>(s_seq + (i1 + 3) * s_nb1)),
                            vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 3) * c_nb1)));
                        float32x4_t vt = vpaddq_f32(vpaddq_f32(p0, p1), vpaddq_f32(p2, p3));
                        if (apply_silu) {
                            vt = silu_f32x4(vt);
                        }
                        vst1q_f32(d0 + i1, vt);
                    }
                } else {
                    // Stage 16x32 outputs in L1 to avoid 4-way set-aliasing on large power-of-2 channel strides.
                    alignas(64) float out_tile[16][36];
                    for (int64_t cb = r0; cb < r1_4; cb += 32) {
                        const int64_t cb_len = std::min<int64_t>(32, r1_4 - cb);
                        for (int64_t tb = 0; tb < n_t; tb += 16) {
                            const int64_t tb_len = std::min<int64_t>(16, n_t - tb);
                            const int64_t tb_len4 = tb_len & ~int64_t(3);
                            for (int64_t ci = 0; ci < cb_len; ci += 4) {
                                const int64_t i1 = cb + ci;
                                const float * s0 = reinterpret_cast<const float *>(s_seq + (i1 + 0) * s_nb1);
                                const float * s1 = reinterpret_cast<const float *>(s_seq + (i1 + 1) * s_nb1);
                                const float * s2 = reinterpret_cast<const float *>(s_seq + (i1 + 2) * s_nb1);
                                const float * s3 = reinterpret_cast<const float *>(s_seq + (i1 + 3) * s_nb1);
                                const float32x4_t k0 = vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 0) * c_nb1));
                                const float32x4_t k1 = vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 1) * c_nb1));
                                const float32x4_t k2 = vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 2) * c_nb1));
                                const float32x4_t k3 = vld1q_f32(reinterpret_cast<const float *>(c_base + (i1 + 3) * c_nb1));
                                int64_t dt = 0;
                                for (; dt < tb_len4; dt += 4) {
                                    const int64_t t = tb + dt;
                                    float32x4_t v0 = vmulq_laneq_f32(vld1q_f32(s0 + t), k0, 0);
                                    v0 = vfmaq_laneq_f32(v0, vld1q_f32(s0 + t + 1), k0, 1);
                                    v0 = vfmaq_laneq_f32(v0, vld1q_f32(s0 + t + 2), k0, 2);
                                    v0 = vfmaq_laneq_f32(v0, vld1q_f32(s0 + t + 3), k0, 3);
                                    float32x4_t v1 = vmulq_laneq_f32(vld1q_f32(s1 + t), k1, 0);
                                    v1 = vfmaq_laneq_f32(v1, vld1q_f32(s1 + t + 1), k1, 1);
                                    v1 = vfmaq_laneq_f32(v1, vld1q_f32(s1 + t + 2), k1, 2);
                                    v1 = vfmaq_laneq_f32(v1, vld1q_f32(s1 + t + 3), k1, 3);
                                    float32x4_t v2 = vmulq_laneq_f32(vld1q_f32(s2 + t), k2, 0);
                                    v2 = vfmaq_laneq_f32(v2, vld1q_f32(s2 + t + 1), k2, 1);
                                    v2 = vfmaq_laneq_f32(v2, vld1q_f32(s2 + t + 2), k2, 2);
                                    v2 = vfmaq_laneq_f32(v2, vld1q_f32(s2 + t + 3), k2, 3);
                                    float32x4_t v3 = vmulq_laneq_f32(vld1q_f32(s3 + t), k3, 0);
                                    v3 = vfmaq_laneq_f32(v3, vld1q_f32(s3 + t + 1), k3, 1);
                                    v3 = vfmaq_laneq_f32(v3, vld1q_f32(s3 + t + 2), k3, 2);
                                    v3 = vfmaq_laneq_f32(v3, vld1q_f32(s3 + t + 3), k3, 3);
                                    if (apply_silu) {
                                        v0 = silu_f32x4(v0);
                                        v1 = silu_f32x4(v1);
                                        v2 = silu_f32x4(v2);
                                        v3 = silu_f32x4(v3);
                                    }
                                    float32x4_t tr0 = vtrn1q_f32(v0, v1);
                                    float32x4_t tr1 = vtrn2q_f32(v0, v1);
                                    float32x4_t tr2 = vtrn1q_f32(v2, v3);
                                    float32x4_t tr3 = vtrn2q_f32(v2, v3);
                                    vst1q_f32(out_tile[dt + 0] + ci,
                                              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(tr0), vreinterpretq_f64_f32(tr2))));
                                    vst1q_f32(out_tile[dt + 1] + ci,
                                              vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(tr1), vreinterpretq_f64_f32(tr3))));
                                    vst1q_f32(out_tile[dt + 2] + ci,
                                              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(tr0), vreinterpretq_f64_f32(tr2))));
                                    vst1q_f32(out_tile[dt + 3] + ci,
                                              vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(tr1), vreinterpretq_f64_f32(tr3))));
                                }
                                for (; dt < tb_len; ++dt) {
                                    const int64_t t = tb + dt;
                                    const float32x4_t p0 = vmulq_f32(vld1q_f32(s0 + t), k0);
                                    const float32x4_t p1 = vmulq_f32(vld1q_f32(s1 + t), k1);
                                    const float32x4_t p2 = vmulq_f32(vld1q_f32(s2 + t), k2);
                                    const float32x4_t p3 = vmulq_f32(vld1q_f32(s3 + t), k3);
                                    float32x4_t vt = vpaddq_f32(vpaddq_f32(p0, p1), vpaddq_f32(p2, p3));
                                    if (apply_silu) {
                                        vt = silu_f32x4(vt);
                                    }
                                    vst1q_f32(out_tile[dt] + ci, vt);
                                }
                            }
                            for (int64_t dt = 0; dt < tb_len; ++dt) {
                                std::memcpy(reinterpret_cast<float *>(d_seq + (tb + dt) * d_nb1) + cb,
                                            out_tile[dt], static_cast<size_t>(cb_len) * sizeof(float));
                            }
                        }
                    }
                }
                for (int64_t i1 = r1_4; i1 < r1; ++i1) {
                    const float * s_row = reinterpret_cast<const float *>(s_seq + i1 * s_nb1);
                    const float * c_row = reinterpret_cast<const float *>(c_base + i1 * c_nb1);
                    for (int64_t t = 0; t < n_t; ++t) {
                        float val = s_row[t] * c_row[0] + s_row[t + 1] * c_row[1] +
                                    s_row[t + 2] * c_row[2] + s_row[t + 3] * c_row[3];
                        if (apply_silu) {
                            val = val / (1.0f + std::exp(-val));
                        }
                        reinterpret_cast<float *>(d_seq + t * d_nb1)[i1] = val;
                    }
                }
            } else {
                for (int64_t i1 = r0; i1 < r1; ++i1) {
                    const float * s_row = reinterpret_cast<const float *>(s_seq + i1 * s_nb1);
                    const float * c_row = reinterpret_cast<const float *>(c_base + i1 * c_nb1);
                    for (int64_t t = 0; t < n_t; ++t) {
                        float sum = 0.0f;
                        for (int64_t k = 0; k < nc; ++k) {
                            sum += s_row[t + k] * c_row[k];
                        }
                        if (apply_silu) {
                            sum = sum / (1.0f + std::exp(-sum));
                        }
                        reinterpret_cast<float *>(d_seq + t * d_nb1)[i1] = sum;
                    }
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

// Single-pass token-major CONCAT(state[3,C,n_s], x_T[n_t,C,n_s]) + state CPY + 4-tap SSM_CONV + optional SILU.
static ggml_status ggml_backend_freerknpu_compute_fused_concat_ssm_conv(
        freerknpu_ctx * ctx, const ggml_tensor * st_in_t, const ggml_tensor * x_tr_t, ggml_tensor * st_out_t,
        const ggml_tensor * conv_w, ggml_tensor * dst, bool apply_silu) {
    const int64_t C = x_tr_t->ne[1], n_t = x_tr_t->ne[0], n_s = x_tr_t->ne[2];
    const size_t x_tok_stride = x_tr_t->nb[0];
    const size_t d_tok_stride = dst->nb[1];
    const float * w_base = static_cast<const float *>(conv_w->data);

    std::vector<float> st_copy;
    const char * st_in_base = static_cast<const char *>(st_in_t->data);
    size_t st_in_nb2 = st_in_t->nb[2];
    if (ranges_overlap(dst->data, ggml_nbytes(dst), st_in_t->data, ggml_nbytes(st_in_t))) {
        st_copy.resize(size_t(3) * C * n_s);
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            std::memcpy(st_copy.data() + size_t(i3) * 3 * C,
                        static_cast<const char *>(st_in_t->data) + i3 * st_in_t->nb[2],
                        size_t(3) * C * sizeof(float));
        }
        st_in_base = reinterpret_cast<const char *>(st_copy.data());
        st_in_nb2 = size_t(3) * C * sizeof(float);
    }

    const char * x_base = static_cast<const char *>(x_tr_t->data);
    size_t x_nb0 = x_tok_stride;
    size_t x_nb2 = x_tr_t->nb[2];
    const bool x_exact_inplace =
        dst->data == x_tr_t->data &&
        (n_t == 1 || d_tok_stride == x_tok_stride) &&
        (n_s == 1 || dst->nb[2] == x_tr_t->nb[2]);
    if (!x_exact_inplace && ranges_overlap(dst->data, ggml_nbytes(dst), x_tr_t->data, ggml_nbytes(x_tr_t))) {
        ctx->ffn_in_buf.resize(size_t(n_s) * n_t * C);
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            const char * xs = static_cast<const char *>(x_tr_t->data) + i3 * x_tr_t->nb[2];
            float * xd = ctx->ffn_in_buf.data() + size_t(i3) * n_t * C;
            if (x_tok_stride == size_t(C) * sizeof(float)) {
                std::memcpy(xd, xs, size_t(n_t) * C * sizeof(float));
            } else {
                for (int64_t t = 0; t < n_t; ++t) {
                    std::memcpy(xd + size_t(t) * C, xs + t * x_tok_stride, size_t(C) * sizeof(float));
                }
            }
        }
        x_base = reinterpret_cast<const char *>(ctx->ffn_in_buf.data());
        x_nb0 = size_t(C) * sizeof(float);
        x_nb2 = size_t(n_t) * C * sizeof(float);
    }

    if (n_t == 1) {
        const int nw = (n_s * C >= 4096) ? std::min<int>(4, static_cast<int>(C / 4)) : 1;
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            const float * st_in = reinterpret_cast<const float *>(st_in_base + i3 * st_in_nb2);
            const float * x_in = reinterpret_cast<const float *>(x_base + i3 * x_nb2);
            float * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + i3 * dst->nb[2]);
            float * st_out = st_out_t ? reinterpret_cast<float *>(static_cast<char *>(st_out_t->data) + i3 * st_out_t->nb[1]) : nullptr;
#ifdef GGML_USE_OPENMP
            #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
            for (int64_t cb = 0; cb < C; cb += 256) {
                const int64_t ce = std::min<int64_t>(cb + 256, C);
                int64_t c = cb;
                for (; c + 4 <= ce; c += 4) {
                    const float32x4x3_t h = vld3q_f32(st_in + 3 * c);
                    const float32x4_t x = vld1q_f32(x_in + c);
                    const float32x4x4_t k = vld4q_f32(w_base + 4 * c);
                    float32x4_t y = vmulq_f32(h.val[0], k.val[0]);
                    y = vfmaq_f32(y, h.val[1], k.val[1]);
                    y = vfmaq_f32(y, h.val[2], k.val[2]);
                    y = vfmaq_f32(y, x,        k.val[3]);
                    if (apply_silu) {
                        y = silu_f32x4(y);
                    }
                    vst1q_f32(out + c, y);
                    if (st_out) {
                        const float32x4x3_t nh = {{ h.val[1], h.val[2], x }};
                        vst3q_f32(st_out + 3 * c, nh);
                    }
                }
                for (; c < ce; ++c) {
                    const float h0 = st_in[3 * c + 0], h1 = st_in[3 * c + 1], h2 = st_in[3 * c + 2], xv = x_in[c];
                    const float * kw = w_base + 4 * c;
                    float y = h0 * kw[0] + h1 * kw[1] + h2 * kw[2] + xv * kw[3];
                    if (apply_silu) {
                        y = y / (1.0f + std::exp(-y));
                    }
                    out[c] = y;
                    if (st_out) {
                        st_out[3 * c + 0] = h1;
                        st_out[3 * c + 1] = h2;
                        st_out[3 * c + 2] = xv;
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    constexpr int64_t CB = 256;
    const int64_t n_cb = (C + CB - 1) / CB;
    const int nw = (n_s * n_t * C >= 32768) ? std::min<int>(4, static_cast<int>(n_cb)) : 1;
    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        const float * st_in = reinterpret_cast<const float *>(st_in_base + i3 * st_in_nb2);
        const char * x_seq = x_base + i3 * x_nb2;
        char * d_seq = static_cast<char *>(dst->data) + i3 * dst->nb[2];
        float * st_out = st_out_t ? reinterpret_cast<float *>(static_cast<char *>(st_out_t->data) + i3 * st_out_t->nb[1]) : nullptr;
#ifdef GGML_USE_OPENMP
        #pragma omp parallel num_threads(nw) if (nw > 1)
#endif
        {
            alignas(64) float k0[CB], k1[CB], k2[CB], k3[CB];
            alignas(64) float ring[4][CB];
#ifdef GGML_USE_OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t bi = 0; bi < n_cb; ++bi) {
                const int64_t cb = bi * CB;
                const int64_t clen = std::min<int64_t>(CB, C - cb);
                const int64_t clen4 = clen & ~int64_t(3);
                for (int64_t c = 0; c < clen4; c += 4) {
                    const float32x4x4_t kv = vld4q_f32(w_base + 4 * (cb + c));
                    vst1q_f32(k0 + c, kv.val[0]);
                    vst1q_f32(k1 + c, kv.val[1]);
                    vst1q_f32(k2 + c, kv.val[2]);
                    vst1q_f32(k3 + c, kv.val[3]);
                    const float32x4x3_t hv = vld3q_f32(st_in + 3 * (cb + c));
                    vst1q_f32(ring[0] + c, hv.val[0]);
                    vst1q_f32(ring[1] + c, hv.val[1]);
                    vst1q_f32(ring[2] + c, hv.val[2]);
                }
                for (int64_t c = clen4; c < clen; ++c) {
                    const float * kw = w_base + 4 * (cb + c);
                    k0[c] = kw[0]; k1[c] = kw[1]; k2[c] = kw[2]; k3[c] = kw[3];
                    ring[0][c] = st_in[3 * (cb + c) + 0];
                    ring[1][c] = st_in[3 * (cb + c) + 1];
                    ring[2][c] = st_in[3 * (cb + c) + 2];
                }
                // Ring buffer keeps the last 3 inputs in L1 and makes exact in-place dst==src safe.
                for (int64_t t = 0; t < n_t; ++t) {
                    const float * p0 = ring[(t + 0) & 3];
                    const float * p1 = ring[(t + 1) & 3];
                    const float * p2 = ring[(t + 2) & 3];
                    float * p3 = ring[(t + 3) & 3];
                    const float * xin = reinterpret_cast<const float *>(x_seq + t * x_nb0) + cb;
                    float * od = reinterpret_cast<float *>(d_seq + t * d_tok_stride) + cb;
                    int64_t c = 0;
                    for (; c + 8 <= clen; c += 8) {
                        const float32x4_t x0 = vld1q_f32(xin + c);
                        const float32x4_t x1 = vld1q_f32(xin + c + 4);
                        vst1q_f32(p3 + c,     x0);
                        vst1q_f32(p3 + c + 4, x1);
                        float32x4_t y0 = vmulq_f32(vld1q_f32(p0 + c),     vld1q_f32(k0 + c));
                        float32x4_t y1 = vmulq_f32(vld1q_f32(p0 + c + 4), vld1q_f32(k0 + c + 4));
                        y0 = vfmaq_f32(y0, vld1q_f32(p1 + c),     vld1q_f32(k1 + c));
                        y1 = vfmaq_f32(y1, vld1q_f32(p1 + c + 4), vld1q_f32(k1 + c + 4));
                        y0 = vfmaq_f32(y0, vld1q_f32(p2 + c),     vld1q_f32(k2 + c));
                        y1 = vfmaq_f32(y1, vld1q_f32(p2 + c + 4), vld1q_f32(k2 + c + 4));
                        y0 = vfmaq_f32(y0, x0, vld1q_f32(k3 + c));
                        y1 = vfmaq_f32(y1, x1, vld1q_f32(k3 + c + 4));
                        if (apply_silu) {
                            y0 = silu_f32x4(y0);
                            y1 = silu_f32x4(y1);
                        }
                        vst1q_f32(od + c,     y0);
                        vst1q_f32(od + c + 4, y1);
                    }
                    for (; c < clen; ++c) {
                        const float xv = xin[c];
                        p3[c] = xv;
                        float y = p0[c] * k0[c] + p1[c] * k1[c] + p2[c] * k2[c] + xv * k3[c];
                        if (apply_silu) {
                            y = y / (1.0f + std::exp(-y));
                        }
                        od[c] = y;
                    }
                }
                if (st_out) {
                    const float * t0p = ring[(n_t + 0) & 3];
                    const float * t1p = ring[(n_t + 1) & 3];
                    const float * t2p = ring[(n_t + 2) & 3];
                    for (int64_t c = 0; c < clen4; c += 4) {
                        const float32x4x3_t nh = {{ vld1q_f32(t0p + c), vld1q_f32(t1p + c), vld1q_f32(t2p + c) }};
                        vst3q_f32(st_out + 3 * (cb + c), nh);
                    }
                    for (int64_t c = clen4; c < clen; ++c) {
                        st_out[3 * (cb + c) + 0] = t0p[c];
                        st_out[3 * (cb + c) + 1] = t1p[c];
                        st_out[3 * (cb + c) + 2] = t2p[c];
                    }
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static bool freerknpu_supports_fill(const ggml_tensor * op) {
    return op->op == GGML_OP_FILL &&
           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
           op->nb[0] == ggml_type_size(op->type);
}

static ggml_status ggml_backend_freerknpu_compute_fill(ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    if (c == 0.0f && ggml_is_contiguous(dst)) {
        std::memset(dst->data, 0, ggml_nbytes(dst));
        return GGML_STATUS_SUCCESS;
    }
    const bool is_f16 = dst->type == GGML_TYPE_F16;
    const ggml_fp16_t ch = is_f16 ? ggml_compute_fp32_to_fp16(c) : 0;
    const int nw = (n_rows * ne0 >= 65536) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;
    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        const float32x4_t vc = vdupq_n_f32(c);
        const uint16x8_t vch = vdupq_n_u16(ch);
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1, i2 = (r / ne1) % ne2, i3 = r / (ne1 * ne2);
            char * p = static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
            int64_t i = 0;
            if (is_f16) {
                auto * ph = reinterpret_cast<uint16_t *>(p);
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_u16(ph + i, vch);
                }
                for (; i < ne0; ++i) {
                    ph[i] = ch;
                }
            } else {
                auto * pf = reinterpret_cast<float *>(p);
                for (; i + 8 <= ne0; i += 8) {
                    vst1q_f32(pf + i,     vc);
                    vst1q_f32(pf + i + 4, vc);
                }
                for (; i < ne0; ++i) {
                    pf[i] = c;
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

static bool freerknpu_supports_get_rows(const ggml_tensor * op) {
    if (op->op != GGML_OP_GET_ROWS || !op->src[0] || !op->src[1]) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0], * s1 = op->src[1];
    if (s1->type != GGML_TYPE_I32 || s1->ne[3] != 1) {
        return false;
    }
    if (s0->ne[2] != s1->ne[1] || s0->ne[3] != s1->ne[2]) {
        return false;
    }
    const bool ok_type = (s0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32) ||
                         (op->type == GGML_TYPE_F32 &&
                          (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16 ||
                           s0->type == GGML_TYPE_BF16 || s0->type == GGML_TYPE_Q8_0));
    return ok_type && s0->nb[0] == ggml_type_size(s0->type) && op->nb[0] == ggml_type_size(op->type);
}

static ggml_status ggml_backend_freerknpu_compute_get_rows(ggml_tensor * dst) {
    const ggml_tensor * s0 = dst->src[0], * s1 = dst->src[1];
#if defined(__linux__)
    // Prefault mmap'd embedding tables (<= 384 MB) once during warmup to avoid cold random page faults.
    if (ggml_nbytes(s0) <= size_t(384) * 1024 * 1024) {
        if (ggml_backend_buffer_t buf = s0->view_src ? s0->view_src->buffer : s0->buffer;
            buf && buf->buft == ggml_backend_freerknpu_buffer_type() &&
            ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            auto * cache = static_cast<freerknpu_buf_ctx *>(buf->context);
            if (cache->read_only) {
                bool do_advise = false;
                {
                    std::lock_guard<std::mutex> lock(cache->mu);
                    do_advise = cache->prefaulted.insert(s0->data).second;
                }
                if (do_advise) {
                    const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
                    const uintptr_t addr = reinterpret_cast<uintptr_t>(s0->data);
                    const uintptr_t lo = addr & ~(ps - 1);
                    const size_t len = (addr - lo) + ggml_nbytes(s0);
                    madvise(reinterpret_cast<void *>(lo), len, MADV_WILLNEED);
                }
            }
        }
    }
#endif
    const int64_t nc = s0->ne[0];
    const int64_t ne10 = s1->ne[0], ne11 = s1->ne[1], nr = ggml_nelements(s1);
    const ggml_to_float_t to_f32 = ggml_get_type_traits(s0->type)->to_float;
    const int nw = (nr * nc >= 32768) ? std::min<int>(4, static_cast<int>(nr)) : 1;
    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = nr * tid / n_w;
        const int64_t r1 = nr * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i12 = r / (ne11 * ne10);
            const int64_t i11 = (r - i12 * ne11 * ne10) / ne10;
            const int64_t i10 = r - i12 * ne11 * ne10 - i11 * ne10;
            const int64_t row = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(s1->data) + i10 * s1->nb[0] + i11 * s1->nb[1] + i12 * s1->nb[2]);
            const char * src_r = static_cast<const char *>(s0->data) + row * s0->nb[1] + i11 * s0->nb[2] + i12 * s0->nb[3];
            char * dst_r = static_cast<char *>(dst->data) + i10 * dst->nb[1] + i11 * dst->nb[2] + i12 * dst->nb[3];
            if (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_I32) {
                std::memcpy(dst_r, src_r, size_t(nc) * 4);
            } else if (s0->type == GGML_TYPE_F16) {
                const auto * sh = reinterpret_cast<const uint16_t *>(src_r);
                auto * df = reinterpret_cast<float *>(dst_r);
                int64_t j = 0;
                for (; j + 8 <= nc; j += 8) {
                    float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(sh + j));
                    vst1q_f32(df + j,     vcvt_f32_f16(vget_low_f16(h)));
                    vst1q_f32(df + j + 4, vcvt_f32_f16(vget_high_f16(h)));
                }
                for (; j < nc; ++j) {
                    df[j] = ggml_compute_fp16_to_fp32(sh[j]);
                }
            } else if (s0->type == GGML_TYPE_BF16) {
                const auto * sb = reinterpret_cast<const uint16_t *>(src_r);
                auto * df = reinterpret_cast<float *>(dst_r);
                int64_t j = 0;
                for (; j + 8 <= nc; j += 8) {
                    uint16x8_t b = vld1q_u16(sb + j);
                    vst1q_f32(df + j,     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
                    vst1q_f32(df + j + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
                }
                for (; j < nc; ++j) {
                    uint32_t bits = static_cast<uint32_t>(sb[j]) << 16;
                    std::memcpy(df + j, &bits, sizeof(float));
                }
            } else {
                to_f32(src_r, reinterpret_cast<float *>(dst_r), nc);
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

static bool freerknpu_supports_repeat(const ggml_tensor * op) {
    return op->op == GGML_OP_REPEAT && op->src[0] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->nb[0] == sizeof(float) && op->src[0]->nb[0] == sizeof(float) &&
           ggml_can_repeat(op->src[0], op);
}

static ggml_status ggml_backend_freerknpu_compute_repeat(ggml_tensor * dst) {
    const ggml_tensor * s0 = dst->src[0];
    const int64_t ne00 = s0->ne[0], ne01 = s0->ne[1], ne02 = s0->ne[2], ne03 = s0->ne[3];
    const int64_t nr0 = dst->ne[0] / ne00;
    const int64_t ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * dst->ne[0] >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;
    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = n_rows * tid / n_w;
        const int64_t r1 = n_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i1 = r % ne1, i2 = (r / ne1) % ne2, i3 = r / (ne1 * ne2);
            const char * src_r = static_cast<const char *>(s0->data) +
                (i1 % ne01) * s0->nb[1] + (i2 % ne02) * s0->nb[2] + (i3 % ne03) * s0->nb[3];
            char * dst_r = static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
            for (int64_t rep = 0; rep < nr0; ++rep) {
                std::memcpy(dst_r + rep * size_t(ne00) * sizeof(float), src_r, size_t(ne00) * sizeof(float));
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

// 4x4 NEON L1-staged 2D transpose: dst[r * dst_ld + c] = src[c * src_ld + r].
static void transpose_2d_f32_neon(
        const float * src, size_t src_ld, float * dst, size_t dst_ld, int64_t dst_rows, int64_t dst_cols) {
    const int64_t r_tiles = (dst_rows + 15) / 16;
    const int nw = (dst_rows * dst_cols >= 32768) ? std::min<int>(4, static_cast<int>(r_tiles)) : 1;
#ifdef GGML_USE_OPENMP
    #pragma omp parallel num_threads(nw) if (nw > 1)
#endif
    {
        alignas(64) float tile[16][20];
#ifdef GGML_USE_OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t rt = 0; rt < r_tiles; ++rt) {
            const int64_t rb = rt * 16;
            const int64_t rlen = std::min<int64_t>(16, dst_rows - rb);
            const int64_t rlen4 = rlen & ~int64_t(3);
            for (int64_t cb = 0; cb < dst_cols; cb += 16) {
                const int64_t clen = std::min<int64_t>(16, dst_cols - cb);
                const int64_t clen4 = clen & ~int64_t(3);
                // Stream 4 source rows at a time across rlen so 4-way L1D never conflicts on large src_ld.
                for (int64_t cc = 0; cc < clen4; cc += 4) {
                    const float * s0 = src + (cb + cc + 0) * src_ld + rb;
                    const float * s1 = src + (cb + cc + 1) * src_ld + rb;
                    const float * s2 = src + (cb + cc + 2) * src_ld + rb;
                    const float * s3 = src + (cb + cc + 3) * src_ld + rb;
                    for (int64_t rr = 0; rr < rlen4; rr += 4) {
                        float32x4_t v0 = vld1q_f32(s0 + rr);
                        float32x4_t v1 = vld1q_f32(s1 + rr);
                        float32x4_t v2 = vld1q_f32(s2 + rr);
                        float32x4_t v3 = vld1q_f32(s3 + rr);
                        float32x4_t t0 = vtrn1q_f32(v0, v1), t1 = vtrn2q_f32(v0, v1);
                        float32x4_t t2 = vtrn1q_f32(v2, v3), t3 = vtrn2q_f32(v2, v3);
                        vst1q_f32(tile[rr + 0] + cc,
                                  vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                        vst1q_f32(tile[rr + 1] + cc,
                                  vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                        vst1q_f32(tile[rr + 2] + cc,
                                  vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
                        vst1q_f32(tile[rr + 3] + cc,
                                  vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
                    }
                    for (int64_t rr = rlen4; rr < rlen; ++rr) {
                        tile[rr][cc + 0] = s0[rr];
                        tile[rr][cc + 1] = s1[rr];
                        tile[rr][cc + 2] = s2[rr];
                        tile[rr][cc + 3] = s3[rr];
                    }
                }
                for (int64_t cc = clen4; cc < clen; ++cc) {
                    const float * sc = src + (cb + cc) * src_ld + rb;
                    for (int64_t rr = 0; rr < rlen; ++rr) {
                        tile[rr][cc] = sc[rr];
                    }
                }
                for (int64_t rr = 0; rr < rlen; ++rr) {
                    std::memcpy(dst + (rb + rr) * dst_ld + cb, tile[rr], static_cast<size_t>(clen) * sizeof(float));
                }
            }
        }
    }
}

static bool freerknpu_supports_cpy(const ggml_tensor * op) {
    if ((op->op != GGML_OP_CPY && op->op != GGML_OP_CONT && op->op != GGML_OP_DUP) || !op->src[0]) {
        return false;
    }
    const ggml_tensor * s0 = op->src[0];
    const bool ok_s = s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16;
    const bool ok_d = op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;
    return ok_s && ok_d && ggml_nelements(s0) == ggml_nelements(op);
}

static ggml_status ggml_backend_freerknpu_compute_cpy(ggml_tensor * dst) {
    const ggml_tensor * s0 = dst->src[0];
    const int64_t n = ggml_nelements(s0);
    if (n == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const bool s_f32 = s0->type == GGML_TYPE_F32, d_f32 = dst->type == GGML_TYPE_F32;
    if (ggml_is_contiguous(s0) && ggml_is_contiguous(dst)) {
        if (s_f32 == d_f32) {
            std::memcpy(dst->data, s0->data, ggml_nbytes(s0));
            return GGML_STATUS_SUCCESS;
        }
        const int nw = (n >= 32768) ? 4 : 1;
        auto conv_worker = [&](int tid, int n_w) {
            const int64_t i0 = (n * tid / n_w) & ~int64_t(7);
            const int64_t i1 = (tid + 1 == n_w) ? n : ((n * (tid + 1) / n_w) & ~int64_t(7));
            int64_t i = i0;
            if (s_f32) {
                const auto * sf = static_cast<const float *>(s0->data);
                auto * dh = static_cast<uint16_t *>(dst->data);
                for (; i + 8 <= i1; i += 8) {
                    vst1q_u16(dh + i, vreinterpretq_u16_f16(
                        vcombine_f16(vcvt_f16_f32(vld1q_f32(sf + i)), vcvt_f16_f32(vld1q_f32(sf + i + 4)))));
                }
                for (; i < i1; ++i) {
                    dh[i] = ggml_compute_fp32_to_fp16(sf[i]);
                }
            } else {
                const auto * sh = static_cast<const uint16_t *>(s0->data);
                auto * df = static_cast<float *>(dst->data);
                for (; i + 8 <= i1; i += 8) {
                    float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(sh + i));
                    vst1q_f32(df + i,     vcvt_f32_f16(vget_low_f16(h)));
                    vst1q_f32(df + i + 4, vcvt_f32_f16(vget_high_f16(h)));
                }
                for (; i < i1; ++i) {
                    df[i] = ggml_compute_fp16_to_fp32(sh[i]);
                }
            }
        };
#ifdef GGML_USE_OPENMP
        if (nw > 1) {
            #pragma omp parallel num_threads(nw)
            {
                conv_worker(omp_get_thread_num(), omp_get_num_threads());
            }
        } else
#endif
        {
            conv_worker(0, 1);
        }
        return GGML_STATUS_SUCCESS;
    }
    // Pack the last three convolution samples per channel into flat state.
    if (s_f32 && d_f32 && s0->ne[0] == 3 && s0->nb[0] == sizeof(float) &&
        ggml_is_matrix(s0) && ggml_is_contiguous(dst)) {
        const char * src = static_cast<const char *>(s0->data);
        float * out = static_cast<float *>(dst->data);
        for (int64_t r = 0; r < s0->ne[1]; ++r) {
            std::memcpy(out + 3*r, src + r*s0->nb[1], 3*sizeof(float));
        }
        return GGML_STATUS_SUCCESS;
    }
    if (s_f32 && d_f32 && ggml_are_same_shape(s0, dst)) {
        const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
        if (s0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float)) {
            const int64_t n_rows = ne1 * ne2 * ne3;
            const int nw = (n >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;
#ifdef GGML_USE_OPENMP
            #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
            for (int64_t r = 0; r < n_rows; ++r) {
                const int64_t i1 = r % ne1, i2 = (r / ne1) % ne2, i3 = r / (ne1 * ne2);
                std::memcpy(static_cast<char *>(dst->data) + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3],
                            static_cast<const char *>(s0->data) + i1 * s0->nb[1] + i2 * s0->nb[2] + i3 * s0->nb[3],
                            size_t(ne0) * sizeof(float));
            }
            return GGML_STATUS_SUCCESS;
        }
        if (s0->nb[1] == sizeof(float) && dst->nb[0] == sizeof(float) &&
            (s0->nb[0] % sizeof(float)) == 0 && (dst->nb[1] % sizeof(float)) == 0) {
            const size_t src_ld = s0->nb[0] / sizeof(float);
            const size_t dst_ld = dst->nb[1] / sizeof(float);
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    const auto * sp = reinterpret_cast<const float *>(
                        static_cast<const char *>(s0->data) + i2 * s0->nb[2] + i3 * s0->nb[3]);
                    auto * dp = reinterpret_cast<float *>(
                        static_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3]);
                    transpose_2d_f32_neon(sp, src_ld, dp, dst_ld, ne1, ne0);
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }
    int64_t i10 = 0, i11 = 0, i12 = 0, i13 = 0;
    for (int64_t i03 = 0; i03 < s0->ne[3]; ++i03) {
        for (int64_t i02 = 0; i02 < s0->ne[2]; ++i02) {
            for (int64_t i01 = 0; i01 < s0->ne[1]; ++i01) {
                for (int64_t i00 = 0; i00 < s0->ne[0]; ++i00) {
                    const char * sp = static_cast<const char *>(s0->data) +
                        i00 * s0->nb[0] + i01 * s0->nb[1] + i02 * s0->nb[2] + i03 * s0->nb[3];
                    char * dp = static_cast<char *>(dst->data) +
                        i10 * dst->nb[0] + i11 * dst->nb[1] + i12 * dst->nb[2] + i13 * dst->nb[3];
                    if (s_f32 && d_f32) {
                        *reinterpret_cast<float *>(dp) = *reinterpret_cast<const float *>(sp);
                    } else if (!s_f32 && !d_f32) {
                        *reinterpret_cast<uint16_t *>(dp) = *reinterpret_cast<const uint16_t *>(sp);
                    } else if (s_f32) {
                        *reinterpret_cast<uint16_t *>(dp) = ggml_compute_fp32_to_fp16(*reinterpret_cast<const float *>(sp));
                    } else {
                        *reinterpret_cast<float *>(dp) = ggml_compute_fp16_to_fp32(*reinterpret_cast<const uint16_t *>(sp));
                    }
                    if (++i10 == dst->ne[0]) {
                        i10 = 0;
                        if (++i11 == dst->ne[1]) {
                            i11 = 0;
                            if (++i12 == dst->ne[2]) {
                                i12 = 0;
                                ++i13;
                            }
                        }
                    }
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static bool freerknpu_supports_concat(const ggml_tensor * op) {
    if (op->op != GGML_OP_CONCAT || !op->src[0] || !op->src[1]) {
        return false;
    }
    const int32_t dim = ggml_get_op_params_i32(op, 0);
    return dim >= 0 && dim < 4 &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           op->nb[0] == sizeof(float);
}

static void concat_copy_plane_f32(
        const ggml_tensor * src, const char * sp, char * dp, size_t d_nb1, int64_t rows, int64_t cols) {
    if (src->nb[0] == sizeof(float)) {
        const int nw = (rows * cols >= 32768) ? std::min<int>(4, static_cast<int>(rows)) : 1;
#ifdef GGML_USE_OPENMP
        #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
        for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(dp + r * d_nb1, sp + r * src->nb[1], size_t(cols) * sizeof(float));
        }
        return;
    }
    if (src->nb[1] == sizeof(float) && (src->nb[0] % sizeof(float)) == 0 && (d_nb1 % sizeof(float)) == 0) {
        transpose_2d_f32_neon(reinterpret_cast<const float *>(sp), src->nb[0] / sizeof(float),
                              reinterpret_cast<float *>(dp), d_nb1 / sizeof(float), rows, cols);
        return;
    }
    const int nw = (rows * cols >= 32768) ? std::min<int>(4, static_cast<int>(rows)) : 1;
#ifdef GGML_USE_OPENMP
    #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        auto * y = reinterpret_cast<float *>(dp + r * d_nb1);
        const char * xr = sp + r * src->nb[1];
        for (int64_t c = 0; c < cols; ++c) {
            y[c] = *reinterpret_cast<const float *>(xr + c * src->nb[0]);
        }
    }
}

static ggml_status ggml_backend_freerknpu_compute_concat(ggml_tensor * dst) {
    const ggml_tensor * s0 = dst->src[0], * s1 = dst->src[1];
    const int32_t dim = ggml_get_op_params_i32(dst, 0);
    const int64_t ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    if (dim == 0 && s0->ne[0] == 3 && s1->ne[0] == 1 && ggml_is_contiguous(s0) &&
        ggml_is_contiguous(s1) && ggml_is_contiguous(dst)) {
        const float * history = static_cast<const float *>(s0->data);
        const float * input = static_cast<const float *>(s1->data);
        float * out = static_cast<float *>(dst->data);
        const int64_t rows = ne1 * ne2 * ne3;
        int64_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            const float32x4x3_t h = vld3q_f32(history + 3*r);
            const float32x4x4_t window = {{h.val[0], h.val[1], h.val[2], vld1q_f32(input + r)}};
            vst4q_f32(out + 4*r, window);
        }
        for (; r < rows; ++r) {
            std::memcpy(out + 4*r, history + 3*r, 3*sizeof(float));
            out[4*r + 3] = input[r];
        }
        return GGML_STATUS_SUCCESS;
    }
    if (dim == 0) {
        const size_t x1_off = size_t(s0->ne[0]) * sizeof(float);
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                char * dp = static_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3];
                concat_copy_plane_f32(s0, static_cast<const char *>(s0->data) + i2 * s0->nb[2] + i3 * s0->nb[3],
                                      dp, dst->nb[1], ne1, s0->ne[0]);
                concat_copy_plane_f32(s1, static_cast<const char *>(s1->data) + i2 * s1->nb[2] + i3 * s1->nb[3],
                                      dp + x1_off, dst->nb[1], ne1, s1->ne[0]);
            }
        }
        return GGML_STATUS_SUCCESS;
    }
    const int64_t n_rows = ne1 * ne2 * ne3;
    const int nw = (n_rows * dst->ne[0] >= 32768) ? std::min<int>(4, static_cast<int>(n_rows)) : 1;
#ifdef GGML_USE_OPENMP
    #pragma omp parallel for num_threads(nw) if (nw > 1)
#endif
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t idx[4] = { 0, r % ne1, (r / ne1) % ne2, r / (ne1 * ne2) };
        char * dp = static_cast<char *>(dst->data) + idx[1] * dst->nb[1] + idx[2] * dst->nb[2] + idx[3] * dst->nb[3];
        const ggml_tensor * src = (idx[dim] < s0->ne[dim]) ? s0 : s1;
        if (src == s1) {
            idx[dim] -= s0->ne[dim];
        }
        const char * sp = static_cast<const char *>(src->data) +
            idx[1] * src->nb[1] + idx[2] * src->nb[2] + idx[3] * src->nb[3];
        if (src->nb[0] == sizeof(float)) {
            std::memcpy(dp, sp, size_t(dst->ne[0]) * sizeof(float));
        } else {
            auto * y = reinterpret_cast<float *>(dp);
            for (int64_t c = 0; c < dst->ne[0]; ++c) {
                y[c] = *reinterpret_cast<const float *>(sp + c * src->nb[0]);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static bool freerknpu_supports_set_rows(const ggml_tensor * op) {
    if (op->op != GGML_OP_SET_ROWS || !op->src[0] || !op->src[1]) {
        return false;
    }
    if (op->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[1]->type != GGML_TYPE_I64 && op->src[1]->type != GGML_TYPE_I32) {
        return false;
    }
    return op->src[0]->nb[0] == sizeof(float) && op->nb[0] == ggml_type_size(op->type);
}

static ggml_status ggml_backend_freerknpu_compute_set_rows(ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const int64_t nc = src0->ne[0], nr = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2];
    const bool idx_i64 = src1->type == GGML_TYPE_I64;
    const bool dst_f16 = dst->type == GGML_TYPE_F16;
    const int64_t total_rows = nr * ne02 * ne03;
    const int nw = (total_rows * nc >= 32768) ? std::min<int>(4, static_cast<int>(total_rows)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t r0 = total_rows * tid / n_w;
        const int64_t r1 = total_rows * (tid + 1) / n_w;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i0 = r % nr;
            const int64_t i02 = (r / nr) % ne02;
            const int64_t i03 = r / (nr * ne02);
            const char * ip = static_cast<const char *>(src1->data) +
                i0 * src1->nb[0] + (i02 % ne11) * src1->nb[1] + (i03 % ne12) * src1->nb[2];
            const int64_t row_dst = idx_i64 ? *reinterpret_cast<const int64_t *>(ip)
                                            : static_cast<int64_t>(*reinterpret_cast<const int32_t *>(ip));
            const float * s = reinterpret_cast<const float *>(
                static_cast<const char *>(src0->data) + i0 * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
            char * d = static_cast<char *>(dst->data) + row_dst * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3];
            if (dst_f16) {
                uint16_t * dh = reinterpret_cast<uint16_t *>(d);
                int64_t j = 0;
                for (; j + 8 <= nc; j += 8) {
                    vst1q_u16(dh + j, vreinterpretq_u16_f16(
                        vcombine_f16(vcvt_f16_f32(vld1q_f32(s + j)), vcvt_f16_f32(vld1q_f32(s + j + 4)))));
                }
                for (; j < nc; ++j) {
                    dh[j] = ggml_compute_fp32_to_fp16(s[j]);
                }
            } else {
                std::memcpy(d, s, static_cast<size_t>(nc) * sizeof(float));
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

static bool freerknpu_supports_rope(const ggml_tensor * op) {
    if (op->op != GGML_OP_ROPE || !op->src[0] || !op->src[1]) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_are_same_shape(op->src[0], op) || op->src[0]->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    const int n_dims = ggml_get_op_params_i32(op, 1);
    const int mode = ggml_get_op_params_i32(op, 2);
    const int n_offs = ggml_get_op_params_i32(op, 15);
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (n_offs < 0 || (n_offs & 1) != 0 || n_dims <= 0 || (n_dims & 1) != 0 || n_offs + n_dims > op->ne[0]) {
        return false;
    }
    if (op->src[2] && (op->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[2]) ||
                       op->src[2]->ne[0] < n_dims / 2)) {
        return false;
    }
    return true;
}

static inline float rope_yarn_ramp_f(float low, float high, int i0) {
    const float y = (static_cast<float>(i0 / 2) - low) / std::fmax(0.001f, high - low);
    return 1.0f - std::fmin(1.0f, std::fmax(0.0f, y));
}

static void fill_rope_cos_sin(
        int n_dims, float freq_base, float freq_scale, float ext_factor, float attn_factor,
        const float corr_dims[2], const float * ff, int32_t pos_val, float * cos_t, float * sin_t) {
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
    float theta_base = static_cast<float>(pos_val);
    const float mscale = ext_factor != 0.0f ? attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale)) : attn_factor;
    const int half = n_dims / 2;
    for (int i = 0; i < half; ++i) {
        const float theta_extrap = ff ? (theta_base / ff[i]) : theta_base;
        float theta = freq_scale * theta_extrap;
        if (ext_factor != 0.0f) {
            const float ramp = rope_yarn_ramp_f(corr_dims[0], corr_dims[1], i * 2) * ext_factor;
            theta = theta * (1.0f - ramp) + theta_extrap * ramp;
        }
        cos_t[i] = std::cos(theta) * mscale;
        sin_t[i] = std::sin(theta) * mscale;
        theta_base *= theta_scale;
    }
}

static void fill_mrope_cos_sin(
        int n_dims, bool is_imrope, const int sections[4], float freq_base, float freq_scale,
        float ext_factor, float attn_factor, const float corr_dims[2], const float * ff,
        int32_t pt, int32_t ph, int32_t pw, int32_t pe, float * cos_t, float * sin_t) {
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
    float tt = static_cast<float>(pt), th = static_cast<float>(ph);
    float tw = static_cast<float>(pw), te = static_cast<float>(pe);
    const float mscale = ext_factor != 0.0f ? attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale)) : attn_factor;
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[1] + sections[0];
    const int half = n_dims / 2;
    for (int i = 0; i < half; ++i) {
        const int sector = sect_dims > 0 ? (i % sect_dims) : i;
        float theta_b = tt;
        if (is_imrope) {
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta_b = th;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta_b = tw;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta_b = tt;
            } else {
                theta_b = te;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta_b = th;
            } else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta_b = tw;
            } else if (sector >= sec_w + sections[2]) {
                theta_b = te;
            }
        }
        const float theta_extrap = ff ? (theta_b / ff[i]) : theta_b;
        float theta = freq_scale * theta_extrap;
        if (ext_factor != 0.0f) {
            const float ramp = rope_yarn_ramp_f(corr_dims[0], corr_dims[1], i * 2) * ext_factor;
            theta = theta * (1.0f - ramp) + theta_extrap * ramp;
        }
        cos_t[i] = std::cos(theta) * mscale;
        sin_t[i] = std::sin(theta) * mscale;
        tt *= theta_scale;
        th *= theta_scale;
        tw *= theta_scale;
        te *= theta_scale;
    }
}

static void apply_rope_head_neon(
        const float * sp, float * dp, int head_dim, int n_dims, int n_offs, bool is_normal,
        const float * cos_t, const float * sin_t) {
    if (dp != sp && n_offs > 0) {
        std::memcpy(dp, sp, static_cast<size_t>(n_offs) * sizeof(float));
    }
    const float * sp_r = sp + n_offs;
    float * dp_r = dp + n_offs;
    const int half = n_dims / 2;
    if (!is_normal) {
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
            float32x4_t x0 = vld1q_f32(sp_r + i),   x1 = vld1q_f32(sp_r + half + i);
            vst1q_f32(dp_r + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
            vst1q_f32(dp_r + half + i, vfmaq_f32(vmulq_f32(x1, c), x0, s));
        }
        for (; i < half; ++i) {
            const float x0 = sp_r[i], x1 = sp_r[half + i], c = cos_t[i], s = sin_t[i];
            dp_r[i]        = x0 * c - x1 * s;
            dp_r[half + i] = x0 * s + x1 * c;
        }
    } else {
        int i = 0;
        for (; i + 4 <= half; i += 4) {
            float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
            float32x4x2_t x = vld2q_f32(sp_r + 2 * i);
            float32x4x2_t y;
            y.val[0] = vfmsq_f32(vmulq_f32(x.val[0], c), x.val[1], s);
            y.val[1] = vfmaq_f32(vmulq_f32(x.val[1], c), x.val[0], s);
            vst2q_f32(dp_r + 2 * i, y);
        }
        for (; i < half; ++i) {
            const float x0 = sp_r[2 * i], x1 = sp_r[2 * i + 1], c = cos_t[i], s = sin_t[i];
            dp_r[2 * i]     = x0 * c - x1 * s;
            dp_r[2 * i + 1] = x0 * s + x1 * c;
        }
    }
    const int tail_off = n_offs + n_dims;
    if (dp != sp && tail_off < head_dim) {
        std::memcpy(dp + tail_off, sp + tail_off, static_cast<size_t>(head_dim - tail_off) * sizeof(float));
    }
}

static ggml_status ggml_backend_freerknpu_compute_rope(freerknpu_ctx * ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int head_dim = static_cast<int>(op->ne[0]);
    const int n_heads = static_cast<int>(op->ne[1]);
    const int n_tok = static_cast<int>(op->ne[2]);
    const int n_batch = static_cast<int>(op->ne[3]);
    const int n_dims = ggml_get_op_params_i32(op, 1);
    const int mode = ggml_get_op_params_i32(op, 2);
    const int n_ctx_orig = ggml_get_op_params_i32(op, 4);
    const int n_offs = ggml_get_op_params_i32(op, 15);
    const bool truncate = ggml_rope_get_truncate(op);
    float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f;
    float beta_fast = 32.0f, beta_slow = 1.0f;
    int sections[4]{};
    std::memcpy(&freq_base,   reinterpret_cast<const int32_t *>(op->op_params) +  5, sizeof(float));
    std::memcpy(&freq_scale,  reinterpret_cast<const int32_t *>(op->op_params) +  6, sizeof(float));
    std::memcpy(&ext_factor,  reinterpret_cast<const int32_t *>(op->op_params) +  7, sizeof(float));
    std::memcpy(&attn_factor, reinterpret_cast<const int32_t *>(op->op_params) +  8, sizeof(float));
    std::memcpy(&beta_fast,   reinterpret_cast<const int32_t *>(op->op_params) +  9, sizeof(float));
    std::memcpy(&beta_slow,   reinterpret_cast<const int32_t *>(op->op_params) + 10, sizeof(float));
    std::memcpy(sections,     reinterpret_cast<const int32_t *>(op->op_params) + 11, sizeof(sections));
    float corr_dims[2]{};
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const float * ff = (op->src[2] && op->src[2]->data) ? static_cast<const float *>(op->src[2]->data) : nullptr;
    const int half = n_dims / 2;
    const bool is_normal = (mode == GGML_ROPE_TYPE_NORMAL);
    const bool is_mrope = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
    const bool is_imrope = (mode == GGML_ROPE_TYPE_IMROPE);
    const int32_t * pos = static_cast<const int32_t *>(op->src[1]->data);

    // Check if M-RoPE has identical positions across all 4 sections (standard text inference).
    bool uniform_mrope = true;
    int32_t max_p = -1;
    for (int r = 0; r < n_tok; ++r) {
        const int32_t p = pos[r];
        if (p > max_p) {
            max_p = p;
        }
        if (is_mrope && (pos[r + n_tok] != p || pos[r + 2 * n_tok] != p || pos[r + 3 * n_tok] != p)) {
            uniform_mrope = false;
        }
    }

    // Keep up to 8 RoPE caches so hybrid SWA/full-attention models do not thrash freq_base tables.
    freerknpu_rope_cache * rc_ptr = nullptr;
    for (auto & c : ctx->rope_caches) {
        if (c.n_dims == n_dims && c.freq_base == freq_base && c.freq_scale == freq_scale &&
            c.ext_factor == ext_factor && c.attn_factor == attn_factor &&
            c.beta_fast == beta_fast && c.beta_slow == beta_slow &&
            c.n_ctx_orig == n_ctx_orig && c.truncate == truncate &&
            c.ff_ptr == ff && (!ff || (c.ff_snap.size() == size_t(half) &&
                                       std::memcmp(c.ff_snap.data(), ff, size_t(half) * sizeof(float)) == 0))) {
            rc_ptr = &c;
            break;
        }
    }
    if (!rc_ptr) {
        if (ctx->rope_caches.size() < 8) {
            ctx->rope_caches.emplace_back();
            rc_ptr = &ctx->rope_caches.back();
        } else {
            rc_ptr = &ctx->rope_caches.front();
            rc_ptr->cos_tab.clear();
            rc_ptr->sin_tab.clear();
        }
        rc_ptr->n_dims = n_dims;
        rc_ptr->freq_base = freq_base;
        rc_ptr->freq_scale = freq_scale;
        rc_ptr->ext_factor = ext_factor;
        rc_ptr->attn_factor = attn_factor;
        rc_ptr->beta_fast = beta_fast;
        rc_ptr->beta_slow = beta_slow;
        rc_ptr->n_ctx_orig = n_ctx_orig;
        rc_ptr->truncate = truncate;
        rc_ptr->ff_ptr = ff;
        rc_ptr->ff_snap.assign(ff ? ff : nullptr, ff ? ff + half : nullptr);
    }
    auto & rc = *rc_ptr;
    // During decode, use cached positions or compute just the missing position.
    if (n_tok > 1 && (!is_mrope || uniform_mrope) && max_p >= 0 && max_p < 131072) {
        const int old_pos = static_cast<int>(rc.cos_tab.size() / size_t(half));
        if (max_p + 1 > old_pos) {
            const int new_pos = std::min(131072, std::max(max_p + 1, std::max(512, old_pos * 2)));
            rc.cos_tab.resize(size_t(new_pos) * half);
            rc.sin_tab.resize(size_t(new_pos) * half);
            for (int p = old_pos; p < new_pos; ++p) {
                fill_rope_cos_sin(n_dims, freq_base, freq_scale, ext_factor, attn_factor, corr_dims, ff, p,
                                  rc.cos_tab.data() + size_t(p) * half, rc.sin_tab.data() + size_t(p) * half);
            }
        }
    }

    const int64_t total_tok = int64_t(n_tok) * n_batch;
    const int nw = (total_tok * n_heads * head_dim >= 32768) ? std::min<int>(4, static_cast<int>(total_tok)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t t0 = total_tok * tid / n_w;
        const int64_t t1 = total_tok * (tid + 1) / n_w;
        alignas(16) float cos_s[256], sin_s[256];
        std::vector<float> cos_l, sin_l;
        auto get_tmp = [&](float * & c_out, float * & s_out) {
            if (half <= 256) {
                c_out = cos_s;
                s_out = sin_s;
            } else {
                cos_l.resize(size_t(half));
                sin_l.resize(size_t(half));
                c_out = cos_l.data();
                s_out = sin_l.data();
            }
        };
        for (int64_t tb = t0; tb < t1; ++tb) {
            const int i2 = static_cast<int>(tb % n_tok);
            const int i3 = static_cast<int>(tb / n_tok);
            const float * cp = nullptr;
            const float * sp = nullptr;
            if (is_mrope && !uniform_mrope) {
                float * cl, * sl;
                get_tmp(cl, sl);
                fill_mrope_cos_sin(n_dims, is_imrope, sections, freq_base, freq_scale, ext_factor, attn_factor,
                                   corr_dims, ff, pos[i2], pos[i2 + n_tok], pos[i2 + 2 * n_tok], pos[i2 + 3 * n_tok],
                                   cl, sl);
                cp = cl;
                sp = sl;
            } else {
                const int32_t pv = pos[i2];
                if (pv >= 0 && size_t(pv + 1) * half <= rc.cos_tab.size()) {
                    cp = rc.cos_tab.data() + size_t(pv) * half;
                    sp = rc.sin_tab.data() + size_t(pv) * half;
                } else {
                    float * cl, * sl;
                    get_tmp(cl, sl);
                    fill_rope_cos_sin(n_dims, freq_base, freq_scale, ext_factor, attn_factor, corr_dims, ff, pv, cl, sl);
                    cp = cl;
                    sp = sl;
                }
            }
            const char * s_tok = static_cast<const char *>(src0->data) + i3 * src0->nb[3] + i2 * src0->nb[2];
            char * d_tok = static_cast<char *>(op->data) + i3 * op->nb[3] + i2 * op->nb[2];
            for (int h = 0; h < n_heads; ++h) {
                apply_rope_head_neon(
                    reinterpret_cast<const float *>(s_tok + h * src0->nb[1]),
                    reinterpret_cast<float *>(d_tok + h * op->nb[1]),
                    head_dim, n_dims, n_offs, is_normal, cp, sp);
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

// 4x4 NEON transpose; requires rows and cols to be multiples of 4.
static void gdn_transpose_f32(const float * src, int64_t src_ld, float * dst, int64_t dst_ld,
                              int64_t rows, int64_t cols) {
    for (int64_t i = 0; i < rows; i += 4) {
        for (int64_t j = 0; j < cols; j += 4) {
            float32x4_t r0 = vld1q_f32(src + (i + 0) * src_ld + j);
            float32x4_t r1 = vld1q_f32(src + (i + 1) * src_ld + j);
            float32x4_t r2 = vld1q_f32(src + (i + 2) * src_ld + j);
            float32x4_t r3 = vld1q_f32(src + (i + 3) * src_ld + j);
            float32x4_t t0 = vtrn1q_f32(r0, r1);
            float32x4_t t1 = vtrn2q_f32(r0, r1);
            float32x4_t t2 = vtrn1q_f32(r2, r3);
            float32x4_t t3 = vtrn2q_f32(r2, r3);
            vst1q_f32(dst + (j + 0) * dst_ld + i,
                      vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
            vst1q_f32(dst + (j + 1) * dst_ld + i,
                      vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
            vst1q_f32(dst + (j + 2) * dst_ld + i,
                      vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
            vst1q_f32(dst + (j + 3) * dst_ld + i,
                      vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
        }
    }
}

// 4x8 FP32 NEON GEMM: C[M, N] = beta_c * C[M, N] + alpha * A[M, K] @ B[K, N].
// Requires M, N, K multiples of 4.
static void gdn_gemm_nn(int64_t M, int64_t N, int64_t K,
                        const float * A, int64_t lda,
                        const float * B, int64_t ldb,
                        float * C, int64_t ldc,
                        float alpha, float beta_c,
                        bool lower_tri_out, bool lower_tri_a) {
    const float32x4_t valpha = vdupq_n_f32(alpha);
    const float32x4_t vbeta = vdupq_n_f32(beta_c);
    int64_t j = 0;
    for (; j + 8 <= N; j += 8) {
        const int64_t i_start = lower_tri_out ? j : 0;
        for (int64_t i = i_start; i < M; i += 4) {
            const float * a0 = A + (i + 0) * lda;
            const float * a1 = A + (i + 1) * lda;
            const float * a2 = A + (i + 2) * lda;
            const float * a3 = A + (i + 3) * lda;
            const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 4) : K;
            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
            for (int64_t k = 0; k < k_end; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                const float * bk0 = B + (k + 0) * ldb + j;
                const float * bk1 = B + (k + 1) * ldb + j;
                const float * bk2 = B + (k + 2) * ldb + j;
                const float * bk3 = B + (k + 3) * ldb + j;
                float32x4_t b0, b1;
                b0 = vld1q_f32(bk0); b1 = vld1q_f32(bk0 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 0); c01 = vfmaq_laneq_f32(c01, b1, va0, 0);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 0); c11 = vfmaq_laneq_f32(c11, b1, va1, 0);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 0); c21 = vfmaq_laneq_f32(c21, b1, va2, 0);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 0); c31 = vfmaq_laneq_f32(c31, b1, va3, 0);
                b0 = vld1q_f32(bk1); b1 = vld1q_f32(bk1 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 1); c01 = vfmaq_laneq_f32(c01, b1, va0, 1);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 1); c11 = vfmaq_laneq_f32(c11, b1, va1, 1);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 1); c21 = vfmaq_laneq_f32(c21, b1, va2, 1);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 1); c31 = vfmaq_laneq_f32(c31, b1, va3, 1);
                b0 = vld1q_f32(bk2); b1 = vld1q_f32(bk2 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 2); c01 = vfmaq_laneq_f32(c01, b1, va0, 2);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 2); c11 = vfmaq_laneq_f32(c11, b1, va1, 2);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 2); c21 = vfmaq_laneq_f32(c21, b1, va2, 2);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 2); c31 = vfmaq_laneq_f32(c31, b1, va3, 2);
                b0 = vld1q_f32(bk3); b1 = vld1q_f32(bk3 + 4);
                c00 = vfmaq_laneq_f32(c00, b0, va0, 3); c01 = vfmaq_laneq_f32(c01, b1, va0, 3);
                c10 = vfmaq_laneq_f32(c10, b0, va1, 3); c11 = vfmaq_laneq_f32(c11, b1, va1, 3);
                c20 = vfmaq_laneq_f32(c20, b0, va2, 3); c21 = vfmaq_laneq_f32(c21, b1, va2, 3);
                c30 = vfmaq_laneq_f32(c30, b0, va3, 3); c31 = vfmaq_laneq_f32(c31, b1, va3, 3);
            }
            float * d0 = C + (i + 0) * ldc + j;
            float * d1 = C + (i + 1) * ldc + j;
            float * d2 = C + (i + 2) * ldc + j;
            float * d3 = C + (i + 3) * ldc + j;
            if (beta_c == 0.0f && alpha == 1.0f) {
                vst1q_f32(d0, c00); vst1q_f32(d0 + 4, c01);
                vst1q_f32(d1, c10); vst1q_f32(d1 + 4, c11);
                vst1q_f32(d2, c20); vst1q_f32(d2 + 4, c21);
                vst1q_f32(d3, c30); vst1q_f32(d3 + 4, c31);
            } else if (beta_c == 1.0f && alpha == -1.0f) {
                vst1q_f32(d0, vsubq_f32(vld1q_f32(d0), c00)); vst1q_f32(d0 + 4, vsubq_f32(vld1q_f32(d0 + 4), c01));
                vst1q_f32(d1, vsubq_f32(vld1q_f32(d1), c10)); vst1q_f32(d1 + 4, vsubq_f32(vld1q_f32(d1 + 4), c11));
                vst1q_f32(d2, vsubq_f32(vld1q_f32(d2), c20)); vst1q_f32(d2 + 4, vsubq_f32(vld1q_f32(d2 + 4), c21));
                vst1q_f32(d3, vsubq_f32(vld1q_f32(d3), c30)); vst1q_f32(d3 + 4, vsubq_f32(vld1q_f32(d3 + 4), c31));
            } else if (beta_c == 0.0f) {
                vst1q_f32(d0, vmulq_f32(c00, valpha)); vst1q_f32(d0 + 4, vmulq_f32(c01, valpha));
                vst1q_f32(d1, vmulq_f32(c10, valpha)); vst1q_f32(d1 + 4, vmulq_f32(c11, valpha));
                vst1q_f32(d2, vmulq_f32(c20, valpha)); vst1q_f32(d2 + 4, vmulq_f32(c21, valpha));
                vst1q_f32(d3, vmulq_f32(c30, valpha)); vst1q_f32(d3 + 4, vmulq_f32(c31, valpha));
            } else {
                vst1q_f32(d0, vfmaq_f32(vmulq_f32(vld1q_f32(d0), vbeta), c00, valpha));
                vst1q_f32(d0 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(d0 + 4), vbeta), c01, valpha));
                vst1q_f32(d1, vfmaq_f32(vmulq_f32(vld1q_f32(d1), vbeta), c10, valpha));
                vst1q_f32(d1 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(d1 + 4), vbeta), c11, valpha));
                vst1q_f32(d2, vfmaq_f32(vmulq_f32(vld1q_f32(d2), vbeta), c20, valpha));
                vst1q_f32(d2 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(d2 + 4), vbeta), c21, valpha));
                vst1q_f32(d3, vfmaq_f32(vmulq_f32(vld1q_f32(d3), vbeta), c30, valpha));
                vst1q_f32(d3 + 4, vfmaq_f32(vmulq_f32(vld1q_f32(d3 + 4), vbeta), c31, valpha));
            }
        }
    }
    if (j < N) {
        const int64_t i_start = lower_tri_out ? j : 0;
        for (int64_t i = i_start; i < M; i += 4) {
            const float * a0 = A + (i + 0) * lda;
            const float * a1 = A + (i + 1) * lda;
            const float * a2 = A + (i + 2) * lda;
            const float * a3 = A + (i + 3) * lda;
            const int64_t k_end = lower_tri_a ? std::min<int64_t>(K, i + 4) : K;
            float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0), c3 = vdupq_n_f32(0);
            for (int64_t k = 0; k < k_end; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                float32x4_t b0;
                b0 = vld1q_f32(B + (k + 0) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 0); c1 = vfmaq_laneq_f32(c1, b0, va1, 0);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 0); c3 = vfmaq_laneq_f32(c3, b0, va3, 0);
                b0 = vld1q_f32(B + (k + 1) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 1); c1 = vfmaq_laneq_f32(c1, b0, va1, 1);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 1); c3 = vfmaq_laneq_f32(c3, b0, va3, 1);
                b0 = vld1q_f32(B + (k + 2) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 2); c1 = vfmaq_laneq_f32(c1, b0, va1, 2);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 2); c3 = vfmaq_laneq_f32(c3, b0, va3, 2);
                b0 = vld1q_f32(B + (k + 3) * ldb + j);
                c0 = vfmaq_laneq_f32(c0, b0, va0, 3); c1 = vfmaq_laneq_f32(c1, b0, va1, 3);
                c2 = vfmaq_laneq_f32(c2, b0, va2, 3); c3 = vfmaq_laneq_f32(c3, b0, va3, 3);
            }
            float * d0 = C + (i + 0) * ldc + j;
            float * d1 = C + (i + 1) * ldc + j;
            float * d2 = C + (i + 2) * ldc + j;
            float * d3 = C + (i + 3) * ldc + j;
            if (beta_c == 0.0f && alpha == 1.0f) {
                vst1q_f32(d0, c0); vst1q_f32(d1, c1); vst1q_f32(d2, c2); vst1q_f32(d3, c3);
            } else if (beta_c == 1.0f && alpha == -1.0f) {
                vst1q_f32(d0, vsubq_f32(vld1q_f32(d0), c0)); vst1q_f32(d1, vsubq_f32(vld1q_f32(d1), c1));
                vst1q_f32(d2, vsubq_f32(vld1q_f32(d2), c2)); vst1q_f32(d3, vsubq_f32(vld1q_f32(d3), c3));
            } else if (beta_c == 0.0f) {
                vst1q_f32(d0, vmulq_f32(c0, valpha)); vst1q_f32(d1, vmulq_f32(c1, valpha));
                vst1q_f32(d2, vmulq_f32(c2, valpha)); vst1q_f32(d3, vmulq_f32(c3, valpha));
            } else {
                vst1q_f32(d0, vfmaq_f32(vmulq_f32(vld1q_f32(d0), vbeta), c0, valpha));
                vst1q_f32(d1, vfmaq_f32(vmulq_f32(vld1q_f32(d1), vbeta), c1, valpha));
                vst1q_f32(d2, vfmaq_f32(vmulq_f32(vld1q_f32(d2), vbeta), c2, valpha));
                vst1q_f32(d3, vfmaq_f32(vmulq_f32(vld1q_f32(d3), vbeta), c3, valpha));
            }
        }
    }
}

// L1-tiled 4-row-outer / token-inner NEON GatedDeltaNet for short sequences,
// and chunkwise WY-representation FP32 NEON GEMM for prefill (n_tokens >= 32).
static ggml_status ggml_backend_freerknpu_compute_gdn(
        ggml_tensor * dst, float * state_out_override = nullptr) {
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
    float * state_out_base = state_out_override ? state_out_override : (attn_out_base + s_v * n_h * n_tokens * n_seqs);
    const float scale = 1.0f / std::sqrt(static_cast<float>(s_v));
    const bool share_qk = (n_tokens >= 32) && (neq1 == nek1) && (n_h > neq1) && ((n_h % neq1) == 0);
    const int64_t v_rep = share_qk ? (n_h / neq1) : 1;
    const int64_t total_units = (n_h / v_rep) * n_seqs;
    const int nw = total_units > 1 ? std::min(4, static_cast<int>(total_units)) : 1;

    auto run_worker = [&](int tid, int n_w) {
        const int64_t u0 = total_units * tid / n_w;
        const int64_t u1 = total_units * (tid + 1) / n_w;
        constexpr int64_t MAX_CHUNK = 32;
        const int64_t chunk_sz = 32;
        std::vector<float> decay_v, beta_v, q_loc, k_loc, v_loc;
        std::vector<float> S_t_all, KQ_c, V_c, K_t, K_t_dec, U_buf, PO_buf;
        alignas(16) float G_KK_raw[MAX_CHUNK * MAX_CHUNK];
        alignas(16) float G_QK_raw[MAX_CHUNK * MAX_CHUNK];
        alignas(16) float G_KK[MAX_CHUNK * MAX_CHUNK];
        alignas(16) float G_QK[MAX_CHUNK * MAX_CHUNK];
        alignas(16) float sbuf[4][256];
        const int64_t n_groups = n_h / v_rep;

        auto gemm_fast = [&](int64_t M, int64_t N, int64_t K,
                             const float * A, int64_t lda, const float * B, int64_t ldb,
                             float * C, int64_t ldc, float alpha, float beta_c,
                             bool lower_tri_out, bool lower_tri_a) {
            gdn_gemm_nn(M, N, K, A, lda, B, ldb, C, ldc, alpha, beta_c, lower_tri_out, lower_tri_a);
        };

        for (int64_t u = u0; u < u1; ++u) {
            const int64_t ig = u % n_groups, iv3 = u / n_groups;
            const int64_t iq3 = iv3 / rq3, ik3 = iv3 / rk3;

            if (n_tokens == 1) {
                const int64_t iv1 = ig;
                const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1;
                const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * s_v * s_v;
                float * s_out = state_out_base + (iv3 * n_h + iv1) * s_v * s_v;
                float * attn0 = attn_out_base + (iv3 * n_h + iv1) * s_v;
                const float * q_d = reinterpret_cast<const float *>(
                    static_cast<const char *>(src_q->data) + iq3 * nbq3 + iq1 * nbq1);
                const float * k_d = reinterpret_cast<const float *>(
                    static_cast<const char *>(src_k->data) + ik3 * nbk3 + ik1 * nbk1);
                const float * v_d = reinterpret_cast<const float *>(
                    static_cast<const char *>(src_v->data) + iv3 * nbv3 + iv1 * nbv1);
                const float dc = std::exp(*reinterpret_cast<const float *>(
                    static_cast<const char *>(src_g->data) + iv3 * nbg3 + iv1 * nbg1));
                const float bt = *reinterpret_cast<const float *>(
                    static_cast<const char *>(src_beta->data) + iv3 * nbb3 + iv1 * nbb1);
                const float32x4_t vdc = vdupq_n_f32(dc);
                for (int64_t j = 0; j < s_v; j += 4) {
                    const float * r0 = s_in + (j + 0) * s_v, * r1 = s_in + (j + 1) * s_v;
                    const float * r2 = s_in + (j + 2) * s_v, * r3 = s_in + (j + 3) * s_v;
                    if (j + 4 < s_v) {
                        __builtin_prefetch(s_in + (j + 4) * s_v, 0, 1);
                        __builtin_prefetch(s_in + (j + 6) * s_v, 0, 1);
                    }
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

            bool use_chunk = n_tokens >= 32;
            if (use_chunk) {
                for (int64_t rep = 0; rep < v_rep && use_chunk; ++rep) {
                    const int64_t iv1 = ig + rep * neq1;
                    const char * g_h = static_cast<const char *>(src_g->data) + iv3 * nbg3 + iv1 * nbg1;
                    for (int64_t t = 0; t < n_tokens; ++t) {
                        const float gt = *reinterpret_cast<const float *>(g_h + t * nbg2);
                        if (!(gt <= 0.0f)) {
                            use_chunk = false;
                            break;
                        }
                    }
                }
            }
            if (use_chunk) {
                const int64_t iq1 = ig % neq1, ik1 = ig % nek1;
                const char * q_h = static_cast<const char *>(src_q->data) + iq3 * nbq3 + iq1 * nbq1;
                const char * k_h = static_cast<const char *>(src_k->data) + ik3 * nbk3 + ik1 * nbk1;
                const size_t s_elems = size_t(s_v) * s_v;
                S_t_all.resize(size_t(v_rep) * s_elems);
                KQ_c.resize(size_t(2 * chunk_sz) * s_v);
                V_c.resize(size_t(chunk_sz) * s_v);
                K_t.resize(size_t(s_v) * chunk_sz);
                if (v_rep > 1) {
                    K_t_dec.resize(size_t(s_v) * chunk_sz);
                }
                U_buf.resize(size_t(chunk_sz) * s_v);
                PO_buf.resize(size_t(2 * chunk_sz) * s_v);

                std::vector<uint8_t> s_zero_v(static_cast<size_t>(v_rep), 1);
                for (int64_t rep = 0; rep < v_rep; ++rep) {
                    const int64_t iv1 = ig + rep * neq1;
                    const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * s_v * s_v;
                    bool sz = true;
                    for (size_t idx = 0; idx < s_elems; idx += 4) {
                        if (vmaxvq_u32(vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(s_in + idx)))) != 0) {
                            sz = false;
                            break;
                        }
                    }
                    s_zero_v[static_cast<size_t>(rep)] = sz ? 1 : 0;
                    if (!sz) {
                        gdn_transpose_f32(s_in, s_v, S_t_all.data() + size_t(rep) * s_elems, s_v, s_v, s_v);
                    }
                }

                double gamma[MAX_CHUNK];
                float g_exp[MAX_CHUNK];
                float b_c[MAX_CHUNK];
                alignas(16) float end_dec[MAX_CHUNK];
                const float32x4_t v_min_exp = vdupq_n_f32(-86.0f);
                const float32x4_t v_zero = vdupq_n_f32(0.0f);
                const float32x4_t v_scale = vdupq_n_f32(scale);

                for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk_sz) {
                    const int64_t c = std::min<int64_t>(chunk_sz, n_tokens - t0);
                    const int64_t c_pad = (c + 3) & ~3;
                    float * K_ptr = KQ_c.data();
                    float * Q_ptr = KQ_c.data() + c_pad * s_v;
                    float * P_ptr = PO_buf.data();
                    float * O_ptr = PO_buf.data() + c_pad * s_v;
                    for (int64_t t = 0; t < c; ++t) {
                        std::memcpy(Q_ptr + t * s_v, q_h + (t0 + t) * nbq2, size_t(s_v) * sizeof(float));
                        std::memcpy(K_ptr + t * s_v, k_h + (t0 + t) * nbk2, size_t(s_v) * sizeof(float));
                    }
                    for (int64_t t = c; t < c_pad; ++t) {
                        std::memset(Q_ptr + t * s_v, 0, size_t(s_v) * sizeof(float));
                        std::memset(K_ptr + t * s_v, 0, size_t(s_v) * sizeof(float));
                    }
                    // Compute K_t, K@K^T, Q@K^T once and share across v_rep value heads.
                    gdn_transpose_f32(K_ptr, s_v, K_t.data(), c_pad, c_pad, s_v);
                    gemm_fast(c_pad, c_pad, s_v, K_ptr, s_v, K_t.data(), c_pad, G_KK_raw, c_pad, 1.0f, 0.0f, true, false);
                    gemm_fast(c_pad, c_pad, s_v, Q_ptr, s_v, K_t.data(), c_pad, G_QK_raw, c_pad, 1.0f, 0.0f, true, false);

                    for (int64_t rep = 0; rep < v_rep; ++rep) {
                        const int64_t iv1 = ig + rep * neq1;
                        const char * v_h = static_cast<const char *>(src_v->data) + iv3 * nbv3 + iv1 * nbv1;
                        const char * g_h = static_cast<const char *>(src_g->data) + iv3 * nbg3 + iv1 * nbg1;
                        const char * b_h = static_cast<const char *>(src_beta->data) + iv3 * nbb3 + iv1 * nbb1;
                        float * attn0 = attn_out_base + (iv3 * n_tokens * n_h + iv1) * s_v;
                        float * S_t = S_t_all.data() + size_t(rep) * s_elems;
                        bool s_zero = s_zero_v[static_cast<size_t>(rep)] != 0;

                        double acc = 0.0;
                        for (int64_t t = 0; t < c; ++t) {
                            acc += static_cast<double>(*reinterpret_cast<const float *>(g_h + (t0 + t) * nbg2));
                            gamma[t] = acc;
                            g_exp[t] = (acc < -86.0) ? 0.0f : static_cast<float>(std::exp(acc));
                            b_c[t] = *reinterpret_cast<const float *>(b_h + (t0 + t) * nbb2);
                            std::memcpy(V_c.data() + t * s_v, v_h + (t0 + t) * nbv2, size_t(s_v) * sizeof(float));
                        }
                        for (int64_t t = c; t < c_pad; ++t) {
                            std::memset(V_c.data() + t * s_v, 0, size_t(s_v) * sizeof(float));
                        }

                        // Build M (strictly lower triangular) and L_QK (lower triangular) from shared Gram matrices.
                        for (int64_t t = 0; t < c; ++t) {
                            const float * rk_row = G_KK_raw + t * c_pad;
                            const float * rq_row = G_QK_raw + t * c_pad;
                            float * m_row = G_KK + t * c_pad;
                            float * l_row = G_QK + t * c_pad;
                            const double gt = gamma[t];
                            const float bt = b_c[t];
                            const float32x4_t vbt = vdupq_n_f32(bt);
                            int64_t s = 0;
                            for (; s + 4 <= t; s += 4) {
                                alignas(16) float df[4] = {
                                    static_cast<float>(gt - gamma[s + 0]),
                                    static_cast<float>(gt - gamma[s + 1]),
                                    static_cast<float>(gt - gamma[s + 2]),
                                    static_cast<float>(gt - gamma[s + 3]),
                                };
                                const float32x4_t vdf = vld1q_f32(df);
                                const float32x4_t vdec = vbslq_f32(vcltq_f32(vdf, v_min_exp), v_zero, fast_exp_f32x4(vdf));
                                vst1q_f32(l_row + s, vmulq_f32(vdec, vld1q_f32(rq_row + s)));
                                vst1q_f32(m_row + s, vmulq_f32(vmulq_f32(vbt, vdec), vld1q_f32(rk_row + s)));
                            }
                            for (; s < t; ++s) {
                                const double df = gt - gamma[s];
                                const float dec = (df < -86.0) ? 0.0f : static_cast<float>(std::exp(df));
                                l_row[s] = rq_row[s] * dec;
                                m_row[s] = rk_row[s] * (bt * dec);
                            }
                            l_row[t] = rq_row[t];
                            m_row[t] = 0.0f;
                            for (int64_t s2 = t + 1; s2 < c_pad; ++s2) {
                                l_row[s2] = 0.0f;
                                m_row[s2] = 0.0f;
                            }
                        }
                        for (int64_t t = c; t < c_pad; ++t) {
                            std::memset(G_KK + t * c_pad, 0, size_t(c_pad) * sizeof(float));
                            std::memset(G_QK + t * c_pad, 0, size_t(c_pad) * sizeof(float));
                        }

                        if (!s_zero) {
                            gemm_fast(2 * c_pad, s_v, s_v, KQ_c.data(), s_v, S_t, s_v, PO_buf.data(), s_v, 1.0f, 0.0f, false, false);
                            for (int64_t t = 0; t < c; ++t) {
                                const float32x4_t vge = vdupq_n_f32(g_exp[t]);
                                const float32x4_t vbt = vdupq_n_f32(b_c[t]);
                                const float * vr = V_c.data() + t * s_v;
                                const float * pr = P_ptr + t * s_v;
                                float * ur = U_buf.data() + t * s_v;
                                for (int64_t j = 0; j < s_v; j += 4) {
                                    vst1q_f32(ur + j, vmulq_f32(vbt, vfmsq_f32(vld1q_f32(vr + j), vge, vld1q_f32(pr + j))));
                                }
                            }
                        } else {
                            for (int64_t t = 0; t < c; ++t) {
                                const float32x4_t vbt = vdupq_n_f32(b_c[t]);
                                const float * vr = V_c.data() + t * s_v;
                                float * ur = U_buf.data() + t * s_v;
                                for (int64_t j = 0; j < s_v; j += 4) {
                                    vst1q_f32(ur + j, vmulq_f32(vbt, vld1q_f32(vr + j)));
                                }
                            }
                        }
                        for (int64_t t = c; t < c_pad; ++t) {
                            std::memset(U_buf.data() + t * s_v, 0, size_t(s_v) * sizeof(float));
                        }

                        // Blocked forward substitution solving (I + M) U = R in-place.
                        for (int64_t b0 = 0; b0 < c; b0 += 8) {
                            const int64_t b_rows = std::min<int64_t>(8, c_pad - b0);
                            if (b0 > 0) {
                                gdn_gemm_nn(b_rows, s_v, b0, G_KK + b0 * c_pad, c_pad, U_buf.data(), s_v,
                                            U_buf.data() + b0 * s_v, s_v, -1.0f, 1.0f, false, false);
                            }
                            const int64_t b_end = std::min<int64_t>(b0 + 8, c);
                            for (int64_t t = b0 + 1; t < b_end; ++t) {
                                float * ut = U_buf.data() + t * s_v;
                                const float * m_row = G_KK + t * c_pad;
                                for (int64_t s = b0; s < t; ++s) {
                                    const float mts = m_row[s];
                                    if (mts == 0.0f) {
                                        continue;
                                    }
                                    const float32x4_t vm = vdupq_n_f32(mts);
                                    const float * us = U_buf.data() + s * s_v;
                                    for (int64_t j = 0; j < s_v; j += 4) {
                                        vst1q_f32(ut + j, vfmsq_f32(vld1q_f32(ut + j), vm, vld1q_f32(us + j)));
                                    }
                                }
                            }
                        }

                        // Intra-chunk output O_intra = L_QK @ U (reuse P_ptr), then combine with O_inter.
                        gemm_fast(c_pad, s_v, c_pad, G_QK, c_pad, U_buf.data(), s_v, P_ptr, s_v, 1.0f, 0.0f, false, true);
                        for (int64_t t = 0; t < c; ++t) {
                            float * ao = attn0 + (t0 + t) * s_v * n_h;
                            const float * oi = P_ptr + t * s_v;
                            if (s_zero) {
                                for (int64_t j = 0; j < s_v; j += 4) {
                                    vst1q_f32(ao + j, vmulq_f32(v_scale, vld1q_f32(oi + j)));
                                }
                            } else {
                                const float32x4_t vge = vdupq_n_f32(g_exp[t]);
                                const float * oin = O_ptr + t * s_v;
                                for (int64_t j = 0; j < s_v; j += 4) {
                                    vst1q_f32(ao + j, vmulq_f32(v_scale, vfmaq_f32(vld1q_f32(oi + j), vge, vld1q_f32(oin + j))));
                                }
                            }
                        }

                        // Scale K_t columns by exp(gamma[c-1] - gamma[s]) and update S_t.
                        const double g_last = gamma[c - 1];
                        for (int64_t s = 0; s < c; ++s) {
                            const double df = g_last - gamma[s];
                            end_dec[s] = (df < -86.0) ? 0.0f : static_cast<float>(std::exp(df));
                        }
                        for (int64_t s = c; s < c_pad; ++s) {
                            end_dec[s] = 0.0f;
                        }
                        float * kt_use = (v_rep > 1) ? K_t_dec.data() : K_t.data();
                        for (int64_t i = 0; i < s_v; ++i) {
                            const float * ks = K_t.data() + i * c_pad;
                            float * kd = kt_use + i * c_pad;
                            for (int64_t s = 0; s < c_pad; s += 4) {
                                vst1q_f32(kd + s, vmulq_f32(vld1q_f32(ks + s), vld1q_f32(end_dec + s)));
                            }
                        }
                        const float end_beta = s_zero ? 0.0f : g_exp[c - 1];
                        gemm_fast(s_v, s_v, c_pad, kt_use, c_pad, U_buf.data(), s_v,
                                  S_t, s_v, 1.0f, end_beta, false, false);
                        s_zero_v[static_cast<size_t>(rep)] = 0;
                    }
                }

                for (int64_t rep = 0; rep < v_rep; ++rep) {
                    const int64_t iv1 = ig + rep * neq1;
                    float * s_out = state_out_base + (iv3 * n_h + iv1) * s_v * s_v;
                    gdn_transpose_f32(S_t_all.data() + size_t(rep) * s_elems, s_v, s_out, s_v, s_v, s_v);
                }
                continue;
            }

            for (int64_t rep = 0; rep < v_rep; ++rep) {
                const int64_t iv1 = ig + rep * neq1;
                const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1;
                const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * s_v * s_v;
                float * s_out = state_out_base + (iv3 * n_h + iv1) * s_v * s_v;
                float * attn0 = attn_out_base + (iv3 * n_tokens * n_h + iv1) * s_v;
                const char * q_h = static_cast<const char *>(src_q->data) + iq3 * nbq3 + iq1 * nbq1;
                const char * k_h = static_cast<const char *>(src_k->data) + ik3 * nbk3 + ik1 * nbk1;
                const char * v_h = static_cast<const char *>(src_v->data) + iv3 * nbv3 + iv1 * nbv1;
                const char * g_h = static_cast<const char *>(src_g->data) + iv3 * nbg3 + iv1 * nbg1;
                const char * b_h = static_cast<const char *>(src_beta->data) + iv3 * nbb3 + iv1 * nbb1;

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

static bool freerknpu_supports_mul_mat_id(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT_ID || !op->src[0] || !op->src[1] || !op->src[2]) {
        return false;
    }
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1], * ids = op->src[2];
    if (!is_i8_weight_type(w->type) || a->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[3] != 1 || a->ne[3] != 1 || op->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t k = w->ne[0], n = w->ne[1], n_tokens = ids->ne[1];
    if (k < 1 || n < 1 || k > UINT32_MAX || n > UINT32_MAX || k % ggml_blck_size(w->type) != 0) {
        return false;
    }
    if (!freerknpu_supports_matmul(1, static_cast<uint32_t>(n), static_cast<uint32_t>(k))) {
        return false;
    }
    return a->ne[0] == k && op->ne[0] == n && op->ne[1] == ids->ne[0] && op->ne[2] == n_tokens &&
           a->ne[2] == n_tokens && (a->ne[1] == 1 || a->ne[1] == ids->ne[0]) &&
           w->nb[0] == ggml_type_size(w->type) && w->nb[1] == ggml_row_size(w->type, k) &&
           a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
}

static bool can_batch_i8_mul_mat_id(const ggml_tensor * op) {
    if (!freerknpu_supports_mul_mat_id(op)) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    ggml_backend_buffer_t wbuf = w->view_src ? w->view_src->buffer : w->buffer;
    return wbuf && wbuf->buft == ggml_backend_freerknpu_buffer_type() &&
           ggml_backend_buffer_get_usage(wbuf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static ggml_status ggml_backend_freerknpu_compute_mul_mat_id(freerknpu_ctx * ctx, ggml_tensor * op) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * w = op->src[0], * a = op->src[1], * ids = op->src[2];
    const uint32_t k = static_cast<uint32_t>(w->ne[0]), n = static_cast<uint32_t>(w->ne[1]);
    const int64_t n_as = w->ne[2], n_ids = ids->ne[0], n_tokens = ids->ne[1], na1 = a->ne[1];

    std::vector<std::vector<std::pair<int64_t, int64_t>>> exp_rows(static_cast<size_t>(n_as));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t slot = 0; slot < n_ids; ++slot) {
            const int32_t e = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(ids->data) + t * ids->nb[1] + slot * ids->nb[0]);
            if (e < 0) {
                std::memset(static_cast<char *>(op->data) + slot * op->nb[1] + t * op->nb[2],
                            0, size_t(n) * sizeof(float));
                continue;
            }
            if (e >= n_as) {
                return GGML_STATUS_FAILED;
            }
            exp_rows[static_cast<size_t>(e)].emplace_back(slot, t);
        }
    }

    for (int64_t e = 0; e < n_as; ++e) {
        const auto & rows = exp_rows[static_cast<size_t>(e)];
        if (rows.empty()) {
            continue;
        }
        const freerknpu_weight * pw = get_or_prepare_i8_expert(w, static_cast<int32_t>(e));
        std::vector<int8_t> q_tmp;
        std::vector<float> s_tmp;
        if (!pw) {
            const uint8_t * ptr = static_cast<const uint8_t *>(w->data) + size_t(e) * w->nb[2];
            if (!quantize_weight_rows_i8_ptr(ptr, w->type, w->nb[1], n, k, q_tmp, s_tmp)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
        }
        const size_t total = rows.size();
        for (size_t off = 0; off < total; ) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(4096, total - off));
            // Pad 2+ token expert batches to a multiple of 4 (min 8) so RK3588 uses the fast SDK path.
            const uint32_t m_pad = (cnt >= 2 && cnt <= 4092) ? std::max<uint32_t>(8u, (cnt + 3u) & ~3u) : cnt;
            ctx->moe_in_buf.resize(size_t(m_pad) * k);
            ctx->moe_out_buf.resize(size_t(m_pad) * n);
            for (uint32_t r = 0; r < cnt; ++r) {
                const int64_t slot = rows[off + r].first, t = rows[off + r].second;
                const char * src_r = static_cast<const char *>(a->data) + (slot % na1) * a->nb[1] + t * a->nb[2];
                std::memcpy(ctx->moe_in_buf.data() + size_t(r) * k, src_r, size_t(k) * sizeof(float));
            }
            if (m_pad > cnt) {
                std::memset(ctx->moe_in_buf.data() + size_t(cnt) * k, 0, size_t(m_pad - cnt) * k * sizeof(float));
            }
            const int rc = pw
                ? freerknpu_matmul_prepared_i8(dev, m_pad, ctx->moe_in_buf.data(), pw, ctx->moe_out_buf.data())
                : freerknpu_matmul_i8(dev, m_pad, n, k, ctx->moe_in_buf.data(), q_tmp.data(), s_tmp.data(),
                                      ctx->moe_out_buf.data());
            if (rc != 0) {
                GGML_LOG_ERROR("FreeRKNPU: mul_mat_id failed (%d)\n", rc);
                return GGML_STATUS_FAILED;
            }
            for (uint32_t r = 0; r < cnt; ++r) {
                const int64_t slot = rows[off + r].first, t = rows[off + r].second;
                char * dst_r = static_cast<char *>(op->data) + slot * op->nb[1] + t * op->nb[2];
                std::memcpy(dst_r, ctx->moe_out_buf.data() + size_t(r) * n, size_t(n) * sizeof(float));
            }
            off += cnt;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void prewarm_i8_experts_glu(const ggml_tensor * wg, const ggml_tensor * wu, const ggml_tensor * wd) {
    if (!wg || !wu || !wd || wg->ne[2] <= 1 || wg->ne[2] > 128) {
        return;
    }
    ggml_backend_buffer_t wbuf = wg->view_src ? wg->view_src->buffer : wg->buffer;
    if (!wbuf || wbuf->buft != ggml_backend_freerknpu_buffer_type() ||
        ggml_backend_buffer_get_usage(wbuf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return;
    }
    auto * cache = static_cast<freerknpu_buf_ctx *>(wbuf->context);
    const uint32_t n = static_cast<uint32_t>(wd->ne[1]), k = static_cast<uint32_t>(wd->ne[0]);
    const size_t nbytes = size_t(n) * wd->nb[1];
    {
        std::lock_guard<std::mutex> lock(cache->mu);
        const uint8_t * last_ptr = static_cast<const uint8_t *>(wd->data) + size_t(wd->ne[2] - 1) * wd->nb[2];
        if (find_weight_slice(cache, last_ptr, n, k, wd->type, nbytes)) {
            return;
        }
    }
    // Prepare gate/up/down together per expert so each expert stays in one IOMMU domain.
    for (int64_t e = 0; e < wg->ne[2]; ++e) {
        const int32_t ei = static_cast<int32_t>(e);
        if (!get_or_prepare_i8_expert(wg, ei) ||
            !get_or_prepare_i8_expert(wu, ei) ||
            !get_or_prepare_i8_expert(wd, ei)) {
            break;
        }
    }
}

static ggml_status ggml_backend_freerknpu_compute_moe_ffn_glu(
        freerknpu_ctx * ctx, ggml_tensor * op_g, ggml_tensor * op_u, ggml_tensor * op_d, int glu_op) {
    freerknpu_device * dev = ctx->dev.get();
    const ggml_tensor * wg = op_g->src[0], * wu = op_u->src[0], * wd = op_d->src[0];
    const ggml_tensor * a = op_g->src[1], * ids = op_g->src[2];
    const uint32_t k_in = static_cast<uint32_t>(wg->ne[0]), n_out = static_cast<uint32_t>(wd->ne[1]);
    const int64_t n_as = wg->ne[2], n_ids = ids->ne[0], n_tokens = ids->ne[1], na1 = a->ne[1];
    prewarm_i8_experts_glu(wg, wu, wd);

    // Fast path for single-token MoE decode: batch all active experts into 2 NPU submits.
    if (n_tokens == 1 && na1 == 1 && n_ids >= 2 && n_ids <= 32) {
        const freerknpu_weight * pwg[32];
        const freerknpu_weight * pwu[32];
        const freerknpu_weight * pwd[32];
        float * outs[32];
        uint32_t cnt = 0;
        for (int64_t slot = 0; slot < n_ids; ++slot) {
            const int32_t e = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(ids->data) + slot * ids->nb[0]);
            char * dst_r = static_cast<char *>(op_d->data) + slot * op_d->nb[1];
            if (e < 0) {
                std::memset(dst_r, 0, size_t(n_out) * sizeof(float));
                continue;
            }
            if (e >= n_as) {
                return GGML_STATUS_FAILED;
            }
            pwg[cnt] = get_or_prepare_i8_expert(wg, e);
            pwu[cnt] = get_or_prepare_i8_expert(wu, e);
            pwd[cnt] = get_or_prepare_i8_expert(wd, e);
            if (!pwg[cnt] || !pwu[cnt] || !pwd[cnt]) {
                return GGML_STATUS_FAILED;
            }
            outs[cnt] = reinterpret_cast<float *>(dst_r);
            ++cnt;
        }
        if (cnt > 0) {
            const int rc = freerknpu_moe_ffn_glu_i8(
                dev, cnt, static_cast<const float *>(a->data), pwg, pwu, pwd, glu_op, outs);
            if (rc != 0) {
                GGML_LOG_ERROR("FreeRKNPU: batched moe ffn glu failed (%d)\n", rc);
                return GGML_STATUS_FAILED;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    std::vector<std::vector<std::pair<int64_t, int64_t>>> exp_rows(static_cast<size_t>(n_as));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t slot = 0; slot < n_ids; ++slot) {
            const int32_t e = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(ids->data) + t * ids->nb[1] + slot * ids->nb[0]);
            if (e < 0) {
                std::memset(static_cast<char *>(op_d->data) + slot * op_d->nb[1] + t * op_d->nb[2],
                            0, size_t(n_out) * sizeof(float));
                continue;
            }
            if (e >= n_as) {
                return GGML_STATUS_FAILED;
            }
            exp_rows[static_cast<size_t>(e)].emplace_back(slot, t);
        }
    }

    size_t total_rows = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        total_rows += exp_rows[static_cast<size_t>(e)].size();
    }
    if (total_rows == 0) {
        return GGML_STATUS_SUCCESS;
    }

    ctx->moe_in_buf.resize(total_rows * k_in);
    ctx->moe_out_buf.resize(total_rows * n_out);

    std::vector<uint32_t> m_list;
    std::vector<const float *> in_ptrs;
    std::vector<float *> out_ptrs;
    std::vector<const freerknpu_weight *> pwg_list, pwu_list, pwd_list;
    std::vector<std::pair<int64_t, size_t>> scatter_map;
    m_list.reserve(static_cast<size_t>(n_as));
    in_ptrs.reserve(static_cast<size_t>(n_as));
    out_ptrs.reserve(static_cast<size_t>(n_as));
    pwg_list.reserve(static_cast<size_t>(n_as));
    pwu_list.reserve(static_cast<size_t>(n_as));
    pwd_list.reserve(static_cast<size_t>(n_as));
    scatter_map.reserve(static_cast<size_t>(n_as));

    size_t row_off = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        const auto & rows = exp_rows[static_cast<size_t>(e)];
        if (rows.empty()) {
            continue;
        }
        const freerknpu_weight * pw_g = get_or_prepare_i8_expert(wg, static_cast<int32_t>(e));
        const freerknpu_weight * pw_u = get_or_prepare_i8_expert(wu, static_cast<int32_t>(e));
        const freerknpu_weight * pw_d = get_or_prepare_i8_expert(wd, static_cast<int32_t>(e));
        if (!pw_g || !pw_u || !pw_d) {
            return GGML_STATUS_FAILED;
        }
        for (size_t off = 0; off < rows.size(); ) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(128, rows.size() - off));
            float * in_dst = ctx->moe_in_buf.data() + row_off * k_in;
            float * out_dst = ctx->moe_out_buf.data() + row_off * n_out;
            for (uint32_t r = 0; r < cnt; ++r) {
                const int64_t slot = rows[off + r].first, t = rows[off + r].second;
                const char * src_r = static_cast<const char *>(a->data) + (slot % na1) * a->nb[1] + t * a->nb[2];
                std::memcpy(in_dst + size_t(r) * k_in, src_r, size_t(k_in) * sizeof(float));
            }
            m_list.push_back(cnt);
            in_ptrs.push_back(in_dst);
            out_ptrs.push_back(out_dst);
            pwg_list.push_back(pw_g);
            pwu_list.push_back(pw_u);
            pwd_list.push_back(pw_d);
            scatter_map.emplace_back(e, off);
            row_off += cnt;
            off += cnt;
        }
    }

    const int rc = freerknpu_moe_ffn_glu_batched_i8(
        dev, static_cast<uint32_t>(m_list.size()), m_list.data(), in_ptrs.data(),
        pwg_list.data(), pwu_list.data(), pwd_list.data(), glu_op, out_ptrs.data());
    if (rc != 0) {
        GGML_LOG_ERROR("FreeRKNPU: batched prefill moe ffn glu failed (%d)\n", rc);
        return GGML_STATUS_FAILED;
    }

    for (size_t ci = 0; ci < m_list.size(); ++ci) {
        const auto & rows = exp_rows[static_cast<size_t>(scatter_map[ci].first)];
        const size_t off = scatter_map[ci].second;
        const uint32_t cnt = m_list[ci];
        const float * out_src = out_ptrs[ci];
        for (uint32_t r = 0; r < cnt; ++r) {
            const int64_t slot = rows[off + r].first, t = rows[off + r].second;
            char * dst_r = static_cast<char *>(op_d->data) + slot * op_d->nb[1] + t * op_d->nb[2];
            std::memcpy(dst_r, out_src + size_t(r) * n_out, size_t(n_out) * sizeof(float));
        }
    }
    return GGML_STATUS_SUCCESS;
}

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

static bool is_norm_mul_pair(const ggml_tensor * rms, const ggml_tensor * mul) {
    return mul->op == GGML_OP_MUL && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
           mul->src[0] == rms && mul->src[1] &&
           mul->src[1]->ne[0] == rms->ne[0] && ggml_nrows(mul->src[1]) == 1 &&
           ggml_is_contiguous(mul->src[1]) &&
           freerknpu_supports_bin_f32(mul);
}

static ggml_status ggml_backend_freerknpu_exec_single(freerknpu_ctx * ctx, ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return GGML_STATUS_SUCCESS;
        case GGML_OP_GLU:
            return ggml_backend_freerknpu_compute_glu(op);
#if defined(__aarch64__) && defined(__ARM_NEON)
        case GGML_OP_RMS_NORM:
            return ggml_backend_freerknpu_compute_rms_norm(op, nullptr, op);
        case GGML_OP_MUL:
            return ggml_backend_freerknpu_compute_bin_f32<1>(op);
        case GGML_OP_ADD:
            return ggml_backend_freerknpu_compute_bin_f32<0>(op);
        case GGML_OP_SUB:
            return ggml_backend_freerknpu_compute_bin_f32<2>(op);
        case GGML_OP_DIV:
            return ggml_backend_freerknpu_compute_bin_f32<3>(op);
        case GGML_OP_SQR:
            return ggml_backend_freerknpu_compute_sqr_sqrt<false>(op);
        case GGML_OP_SQRT:
            return ggml_backend_freerknpu_compute_sqr_sqrt<true>(op);
        case GGML_OP_SUM_ROWS:
            return ggml_backend_freerknpu_compute_sum_rows_mean<false>(op);
        case GGML_OP_MEAN:
            return ggml_backend_freerknpu_compute_sum_rows_mean<true>(op);
        case GGML_OP_SCALE:
            return ggml_backend_freerknpu_compute_scale(op);
        case GGML_OP_UNARY:
            return ggml_backend_freerknpu_compute_unary(op);
        case GGML_OP_SSM_CONV:
            return ggml_backend_freerknpu_compute_ssm_conv(op);
        case GGML_OP_FILL:
            return ggml_backend_freerknpu_compute_fill(op);
        case GGML_OP_GET_ROWS:
            return ggml_backend_freerknpu_compute_get_rows(op);
        case GGML_OP_REPEAT:
            return ggml_backend_freerknpu_compute_repeat(op);
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return ggml_backend_freerknpu_compute_cpy(op);
        case GGML_OP_CONCAT:
            return ggml_backend_freerknpu_compute_concat(op);
        case GGML_OP_ROPE:
            return ggml_backend_freerknpu_compute_rope(ctx, op);
        case GGML_OP_SET_ROWS:
            return ggml_backend_freerknpu_compute_set_rows(op);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_backend_freerknpu_compute_flash_attn(ctx, op);
        case GGML_OP_L2_NORM:
            return ggml_backend_freerknpu_compute_l2_norm(op);
        case GGML_OP_GATED_DELTA_NET:
            return ggml_backend_freerknpu_compute_gdn(op);
#endif
        case GGML_OP_MUL_MAT:
            return ggml_backend_freerknpu_compute_mul_mat(ctx, op);
        case GGML_OP_MUL_MAT_ID:
            return ggml_backend_freerknpu_compute_mul_mat_id(ctx, op);
        default:
            GGML_LOG_ERROR("FreeRKNPU: unsupported op %s\n", ggml_op_name(op->op));
            return GGML_STATUS_FAILED;
    }
}

static bool is_view_or_empty(const ggml_tensor * t) {
    return ggml_is_empty(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
           t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE;
}

static bool is_deferrable_post_op(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_SCALE:
        case GGML_OP_RMS_NORM:
        case GGML_OP_ROPE:
        case GGML_OP_SET_ROWS:
        case GGML_OP_UNARY:
            return true;
        default:
            return false;
    }
}

static ggml_status ggml_backend_freerknpu_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<freerknpu_ctx *>(backend->context);
    static const bool prof_on = []() {
        const char * e = std::getenv("FREERKNPU_PROFILE");
        return e && std::strcmp(e, "1") == 0;
    }();
    using clk = std::chrono::steady_clock;
    struct prof_stat {
        double us = 0.0;
        int cnt = 0;
    };
    std::unordered_map<std::string, prof_stat> pmap;
    auto t_graph0 = prof_on ? clk::now() : clk::time_point{};
    auto rec_op = [&](const char * name, clk::time_point t0) {
        if (!prof_on) return;
        double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        auto & s = pmap[name];
        s.us += us;
        s.cnt += 1;
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * op = graph->nodes[i];
        if (is_view_or_empty(op)) {
            continue;
        }
        auto t0 = prof_on ? clk::now() : clk::time_point{};
#if defined(__aarch64__) && defined(__ARM_NEON)
        // Fuse GATED_DELTA_NET + CPY(new_state, state_dst) to write state directly in-place.
        if (op->op == GGML_OP_GATED_DELTA_NET) {
            int next_c = i + 1;
            while (next_c < graph->n_nodes && is_view_or_empty(graph->nodes[next_c])) {
                ++next_c;
            }
            float * s_out_ovr = nullptr;
            int skip_to = i;
            if (next_c < graph->n_nodes) {
                ggml_tensor * cpy = graph->nodes[next_c];
                const ggml_tensor * sv = op->src[2];
                const size_t out_bytes = size_t(sv->ne[0] * sv->ne[1] * sv->ne[2] * sv->ne[3]) * sizeof(float);
                const size_t st_bytes = size_t(sv->ne[0] * sv->ne[0] * sv->ne[1] * sv->ne[3]) * sizeof(float);
                const void * new_st_ptr = static_cast<const char *>(op->data) + out_bytes;
                if (cpy->op == GGML_OP_CPY && cpy->type == GGML_TYPE_F32 &&
                    cpy->src[0] && cpy->src[0]->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(cpy) && ggml_is_contiguous(cpy->src[0]) &&
                    cpy->src[0]->data == new_st_ptr && ggml_nbytes(cpy) == st_bytes &&
                    !tensor_used_after(graph, next_c, cpy->src[0])) {
                    bool st_only = true;
                    for (int k = i + 1; k < graph->n_nodes && st_only; ++k) {
                        const ggml_tensor * nd = graph->nodes[k];
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (nd->src[s] == op) {
                                if (nd->op != GGML_OP_VIEW) {
                                    st_only = false;
                                } else if (nd != cpy->src[0] &&
                                           ranges_overlap(nd->data, ggml_nbytes(nd), new_st_ptr, st_bytes)) {
                                    st_only = false;
                                }
                            }
                        }
                    }
                    if (st_only) {
                        s_out_ovr = static_cast<float *>(cpy->data);
                        skip_to = next_c;
                    }
                }
            }
            const ggml_status status = ggml_backend_freerknpu_compute_gdn(op, s_out_ovr);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            rec_op(s_out_ovr ? "GDN_FUSED" : "GDN", t0);
            i = skip_to;
            continue;
        }
        // Fuse RMS_NORM + 1D MUL(norm_w) [+ UNARY(SILU, z) + MUL(normed, silu_z)] into a single pass.
        if (op->op == GGML_OP_RMS_NORM && i + 1 < graph->n_nodes) {
            ggml_tensor * op1 = graph->nodes[i + 1];
            if (is_norm_mul_pair(op, op1) && !tensor_used_after(graph, i + 1, op)) {
                int j_silu = i + 2;
                while (j_silu < graph->n_nodes && is_view_or_empty(graph->nodes[j_silu])) {
                    ++j_silu;
                }
                int j_mul2 = j_silu + 1;
                while (j_mul2 < graph->n_nodes && is_view_or_empty(graph->nodes[j_mul2])) {
                    ++j_mul2;
                }
                if (j_mul2 < graph->n_nodes) {
                    ggml_tensor * op2 = graph->nodes[j_silu];
                    ggml_tensor * op3 = graph->nodes[j_mul2];
                    const ggml_tensor * gsrc = op2->src[0];
                    const bool src_ok =
                        !ranges_overlap(op3->data, ggml_nbytes(op3), op->src[0]->data, ggml_nbytes(op->src[0])) ||
                        (op3->data == op->src[0]->data && op3->nb[1] == op->src[0]->nb[1] &&
                         op3->nb[2] == op->src[0]->nb[2] && op3->nb[3] == op->src[0]->nb[3]);
                    const bool gate_ok = gsrc &&
                        (!ranges_overlap(op3->data, ggml_nbytes(op3), gsrc->data, ggml_nbytes(gsrc)) ||
                         (op3->data == gsrc->data && op3->nb[1] == gsrc->nb[1] &&
                          op3->nb[2] == gsrc->nb[2] && op3->nb[3] == gsrc->nb[3]));
                    if (op2->op == GGML_OP_UNARY && ggml_get_unary_op(op2) == GGML_UNARY_OP_SILU &&
                        gsrc && gsrc->type == GGML_TYPE_F32 && gsrc->nb[0] == sizeof(float) &&
                        ggml_are_same_shape(op1, gsrc) &&
                        op3->op == GGML_OP_MUL && freerknpu_supports_bin_f32(op3) &&
                        ggml_are_same_shape(op1, op3) &&
                        ((op3->src[0] == op1 && op3->src[1] == op2) || (op3->src[0] == op2 && op3->src[1] == op1)) &&
                        src_ok && gate_ok &&
                        !ranges_overlap(op3->data, ggml_nbytes(op3), op1->src[1]->data, ggml_nbytes(op1->src[1])) &&
                        !tensor_used_after(graph, j_mul2, op1) &&
                        !tensor_used_after(graph, j_mul2, op2)) {
                        const ggml_status status = ggml_backend_freerknpu_compute_rms_norm(
                            op, op1->src[1], op3, gsrc);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        rec_op("RMS_MUL_SILU", t0);
                        i = j_mul2;
                        continue;
                    }
                }
                const ggml_status status = ggml_backend_freerknpu_compute_rms_norm(op, op1->src[1], op1);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("RMS_MUL", t0);
                i += 1;
                continue;
            }
        }
        // Fuse CONCAT(conv_state[3,C], transpose(qkv[C,n_t])) + state CPY + SSM_CONV + optional SILU in token-major order.
        if (op->op == GGML_OP_CONCAT && ggml_get_op_params_i32(op, 0) == 0 &&
            op->type == GGML_TYPE_F32 && op->ne[3] == 1 &&
            op->src[0] && op->src[1] && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
            op->src[0]->ne[0] == 3 && ggml_is_contiguous(op->src[0]) &&
            op->src[1]->nb[1] == sizeof(float) && (op->src[1]->nb[0] % sizeof(float)) == 0) {
            const int64_t C = op->ne[1], n_t = op->src[1]->ne[0], n_s = op->ne[2];
            ggml_tensor * op_cpy = nullptr;
            ggml_tensor * op_conv = nullptr;
            ggml_tensor * inter[16];
            int n_inter = 0;
            int idx_conv = -1;
            bool ok = true;
            for (int j = i + 1; j < graph->n_nodes && j <= i + 24; ++j) {
                ggml_tensor * nd = graph->nodes[j];
                if (is_view_or_empty(nd)) {
                    continue;
                }
                if (!op_cpy && nd->op == GGML_OP_CPY && nd->type == GGML_TYPE_F32 &&
                    nd->src[0] && nd->src[0]->view_src == op && nd->src[0]->type == GGML_TYPE_F32 &&
                    nd->src[0]->ne[0] == 3 && nd->src[0]->ne[1] == C && nd->src[0]->ne[2] == n_s &&
                    nd->src[0]->data == static_cast<const char *>(op->data) + size_t(n_t) * sizeof(float) &&
                    nd->nb[0] == sizeof(float) && nd->ne[0] == 3 * C && nd->ne[1] == n_s && nd->ne[2] == 1 &&
                    !ranges_overlap(nd->data, ggml_nbytes(nd), op->src[1]->data, ggml_nbytes(op->src[1]))) {
                    op_cpy = nd;
                    continue;
                }
                if (nd->op == GGML_OP_SSM_CONV && nd->src[0] == op &&
                    nd->src[1] && nd->src[1]->type == GGML_TYPE_F32 &&
                    nd->src[1]->ne[0] == 4 && nd->src[1]->ne[1] == C &&
                    ggml_is_contiguous(nd->src[1]) &&
                    nd->type == GGML_TYPE_F32 && nd->nb[0] == sizeof(float) &&
                    nd->ne[0] == C && nd->ne[1] == n_t && nd->ne[2] == n_s) {
                    op_conv = nd;
                    idx_conv = j;
                    break;
                }
                // Intervening ops run after fused conv, so they may reuse op->src[0]/src[1] buffers
                // as long as they do not read op or conflict with op_cpy/op_dst.
                bool deps = false;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (nd->src[s] && (nd->src[s] == op || nd->src[s]->view_src == op ||
                                       (op_cpy && (nd->src[s] == op_cpy ||
                                                   ranges_overlap(nd->src[s]->data, ggml_nbytes(nd->src[s]),
                                                                  op_cpy->data, ggml_nbytes(op_cpy)))))) {
                        deps = true;
                    }
                }
                if (deps || n_inter >= 16 ||
                    (op_cpy && ranges_overlap(nd->data, ggml_nbytes(nd), op_cpy->data, ggml_nbytes(op_cpy)))) {
                    ok = false;
                    break;
                }
                inter[n_inter++] = nd;
            }
            bool cat_unused_after = !tensor_used_after(graph, idx_conv, op) &&
                                    (!op_cpy || !tensor_used_after(graph, idx_conv, op_cpy->src[0]));
            for (int k = idx_conv + 1; k < graph->n_nodes && cat_unused_after; ++k) {
                const ggml_tensor * nd = graph->nodes[k];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (nd->src[s] && nd->src[s]->view_src == op) {
                        cat_unused_after = false;
                        break;
                    }
                }
            }
            if (ok && op_conv && cat_unused_after) {
                ggml_tensor * op_dst = op_conv;
                bool apply_silu = false;
                int skip_to = idx_conv;
                if (idx_conv + 1 < graph->n_nodes) {
                    ggml_tensor * nxt = graph->nodes[idx_conv + 1];
                    if (nxt->op == GGML_OP_UNARY && ggml_get_unary_op(nxt) == GGML_UNARY_OP_SILU &&
                        (nxt->flags & GGML_TENSOR_FLAG_COMPUTE) && nxt->src[0] == op_conv &&
                        nxt->type == GGML_TYPE_F32 && nxt->nb[0] == sizeof(float) &&
                        ggml_are_same_shape(op_conv, nxt) && !tensor_used_after(graph, idx_conv + 1, op_conv)) {
                        op_dst = nxt;
                        apply_silu = true;
                        skip_to = idx_conv + 1;
                    }
                }
                if (!op_cpy || !ranges_overlap(op_dst->data, ggml_nbytes(op_dst), op_cpy->data, ggml_nbytes(op_cpy))) {
                    bool inter_ok = true;
                    for (int k = 0; k < n_inter && inter_ok; ++k) {
                        if (ranges_overlap(inter[k]->data, ggml_nbytes(inter[k]), op_dst->data, ggml_nbytes(op_dst))) {
                            inter_ok = false;
                            break;
                        }
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (inter[k]->src[s] &&
                                ranges_overlap(inter[k]->src[s]->data, ggml_nbytes(inter[k]->src[s]),
                                               op_dst->data, ggml_nbytes(op_dst))) {
                                inter_ok = false;
                                break;
                            }
                        }
                    }
                    if (inter_ok) {
                        const ggml_status status = ggml_backend_freerknpu_compute_fused_concat_ssm_conv(
                            ctx, op->src[0], op->src[1], op_cpy, op_conv->src[1], op_dst, apply_silu);
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                        rec_op(apply_silu ? "CAT_SSM_SILU" : "CAT_SSM", t0);
                        for (int k = 0; k < n_inter; ++k) {
                            auto ti0 = prof_on ? clk::now() : clk::time_point{};
                            const ggml_status st = ggml_backend_freerknpu_exec_single(ctx, inter[k]);
                            if (st != GGML_STATUS_SUCCESS) {
                                return st;
                            }
                            rec_op(ggml_op_name(inter[k]->op), ti0);
                        }
                        i = skip_to;
                        continue;
                    }
                }
            }
        }
        // Fuse SSM_CONV + UNARY(SILU) into a single pass.
        if (op->op == GGML_OP_SSM_CONV && i + 1 < graph->n_nodes) {
            ggml_tensor * op1 = graph->nodes[i + 1];
            if (op1->op == GGML_OP_UNARY && ggml_get_unary_op(op1) == GGML_UNARY_OP_SILU &&
                (op1->flags & GGML_TENSOR_FLAG_COMPUTE) && op1->src[0] == op &&
                op1->type == GGML_TYPE_F32 && op1->nb[0] == sizeof(float) &&
                ggml_are_same_shape(op, op1) && !tensor_used_after(graph, i + 1, op)) {
                const ggml_status status = ggml_backend_freerknpu_compute_ssm_conv(op, op1);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("SSM_SILU", t0);
                i += 1;
                continue;
            }
        }
#endif
        // Match fused MoE GLU FFN: mul_mat_id(w_g) + mul_mat_id(w_u) -> glu(gate, up) -> mul_mat_id(w_d).
        if (op->op == GGML_OP_MUL_MAT_ID && i + 3 < graph->n_nodes && can_batch_i8_mul_mat_id(op)) {
            ggml_tensor * op1 = graph->nodes[i + 1];
            ggml_tensor * op2 = graph->nodes[i + 2];
            ggml_tensor * op3 = graph->nodes[i + 3];
            if (op1->op == GGML_OP_MUL_MAT_ID && (op1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op2->op == GGML_OP_GLU && (op2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op3->op == GGML_OP_MUL_MAT_ID && (op3->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op1->src[1]->data == op->src[1]->data && ggml_are_same_shape(op1->src[1], op->src[1]) &&
                op1->src[2] == op->src[2] && op3->src[2] == op->src[2] &&
                op->src[0]->ne[1] == op1->src[0]->ne[1] && op->src[0]->ne[2] == op1->src[0]->ne[2] &&
                op->src[0]->ne[2] == op3->src[0]->ne[2] && op3->src[0]->ne[0] == op->src[0]->ne[1] &&
                freerknpu_supports_glu(op2) && op2->src[1] != nullptr &&
                ((op2->src[0] == op && op2->src[1] == op1) || (op2->src[0] == op1 && op2->src[1] == op)) &&
                op3->src[1] == op2 &&
                can_batch_i8_mul_mat_id(op1) && can_batch_i8_mul_mat_id(op3) &&
                !tensor_used_after(graph, i + 2, op) &&
                !tensor_used_after(graph, i + 2, op1) &&
                !tensor_used_after(graph, i + 3, op2)) {
                ggml_tensor * op_g = (op2->src[0] == op) ? op : op1;
                ggml_tensor * op_u = (op2->src[0] == op) ? op1 : op;
                const int glu_op = to_freerknpu_glu_op(ggml_get_glu_op(op2));
                const ggml_status status = ggml_backend_freerknpu_compute_moe_ffn_glu(ctx, op_g, op_u, op3, glu_op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("MOE_FFN_GLU", t0);
                i += 3;
                continue;
            }
        }
        if (op->op != GGML_OP_MUL_MAT) {
            const ggml_status status = ggml_backend_freerknpu_exec_single(ctx, op);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            rec_op(ggml_op_name(op->op), t0);
            continue;
        }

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
                const int glu_op = to_freerknpu_glu_op(ggml_get_glu_op(op2));
                const ggml_status status = ggml_backend_freerknpu_compute_ffn_glu(ctx, op_g, op_u, op3, glu_op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("FFN_GLU", t0);
                i += 3;
                continue;
            }
        }
        // Match Gemma-3n GEGLU FFN: up(w_u, x) + gate(w_g, x) -> gelu(gate) -> mul(up, gelu) -> down(w_d, mul).
        if (i + 4 < graph->n_nodes && can_batch_i8_mul_mat(op)) {
            ggml_tensor * op1 = graph->nodes[i + 1];
            ggml_tensor * op2 = graph->nodes[i + 2];
            ggml_tensor * op3 = graph->nodes[i + 3];
            ggml_tensor * op4 = graph->nodes[i + 4];
            if (op1->op == GGML_OP_MUL_MAT && (op1->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op2->op == GGML_OP_UNARY && ggml_get_unary_op(op2) == GGML_UNARY_OP_GELU &&
                (op2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op3->op == GGML_OP_MUL && (op3->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op4->op == GGML_OP_MUL_MAT && (op4->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                op1->src[1]->data == op->src[1]->data &&
                op1->src[1]->ne[0] == op->src[1]->ne[0] && op1->src[1]->ne[1] == op->src[1]->ne[1] &&
                op->src[0]->ne[1] == op1->src[0]->ne[1] &&
                (op2->src[0] == op || op2->src[0] == op1) &&
                op4->src[1] == op3 &&
                can_batch_i8_mul_mat(op1) && can_batch_i8_mul_mat(op4)) {
                ggml_tensor * op_g = (op2->src[0] == op) ? op : op1;
                ggml_tensor * op_u = (op2->src[0] == op) ? op1 : op;
                if (((op3->src[0] == op_u && op3->src[1] == op2) || (op3->src[0] == op2 && op3->src[1] == op_u)) &&
                    !tensor_used_after(graph, i + 2, op_g) &&
                    !tensor_used_after(graph, i + 3, op_u) &&
                    !tensor_used_after(graph, i + 3, op2) &&
                    !tensor_used_after(graph, i + 4, op3)) {
                    const ggml_status status = ggml_backend_freerknpu_compute_ffn_glu(
                        ctx, op_g, op_u, op4, FREERKNPU_GLU_GEGLU);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                    rec_op("FFN_GEGLU", t0);
                    i += 4;
                    continue;
                }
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
                const int glu_op = to_freerknpu_glu_op(ggml_get_glu_op(op1));
                const ggml_status status = ggml_backend_freerknpu_compute_ffn_glu_split(
                    ctx, op, op2, gate_row0, up_row0, n_ff, glu_op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("FFN_SPLIT", t0);
                i += 2;
                continue;
            }
        }
        // Group up to 4 MUL_MATs sharing the same input, deferring safe intervening post-ops (e.g. QKV bias/norm/RoPE).
        if (can_batch_i8_mul_mat(op, true)) {
            ggml_tensor * group[4] = { op };
            uint32_t count = 1;
            bool any_large = !use_inline_tiny_gemv(op->src[0], op->src[1]);
            int last_idx = i;
            ggml_tensor * deferred[24];
            uint32_t n_def = 0;
            uint32_t commit_def = 0;
            const ggml_tensor * x_in = op->src[1];
            for (int j = i + 1; j < graph->n_nodes && count < 4; ++j) {
                ggml_tensor * nxt = graph->nodes[j];
                if (is_view_or_empty(nxt)) {
                    continue;
                }
                if (nxt->op == GGML_OP_MUL_MAT &&
                    nxt->src[1]->data == x_in->data &&
                    nxt->src[1]->ne[0] == x_in->ne[0] && nxt->src[1]->ne[1] == x_in->ne[1] &&
                    can_batch_i8_mul_mat(nxt, true)) {
                    bool conflict = false;
                    for (uint32_t g = 0; g < count && !conflict; ++g) {
                        if (ranges_overlap(group[g]->data, ggml_nbytes(group[g]), nxt->data, ggml_nbytes(nxt))) {
                            conflict = true;
                        }
                    }
                    for (uint32_t d = 0; d < n_def && !conflict; ++d) {
                        const ggml_tensor * dt = deferred[d];
                        if (ranges_overlap(dt->data, ggml_nbytes(dt), nxt->data, ggml_nbytes(nxt))) {
                            conflict = true;
                        }
                        for (int s = 0; s < 3 && !conflict; ++s) {
                            if (dt->src[s] && ranges_overlap(dt->src[s]->data, ggml_nbytes(dt->src[s]),
                                                             nxt->data, ggml_nbytes(nxt))) {
                                conflict = true;
                            }
                        }
                    }
                    if (conflict) {
                        break;
                    }
                    group[count++] = nxt;
                    any_large |= !use_inline_tiny_gemv(nxt->src[0], nxt->src[1]);
                    last_idx = j;
                    commit_def = n_def;
                    continue;
                }
                if (is_deferrable_post_op(nxt) && n_def < 24 &&
                    !ranges_overlap(nxt->data, ggml_nbytes(nxt), x_in->data, ggml_nbytes(x_in))) {
                    deferred[n_def++] = nxt;
                    continue;
                }
                break;
            }
            if (count > 1 && any_large) {
                const ggml_status status = ggml_backend_freerknpu_compute_mul_mat_group(ctx, group, count);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                rec_op("MM_GROUP", t0);
                for (uint32_t d = 0; d < commit_def; ++d) {
                    auto td0 = prof_on ? clk::now() : clk::time_point{};
                    ggml_tensor * dop = deferred[d];
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (dop->op == GGML_OP_RMS_NORM && d + 1 < commit_def &&
                        is_norm_mul_pair(dop, deferred[d + 1]) &&
                        !tensor_used_after(graph, last_idx, dop)) {
                        bool used_in_def = false;
                        for (uint32_t u = d + 2; u < commit_def; ++u) {
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (deferred[u]->src[s] == dop) {
                                    used_in_def = true;
                                }
                            }
                        }
                        if (!used_in_def) {
                            const ggml_status st = ggml_backend_freerknpu_compute_rms_norm(
                                dop, deferred[d + 1]->src[1], deferred[d + 1]);
                            if (st != GGML_STATUS_SUCCESS) {
                                return st;
                            }
                            rec_op("RMS_MUL", td0);
                            ++d;
                            continue;
                        }
                    }
#endif
                    const ggml_status st = ggml_backend_freerknpu_exec_single(ctx, dop);
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    rec_op(ggml_op_name(dop->op), td0);
                }
                i = last_idx;
                continue;
            }
        }
        const ggml_status status = ggml_backend_freerknpu_compute_mul_mat(ctx, op);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        rec_op(use_inline_tiny_gemv(op->src[0], op->src[1]) ? "MM_TINY" : "MUL_MAT", t0);
    }
    if (prof_on) {
        double tot = std::chrono::duration<double, std::micro>(clk::now() - t_graph0).count();
        std::vector<std::pair<double, std::string>> rows;
        for (auto & kv : pmap) rows.emplace_back(kv.second.us, kv.first);
        std::sort(rows.rbegin(), rows.rend());
        std::fprintf(stderr, "[PROF] graph=%d nodes total=%.2f ms :", graph->n_nodes, tot / 1000.0);
        for (size_t r = 0; r < std::min<size_t>(10, rows.size()); ++r) {
            const auto & st = pmap[rows[r].second];
            std::fprintf(stderr, " %s=%d/%.2fms", rows[r].second.c_str(), st.cnt, st.us / 1000.0);
        }
        std::fprintf(stderr, "\n");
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
    auto * ctx = device ? new (std::nothrow) freerknpu_ctx { std::move(device), {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} } : nullptr;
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
        case GGML_OP_MUL_MAT_ID:
            return freerknpu_supports_mul_mat_id(op);
        case GGML_OP_GLU:
            return freerknpu_supports_glu(op);
#if defined(__aarch64__) && defined(__ARM_NEON)
        case GGML_OP_RMS_NORM:
            return freerknpu_supports_rms_norm(op);
        case GGML_OP_MUL:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_DIV:
            return freerknpu_supports_bin_f32(op);
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
            return freerknpu_supports_elem_f32(op);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return freerknpu_supports_sum_rows_mean(op);
        case GGML_OP_SCALE:
            return freerknpu_supports_scale(op);
        case GGML_OP_UNARY:
            return freerknpu_supports_unary(op);
        case GGML_OP_SSM_CONV:
            return freerknpu_supports_ssm_conv(op);
        case GGML_OP_FILL:
            return freerknpu_supports_fill(op);
        case GGML_OP_GET_ROWS:
            return freerknpu_supports_get_rows(op);
        case GGML_OP_REPEAT:
            return freerknpu_supports_repeat(op);
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return freerknpu_supports_cpy(op);
        case GGML_OP_CONCAT:
            return freerknpu_supports_concat(op);
        case GGML_OP_ROPE:
            return freerknpu_supports_rope(op);
        case GGML_OP_SET_ROWS:
            return freerknpu_supports_set_rows(op);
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
