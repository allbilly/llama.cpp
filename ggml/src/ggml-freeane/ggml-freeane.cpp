#include "ggml-freeane.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freeane.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_region.h>
#endif

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>
#if defined(__linux__) && defined(__aarch64__)
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <thread>
#include <system_error>
#endif

namespace {

std::shared_ptr<freeane_device> acquire_device() {
    static std::mutex mu;
    static std::weak_ptr<freeane_device> weak;
    std::lock_guard<std::mutex> lock(mu);
    if (auto sp = weak.lock()) {
        return sp;
    }
    auto * dev = freeane_open();
    if (!dev) {
        return nullptr;
    }
    std::shared_ptr<freeane_device> sp(dev, freeane_close);
    weak = sp;
    return sp;
}

struct freeane_buf_ctx {
    struct entry {
        freeane_weight * weight;
        uint32_t n, k;
        ggml_type type;
        std::vector<uint8_t> snapshot;
    };
    std::shared_ptr<freeane_device> dev;
    void * base;
    size_t size;
    bool owns_mem;
    bool read_only;
    std::mutex mu;
    std::unordered_map<const void *, entry> weights;

    ~freeane_buf_ctx() {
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
            const uintptr_t w_end = w_beg + it->second.n * ggml_row_size(it->second.type, it->second.k);
            if (!ptr || (w_beg < end && beg < w_end)) {
                freeane_weight_free(it->second.weight);
                it = weights.erase(it);
            } else {
                ++it;
            }
        }
    }
};

#if defined(__linux__) && defined(__aarch64__)
// Decode only. ANE computes the prefix, host workers compute disjoint
// output rows directly from the original contiguous F16 weights.
struct split_decode {
    std::mutex dispatch;
    uint64_t completed = 0;
    std::mutex mu;
    std::condition_variable ready, finished;
    std::vector<std::thread> threads;
    bool stop = false;
    std::atomic<unsigned> generation{0};
    std::atomic<bool> invalid{false};
    int pending = 0, n = 0, k = 0;
    const float * x = nullptr;
    const uint16_t * w = nullptr;
    float * y = nullptr;
    static int host_rows(int m, int n, int k) {
        if (m != 1 || (k != 576 && k != 1536) || n < 512) return 0;
        const char * mode = std::getenv("LLAMA_FREEANE_SPLIT");
        if (!mode) return 0;
        if (std::strcmp(mode, "auto")) return 0;
        const int percent = n <= 960 ? 70 : n > 4096 ? 40 : 50;
        return int(int64_t(n) * percent / 100 / 32 * 32);
    }

    void worker(int id) {
        unsigned seen = 0;
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            ready.wait(lock, [&] { return stop || seen != generation; });
            if (stop) return;
            seen = generation;
            lock.unlock();
            for (int i = id * n / 3; i < (id + 1) * n / 3; ++i) {
                const uint16_t * row = w + size_t(i) * k;
                float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
                for (int j = 0; j < k; j += 16) {
                    const auto lo = vreinterpretq_f16_u16(vld1q_u16(row + j));
                    const auto hi = vreinterpretq_f16_u16(vld1q_u16(row + j + 8));
                    a = vfmaq_f32(a, vcvt_f32_f16(vget_low_f16(lo)), vld1q_f32(x + j));
                    b = vfmaq_f32(b, vcvt_high_f32_f16(lo), vld1q_f32(x + j + 4));
                    c = vfmaq_f32(c, vcvt_f32_f16(vget_low_f16(hi)), vld1q_f32(x + j + 8));
                    d = vfmaq_f32(d, vcvt_high_f32_f16(hi), vld1q_f32(x + j + 12));
                }
                y[i] = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
                if (!std::isfinite(y[i])) invalid.store(true, std::memory_order_relaxed);
            }
            lock.lock();
            if (!--pending) finished.notify_one();
            lock.unlock();
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
            while (generation.load(std::memory_order_acquire) == seen &&
                   std::chrono::steady_clock::now() < until) {
                __asm__ volatile("yield");
            }
            lock.lock();
        }
    }
    ~split_decode() {
        { std::lock_guard<std::mutex> lock(mu); stop = true; }
        ready.notify_all();
        for (auto & t : threads) t.join();
    }
    bool run(const freeane_weight * plan, const float * input, float * output,
             const uint16_t * tail, int prefix, int rows, int cols) {
        std::lock_guard<std::mutex> serial(dispatch);
        try {
            while (threads.size() < 3) threads.emplace_back(&split_decode::worker, this, int(threads.size()));
        } catch (const std::system_error &) {
            return false;
        }
        std::unique_lock<std::mutex> lock(mu);
        n = rows; k = cols; x = input; y = output + prefix; w = tail;
        pending = 3;
        invalid = false;
        ++generation;
        lock.unlock();
        ready.notify_all();
        const bool ok = freeane_run(plan, 1, input, output);
        lock.lock();
        finished.wait(lock, [&] { return !pending; });
        if (!ok || invalid) return false;
        ++completed;
        return true;
    }
};
#endif

struct freeane_ctx {
    explicit freeane_ctx(std::shared_ptr<freeane_device> device) : dev(std::move(device)) {}
    std::shared_ptr<freeane_device> dev;
    std::mutex mu;
#if defined(__linux__) && defined(__aarch64__)
    split_decode split;
#endif
    // Combined weight plans for fused adjacent MUL_MAT nodes, keyed by the
    // member weight pointers. Model weights are static for an inference run.
    std::map<std::vector<std::pair<const void *, int>>, freeane_weight *> fused;
    std::vector<float> scratch;
    ~freeane_ctx() {
        for (auto & entry : fused) freeane_weight_free(entry.second);
    }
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
#elif defined(__APPLE__)
    mach_vm_address_t addr = reinterpret_cast<mach_vm_address_t>(base);
    const mach_vm_address_t end = addr + size;
    if (!size || end < addr) return false;
    while (addr < end) {
        mach_vm_size_t region = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        const kern_return_t status = mach_vm_region(mach_task_self(), &addr, &region,
            VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count, &object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        if (status != KERN_SUCCESS || !region ||
            (info.protection & VM_PROT_WRITE) || !(info.protection & VM_PROT_READ)) return false;
        addr += region;
    }
    return true;
#else
    GGML_UNUSED(base);
    GGML_UNUSED(size);
    return false;
#endif
}

static void ggml_backend_freeane_buffer_free(ggml_backend_buffer_t buf) {
    delete static_cast<freeane_buf_ctx *>(buf->context);
}

static void * ggml_backend_freeane_buffer_get_base(ggml_backend_buffer_t buf) {
    return static_cast<freeane_buf_ctx *>(buf->context)->base;
}

static void ggml_backend_freeane_buffer_memset_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, uint8_t value, size_t off, size_t len) {
    auto * ctx = static_cast<freeane_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memset(dst, value, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freeane_buffer_set_tensor(
        ggml_backend_buffer_t buf, ggml_tensor * t, const void * data, size_t off, size_t len) {
    auto * ctx = static_cast<freeane_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    void * dst = static_cast<char *>(t->data) + off;
    std::memcpy(dst, data, len);
    ctx->invalidate(dst, len);
}

static void ggml_backend_freeane_buffer_get_tensor(
        ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t len) {
    std::memcpy(data, static_cast<const char *>(t->data) + off, len);
}

static void ggml_backend_freeane_buffer_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto * ctx = static_cast<freeane_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    std::memset(ctx->base, value, ctx->size);
    ctx->invalidate();
}

static void ggml_backend_freeane_buffer_reset(ggml_backend_buffer_t buf) {
    auto * ctx = static_cast<freeane_buf_ctx *>(buf->context);
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->invalidate();
}

static const ggml_backend_buffer_i ggml_backend_freeane_buffer_i = {
    /* .free_buffer   = */ ggml_backend_freeane_buffer_free,
    /* .get_base      = */ ggml_backend_freeane_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ ggml_backend_freeane_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_freeane_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_freeane_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ ggml_backend_freeane_buffer_clear,
    /* .reset         = */ ggml_backend_freeane_buffer_reset,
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
    auto * ctx = new (std::nothrow) freeane_buf_ctx { std::move(dev), base, size, owns_mem, read_only, {}, {} };
    if (!ctx) {
        if (owns_mem) {
            ggml_aligned_free(base, size ? size : 1);
        }
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(buft, ggml_backend_freeane_buffer_i, ctx, size);
    if (!buf) {
        delete ctx;
    }
    return buf;
}

static const char * ggml_backend_freeane_buffer_type_get_name(ggml_backend_buffer_type_t) {
    return "FreeANE";
}

static ggml_backend_buffer_t ggml_backend_freeane_buffer_type_alloc_buffer(ggml_backend_buffer_type_t bt, size_t size) {
    return make_buffer(bt, nullptr, size, true);
}

static size_t ggml_backend_freeane_buffer_type_get_alignment(ggml_backend_buffer_type_t) {
    return TENSOR_ALIGNMENT;
}

static bool ggml_backend_freeane_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static ggml_backend_buffer_type_t ggml_backend_freeane_buffer_type();

freeane_weight * prepare_weight(freeane_device * dev, const ggml_tensor * w) {
    const int n = int(w->ne[1]), k = int(w->ne[0]);
    if (w->type == GGML_TYPE_F16) {
        return freeane_prepare(dev, n, k, static_cast<const uint16_t *>(w->data));
    }
    std::vector<ggml_fp16_t> fp16(size_t(n) * k);
    std::vector<float> row(k);
    auto convert = ggml_get_type_traits(w->type)->to_float;
    for (int i = 0; i < n; ++i) {
        convert(static_cast<const uint8_t *>(w->data) + i*w->nb[1], row.data(), k);
        ggml_fp32_to_fp16_row(row.data(), fp16.data() + i*k, k);
    }
    return freeane_prepare(dev, n, k, fp16.data());
}

using weight_ptr = std::unique_ptr<freeane_weight, decltype(&freeane_weight_free)>;

const freeane_weight * find_or_prepare_weight(freeane_buf_ctx * ctx, const ggml_tensor * w) {
    const auto * data = static_cast<const uint8_t *>(w->data);
    const size_t bytes = ggml_nbytes(w);
    if (auto it = ctx->weights.find(data); it != ctx->weights.end()) {
        const auto & cached = it->second;
        if (cached.type == w->type && cached.n == w->ne[1] && cached.k == w->ne[0] &&
                (ctx->read_only || std::memcmp(cached.snapshot.data(), data, bytes) == 0)) {
            return cached.weight;
        }
        freeane_weight_free(cached.weight);
        ctx->weights.erase(it);
    }
    weight_ptr pw(prepare_weight(ctx->dev.get(), w), freeane_weight_free);
    if (!pw) {
        return nullptr;
    }
    freeane_buf_ctx::entry entry { pw.get(), uint32_t(w->ne[1]), uint32_t(w->ne[0]), w->type, {} };
    if (!ctx->read_only) {
        entry.snapshot.assign(data, data + bytes);
    }
    ctx->weights.emplace(data, std::move(entry));
    return pw.release();
}

static bool freeane_supports_mul_mat(const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0) || ggml_get_src_scale(op, 1) ||
        ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    if (!w || !a || (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_Q8_0) || a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t m = a->ne[1], n = w->ne[1], k = w->ne[0];
    return m >= 1 && m <= 512 && n > 0 && n <= INT32_MAX && k > 0 && k <= INT32_MAX &&
           freeane_supported(int(n), int(k)) &&
           a->ne[0] == k && op->ne[0] == n && op->ne[1] == m &&
           ggml_is_matrix(w) && ggml_is_matrix(a) && ggml_is_matrix(op) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(a) && ggml_is_contiguous(op);
}

static ggml_status ggml_backend_freeane_compute_mul_mat(freeane_ctx * ctx, ggml_tensor * op) {
    if (!freeane_supports_mul_mat(op)) {
        GGML_LOG_ERROR("FreeANE: unsupported MUL_MAT configuration\n");
        return GGML_STATUS_FAILED;
    }
    freeane_device * dev = ctx->dev.get();
    const ggml_tensor * w = op->src[0], * a = op->src[1];
    for (const ggml_tensor * t : { w, a, static_cast<const ggml_tensor *>(op) }) {
        ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!t->data || (buf && !ggml_backend_buffer_is_host(buf))) {
            return GGML_STATUS_FAILED;
        }
    }
    const auto out = reinterpret_cast<uintptr_t>(op->data);
    for (const auto * src : { w, a }) {
        const auto start = reinterpret_cast<uintptr_t>(src->data);
        if (start < out ? out - start >= ggml_nbytes(src) : start - out >= ggml_nbytes(op)) {
            continue;
        }
        return GGML_STATUS_FAILED;
    }
    ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
    std::unique_lock<std::mutex> weight_lock;
    weight_ptr temporary(nullptr, freeane_weight_free);
    const freeane_weight * pw;
    try {
        if (buf && buf->buft == ggml_backend_freeane_buffer_type() &&
                ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            auto * c = static_cast<freeane_buf_ctx *>(buf->context);
            weight_lock = std::unique_lock<std::mutex>(c->mu);
#if defined(__linux__) && defined(__aarch64__)
            const int host = split_decode::host_rows(a->ne[1], w->ne[1], w->ne[0]);
            if (host && w->type == GGML_TYPE_F16 && ggml_is_contiguous(w)) {
                ggml_tensor prefix = *w;
                prefix.ne[1] -= host;
                pw = find_or_prepare_weight(c, &prefix);
                const auto * tail = static_cast<const uint16_t *>(w->data) + prefix.ne[1] * w->ne[0];
                return pw && ctx->split.run(pw, static_cast<const float *>(a->data), static_cast<float *>(op->data),
                                            tail, prefix.ne[1], host, w->ne[0]) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
#endif
            pw = find_or_prepare_weight(c, w);
        } else {
            temporary.reset(prepare_weight(dev, w));
            pw = temporary.get();
        }
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    if (!pw || !freeane_run(pw, int(a->ne[1]), static_cast<const float *>(a->data), static_cast<float *>(op->data))) {
        GGML_LOG_ERROR("FreeANE: matmul failed for %s\n", w->name);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

// One dispatch for MUL_MAT nodes that share the activation: their weights are
// concatenated along the output columns and the result is split back. Nodes
// between members are allowed as long as they do not produce the shared
// activation or a member weight; members are marked done. Returns the member
// count, or 0.
static int ggml_backend_freeane_try_fused(freeane_ctx * ctx, ggml_cgraph * graph, int index, std::vector<char> & done) {
    std::vector<ggml_tensor *> group { graph->nodes[index] };
    const ggml_tensor * first = group[0];
    if (first->op != GGML_OP_MUL_MAT || !freeane_supports_mul_mat(first) ||
            !ggml_is_contiguous(first->src[0]) || !ggml_get_type_traits(first->src[0]->type)->to_float) return 0;
    const ggml_tensor * a = first->src[1];
    std::vector<int> members { index };
    for (int j = index + 1; j < graph->n_nodes && group.size() < 8; ++j) {
        ggml_tensor * next = graph->nodes[j];
        bool protected_write = next->data == a->data;
        for (const ggml_tensor * g : group) protected_write = protected_write || next->data == g->src[0]->data;
        if (protected_write) break;
        if (done[j] || ggml_is_empty(next) || !(next->flags & GGML_TENSOR_FLAG_COMPUTE) || next->op != GGML_OP_MUL_MAT ||
                !freeane_supports_mul_mat(next) || next->src[1] != a ||
                !ggml_is_contiguous(next->src[0]) || !ggml_get_type_traits(next->src[0]->type)->to_float) continue;
        group.push_back(next);
        members.push_back(j);
    }
    if (group.size() < 2) return 0;
    const int k = int(a->ne[0]), m = int(a->ne[1]);
    int total = 0;
    for (const ggml_tensor * g : group) total += int(g->src[0]->ne[1]);
#if defined(__linux__) && defined(__aarch64__)
    // Large equal FFN halves already fill independent KernelDMA slices.
    // Keep the smaller shared-input projections fused and leave decode alone.
    if (m >= 512 && group.size() == 2 && k == 576 &&
            group[0]->src[0]->ne[1] == 1536 && group[1]->src[0]->ne[1] == 1536) {
        return 0;
    }
#endif
    if (!freeane_supported(total, k)) return 0;

#if defined(__linux__) && defined(__aarch64__)
    // Put the widest projection last so the CPU tail fits in one tensor.
    if (split_decode::host_rows(m, total, k)) {
        for (auto & g : group) {
            if (g->src[0]->ne[1] > group.back()->src[0]->ne[1]) std::swap(g, group.back());
        }
    }
#endif
    std::lock_guard<std::mutex> lock(ctx->mu);
    std::vector<std::pair<const void *, int>> key;
    for (const ggml_tensor * g : group) key.emplace_back(g->src[0]->data, int(g->src[0]->type));
    int host = 0;
#if defined(__linux__) && defined(__aarch64__)
    const ggml_tensor * last = group.back()->src[0];
    if (last->type == GGML_TYPE_F16) {
        host = std::min(split_decode::host_rows(m, total, k), int(last->ne[1]));
        if (host) key.emplace_back(nullptr, host);
    }
#endif
    freeane_weight * & plan = ctx->fused[key];
    if (!plan) {
        std::vector<uint16_t> combined(size_t(total) * k);
        std::vector<float> row(k);
        int offset = 0;
        for (const ggml_tensor * g : group) {
            const ggml_tensor * w = g->src[0];
            if (w->type == GGML_TYPE_F16) {
                for (int64_t c = 0; c < w->ne[1]; ++c)
                    std::memcpy(combined.data() + size_t(offset + c) * k,
                                static_cast<const char *>(w->data) + c * w->nb[1], size_t(k) * 2);
            } else {
                auto to_float = ggml_get_type_traits(w->type)->to_float;
                for (int64_t c = 0; c < w->ne[1]; ++c) {
                    to_float(static_cast<const char *>(w->data) + c * w->nb[1], row.data(), k);
                    ggml_fp32_to_fp16_row(row.data(), reinterpret_cast<ggml_fp16_t *>(combined.data() + size_t(offset + c) * k), k);
                }
            }
            offset += int(w->ne[1]);
        }
        plan = freeane_prepare(ctx->dev.get(), total - host, k, combined.data());
        if (!plan) { ctx->fused.erase(key); return 0; }
    }
    ctx->scratch.resize(size_t(m) * total);
#if defined(__linux__) && defined(__aarch64__)
    if (host) {
        const auto * tail = static_cast<const uint16_t *>(last->data) + (last->ne[1] - host) * k;
        if (!ctx->split.run(plan, static_cast<const float *>(a->data), ctx->scratch.data(), tail,
                            total - host, host, k)) return 0;
    } else
#endif
    if (!freeane_run(plan, m, static_cast<const float *>(a->data), ctx->scratch.data())) return 0;
    int offset = 0;
    for (ggml_tensor * g : group) {
        const int n = int(g->src[0]->ne[1]);
        for (int r = 0; r < m; ++r)
            std::memcpy(static_cast<float *>(g->data) + size_t(r) * n,
                        ctx->scratch.data() + size_t(r) * total + offset, size_t(n) * sizeof(float));
        offset += n;
    }
    for (int member : members) done[member] = 1;
    return int(group.size());
}

static ggml_status ggml_backend_freeane_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto * ctx = static_cast<freeane_ctx *>(backend->context);
    std::vector<char> done(graph->n_nodes, 0);
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * op = graph->nodes[i];
        if (done[i] || ggml_is_empty(op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        switch (op->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                continue;
            case GGML_OP_MUL_MAT: {
                if (ggml_backend_freeane_try_fused(ctx, graph, i, done)) {
                    break;
                }
                const ggml_status status = ggml_backend_freeane_compute_mul_mat(ctx, op);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                break;
            }
            default:
                GGML_LOG_ERROR("FreeANE: unsupported op %s\n", ggml_op_name(op->op));
                return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const char * ggml_backend_freeane_get_name(ggml_backend_t) {
    return "FreeANE";
}

static void ggml_backend_freeane_free(ggml_backend_t backend) {
    auto * ctx = static_cast<freeane_ctx *>(backend->context);
    GGML_LOG_INFO("FreeANE: %" PRIu64 " device submissions\n", freeane_submissions(ctx->dev.get()));
#if defined(__linux__) && defined(__aarch64__)
    if (ctx->split.completed) GGML_LOG_INFO("FreeANE: %" PRIu64 " split projections\n", ctx->split.completed);
#endif
    delete ctx;
    delete backend;
}

static const ggml_backend_i ggml_backend_freeane_i = {
    /* .get_name            = */ ggml_backend_freeane_get_name,
    /* .free                = */ ggml_backend_freeane_free,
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
    /* .graph_compute       = */ ggml_backend_freeane_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

static const char * ggml_backend_freeane_device_get_name(ggml_backend_dev_t) {
    return "FreeANE";
}

static const char * ggml_backend_freeane_device_get_description(ggml_backend_dev_t) {
    return "Apple Neural Engine";
}

static void ggml_backend_freeane_device_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_freeane_device_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_freeane_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_freeane_device_get_name(dev);
    props->description = ggml_backend_freeane_device_get_description(dev);
    props->type        = ggml_backend_freeane_device_get_type(dev);
    ggml_backend_freeane_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.buffer_from_host_ptr = true;
    props->caps.mmap_support         = true;
}

static ggml_backend_t ggml_backend_freeane_device_init_backend(ggml_backend_dev_t dev, const char *) {
    static ggml_guid guid = { 0x87, 0x39, 0x1c, 0x97, 0x4d, 0x23, 0x48, 0x20, 0x81, 0x6e, 0x6b, 0xec, 0x86, 0xa2, 0x70, 0x50 };
    auto device = acquire_device();
    auto * ctx = device ? new (std::nothrow) freeane_ctx(std::move(device)) : nullptr;
    if (!ctx) {
        return nullptr;
    }
    auto * backend = new (std::nothrow) ggml_backend { &guid, ggml_backend_freeane_i, dev, ctx };
    if (!backend) {
        delete ctx;
    }
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_freeane_device_get_buffer_type(ggml_backend_dev_t) {
    return ggml_backend_freeane_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_freeane_device_buffer_from_host_ptr(
        ggml_backend_dev_t, void * ptr, size_t size, size_t) {
    return make_buffer(ggml_backend_freeane_buffer_type(), ptr, size, false);
}

static bool ggml_backend_freeane_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_MUL_MAT:
            if (!freeane_supports_mul_mat(op)) {
                return false;
            }
#ifdef FREEANE_HAS_MATMUL_POLICY
            return freeane_prefers_matmul(int(op->ne[1]), int(op->ne[0]), int(op->src[0]->ne[0]));
#else
            return true;
#endif
        default:
            return false;
    }
}

static bool ggml_backend_freeane_device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_freeane_device_i = {
    /* .get_name             = */ ggml_backend_freeane_device_get_name,
    /* .get_description      = */ ggml_backend_freeane_device_get_description,
    /* .get_memory           = */ ggml_backend_freeane_device_get_memory,
    /* .get_type             = */ ggml_backend_freeane_device_get_type,
    /* .get_props            = */ ggml_backend_freeane_device_get_props,
    /* .init_backend         = */ ggml_backend_freeane_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_freeane_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_freeane_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_freeane_device_supports_op,
    /* .supports_buft        = */ ggml_backend_freeane_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_freeane_reg_get_name(ggml_backend_reg_t) {
    return "FreeANE";
}

static size_t ggml_backend_freeane_reg_get_device_count(ggml_backend_reg_t) {
    static const size_t count = acquire_device() ? 1 : 0;
    return count;
}

static ggml_backend_dev_t ggml_backend_freeane_reg_get_device(ggml_backend_reg_t, size_t index);

static ggml_backend_reg g_ggml_backend_freeane_reg = {
    GGML_BACKEND_API_VERSION,
    {
        /* .get_name         = */ ggml_backend_freeane_reg_get_name,
        /* .get_device_count = */ ggml_backend_freeane_reg_get_device_count,
        /* .get_device       = */ ggml_backend_freeane_reg_get_device,
        /* .get_proc_address = */ nullptr,
    },
    nullptr,
};

static ggml_backend_device g_ggml_backend_freeane_device = {
    ggml_backend_freeane_device_i,
    &g_ggml_backend_freeane_reg,
    nullptr,
};

static ggml_backend_dev_t ggml_backend_freeane_reg_get_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return &g_ggml_backend_freeane_device;
}

static ggml_backend_buffer_type_t ggml_backend_freeane_buffer_type() {
    static ggml_backend_buffer_type buft = {
        {
            /* .get_name         = */ ggml_backend_freeane_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_freeane_buffer_type_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ ggml_backend_freeane_buffer_type_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ ggml_backend_freeane_buffer_type_is_host,
        },
        &g_ggml_backend_freeane_device,
        nullptr,
    };
    return &buft;
}

} // namespace

ggml_backend_reg_t ggml_backend_freeane_reg(void) {
    return &g_ggml_backend_freeane_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_freeane_reg)
