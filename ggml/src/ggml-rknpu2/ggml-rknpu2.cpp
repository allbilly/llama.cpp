// Direct-DRM RK3588 NPU backend for ggml (INT8 W8A8 chained submissions).
// Reference: tinygrad ops_rockchip.py / npu_linear.py. Zero proprietary dependencies.

#include "ggml-rknpu2.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <arm_neon.h>
#include <dirent.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// --- RK3588 DRM UAPI (rknpu kernel driver) ---

struct __attribute__((packed)) rknpu_mem_create  { uint32_t handle, flags; uint64_t size, obj_addr, dma_addr, sram_size; int32_t iommu_domain_id; uint32_t core_mask; };
struct __attribute__((packed)) rknpu_mem_map     { uint32_t handle, reserved; uint64_t offset; };
struct __attribute__((packed)) rknpu_mem_destroy { uint32_t handle, reserved; uint64_t obj_addr; };
struct __attribute__((packed)) rknpu_mem_sync    { uint32_t flags, reserved; uint64_t obj_addr, offset, size; };
struct __attribute__((packed)) rknpu_task        { uint32_t flags, op_idx, enable_mask, int_mask, int_clear, int_status, regcfg_amount, regcfg_offset; uint64_t regcmd_addr; };
struct __attribute__((packed)) rknpu_subcore     { uint32_t task_start, task_number; };
struct __attribute__((packed)) rknpu_submit      {
    uint32_t flags, timeout, task_start, task_number, task_counter;
    int32_t  priority;
    uint64_t task_obj_addr;
    uint32_t iommu_domain_id, reserved;
    uint64_t task_base_addr;
    int64_t  hw_elapse_time;
    uint32_t core_mask;
    int32_t  fence_fd;
    rknpu_subcore subcore_task[5];
};
struct __attribute__((packed)) rknpu_action      { uint32_t flags, value; };

#define DRM_IOCTL_RKNPU_ACTION      _IOWR('d', 0x40, rknpu_action)
#define DRM_IOCTL_RKNPU_SUBMIT      _IOWR('d', 0x41, rknpu_submit)
#define DRM_IOCTL_RKNPU_MEM_CREATE  _IOWR('d', 0x42, rknpu_mem_create)
#define DRM_IOCTL_RKNPU_MEM_MAP     _IOWR('d', 0x43, rknpu_mem_map)
#define DRM_IOCTL_RKNPU_MEM_DESTROY _IOWR('d', 0x44, rknpu_mem_destroy)
#define DRM_IOCTL_RKNPU_MEM_SYNC    _IOWR('d', 0x45, rknpu_mem_sync)

constexpr uint32_t MEM_DEFAULT   = 1u | 2u | 1024u; // NON_CONTIGUOUS | CACHEABLE | LIMIT_IOVA
constexpr uint32_t MEM_KMAP      = 8u;
constexpr uint32_t SYNC_TO_DEV   = 1u;
constexpr uint32_t JOB_FLAGS     = 1u | 4u;         // PC | PINGPONG
constexpr uint32_t ACT_RESET     = 6u;
constexpr uint32_t ACT_SET_DOM   = 25u;
constexpr uint64_t DOMAIN_BUDGET = 3ULL << 30;
constexpr int      K_TILE        = 4096;

template <typename T> static inline T align_up(T v, T a) { return ((v + a - 1) / a) * a; }
static inline uint64_t rknpu_cmd(uint16_t t, uint16_t r, uint32_t v = 0) {
    return ((uint64_t) t << 48) | ((uint64_t) v << 16) | r;
}

static int padded_depth(int k) {
    switch (k) {
        case 576: case 768: case 896: case 1152: case 1280: case 2304: return k;
        default: return std::max(512, align_up(k, 512));
    }
}

// --- RK3588 INT8 Register Program (108 words + 4-word PC link tail = 112 words/task) ---

static const struct { uint16_t t, r; } kRegs[108] = {
    {0x201,0x1040},{0x201,0x1104},{0x201,0x1100},{0x201,0x100c},{0x1001,0x4004},
    {0x201,0x100c},{0x201,0x1010},{0x201,0x1014},{0x201,0x1020},{0x201,0x1024},{0x201,0x1028},{0x201,0x102c},
    {0x201,0x1030},{0x201,0x1034},{0x201,0x1038},{0x201,0x1040},{0x201,0x1044},{0x201,0x104c},{0x201,0x1050},
    {0x201,0x1054},{0x201,0x1058},{0x201,0x105c},{0x201,0x1060},{0x201,0x1064},{0x201,0x1068},{0x201,0x1070},
    {0x201,0x1074},{0x201,0x1078},{0x201,0x107c},{0x201,0x1080},{0x201,0x1084},{0x201,0x1088},{0x201,0x1100},
    {0x201,0x1104},{0x201,0x1110},{0x201,0x1140},{0x201,0x1144},{0x201,0x1148},{0x201,0x114c},{0x201,0x1150},
    {0x201,0x1154},{0x201,0x1158},{0x201,0x115c},{0x201,0x1160},{0x201,0x1164},{0x201,0x1168},{0x201,0x116c},
    {0x201,0x1170},{0x201,0x1174},{0x201,0x1178},{0x201,0x117c},{0x201,0x1180},{0x201,0x1184},
    {0x801,0x3010},{0x801,0x3014},{0x801,0x3018},{0x801,0x301c},{0x801,0x3030},
    {0x1001,0x400c},{0x1001,0x4010},{0x1001,0x4014},{0x1001,0x4020},{0x1001,0x4024},{0x1001,0x4030},
    {0x1001,0x4034},{0x1001,0x4038},{0x1001,0x403c},{0x1001,0x4040},{0x1001,0x4044},{0x1001,0x4048},
    {0x1001,0x404c},{0x1001,0x4050},{0x1001,0x4054},{0x1001,0x4058},{0x1001,0x405c},{0x1001,0x4060},
    {0x1001,0x4064},{0x1001,0x4068},{0x1001,0x406c},{0x1001,0x4070},{0x1001,0x4074},{0x1001,0x4078},
    {0x1001,0x407c},{0x1001,0x4080},{0x1001,0x4084},{0x1001,0x4088},{0x1001,0x4090},{0x1001,0x4094},
    {0x1001,0x4098},{0x1001,0x409c},{0x1001,0x40a0},{0x1001,0x40a4},{0x1001,0x40a8},{0x1001,0x40ac},
    {0x1001,0x40c0},{0x1001,0x40c4},{0x1001,0x4100},{0x1001,0x4104},{0x1001,0x4108},{0x1001,0x410c},
    {0x1001,0x4110},{0x1001,0x4114},{0x1001,0x4118},{0x1001,0x411c},{0x1001,0x4120},{0x1001,0x4124},
    {0x1001,0x4128},{0x1001,0x412c},
};

static inline bool pick_sdk_hw(int m, int k, int & h, int & w, int & db) {
    if (m < 8 || (m & 3) != 0 || (int64_t) m * k > 262144) return false;
    db = (m * k + 32767) / 32768;
    if (db < 1 || db > 8) return false;
    for (int cand_h : { 1, 2, 4, 8 }) {
        if (m % cand_h == 0) {
            int cand_w = m / cand_h;
            if (cand_w >= 8 && (int64_t) cand_w * k <= 131072 && ((cand_w * k) % 64) == 0) {
                h = cand_h; w = cand_w; return true;
            }
        }
    }
    return false;
}

// 2D (h, w) SDK native INT8 register program: 16-ch blocked lhs (k/16, m, 16) -> (n/4, m, 4) int32.
// Bit-exact with emit_int8_body and 14-64% faster on RK3588 silicon across m=16..128 prefill shapes.
static void emit_int8_sdk_body(uint64_t * out, int h, int w, int n, int k, uint64_t lhs, uint64_t rhs,
                               uint64_t dst, int db, bool data_reuse) {
    const int m = h * w;
    const int max_lines = (db * 32768) / (w * k);
    const int grains = 16 * std::min(h + 1, std::max(2, max_lines));
    const uint32_t cbuf0 = (uint32_t)(((12 - db) << 4) | db) | (data_reuse ? (1u << 12) : 0u);
    for (int i = 0; i < 108; ++i) {
        uint32_t v = 0;
        switch (kRegs[i].r) {
            case 0x4004: v = 0xe; break;
            case 0x100c: v = 1u << 29; break;
            case 0x1010: v = (uint32_t) grains; break;
            case 0x1014: v = 9; break;
            case 0x1020: case 0x1084: v = ((uint32_t) w << 16) | (uint32_t) h; break;
            case 0x1024: v = ((uint32_t)(k - 1) << 16) | (uint32_t) k; break;
            case 0x1028: v = (uint32_t) w; break;
            case 0x3010: case 0x4078: case 0x4084: v = 1; break;
            case 0x102c: v = (uint32_t) m; break;
            case 0x1030: v = (uint32_t) k * (uint32_t) n; break;
            case 0x1034: case 0x1088: v = (uint32_t) k; break;
            case 0x1038: v = 0x01010000u | (uint32_t) n; break;
            case 0x1040: v = cbuf0; break;
            case 0x1044: v = (uint32_t)((w * k) / 64); break;
            case 0x104c: v = 11; break;
            case 0x1050: case 0x1054: case 0x1058: case 0x105c: v = 1u << 16; break;
            case 0x1070: v = (uint32_t) lhs; break;
            case 0x1078: v = 0x000f000fu; break;
            case 0x107c: v = (uint32_t) w; break;
            case 0x1080: v = (uint32_t)(w * (h - 1)); break;
            case 0x1110: v = (uint32_t) rhs; break;
            case 0x3014: case 0x405c: v = ((uint32_t)(h - 1) << 16) | (uint32_t)(w - 1); break;
            case 0x3018: case 0x4058: v = (uint32_t)(n - 1); break;
            case 0x400c: v = 0x1e4; break;
            case 0x4010: v = 0x80000000u; break;
            case 0x4020: v = (uint32_t) dst; break;
            case 0x4024: v = (uint32_t)(m * 16); break;
            case 0x4030: v = (uint32_t)(w - 1); break;
            case 0x4034: v = (uint32_t)(h - 1); break;
            case 0x4038: v = 0; break;
            case 0x403c: v = ((uint32_t)(n - 1) << 16) | (uint32_t)(n - 1); break;
            case 0x4040: case 0x4060: v = 0x53; break;
            case 0x4050: v = 0x7fc; break;
            case 0x4070: v = 0x383; break;
            case 0x40c0: v = (uint32_t)(m * 128); break;
            default: break;
        }
        out[i] = rknpu_cmd(kRegs[i].t, kRegs[i].r, v);
    }
}

static void emit_int8_body(uint64_t * out, int m, int n, int k, uint64_t lhs, uint64_t rhs, uint64_t dst) {
    const int cap = 1 << (31 - __builtin_clz((unsigned)(131072 / k)));
    const int grp = (k + 511) / 512;
    int banks = std::max(0x1b, 177 - 15 * (grp - 1) - 15 * grp * ((m + 63) / 64 - 1));
    if (m == 1 && k == 4096 && (n >= 512 || n == 320 || n == 352)) banks = 0xb1;
    for (int i = 0; i < 108; ++i) {
        uint32_t v = 0;
        switch (kRegs[i].r) {
            case 0x4004: v = 0xe; break;
            case 0x100c: v = 1u << 29; break;
            case 0x1010: v = 16u * (uint32_t) std::min(m + 1, cap); break;
            case 0x1014: v = 9; break;
            case 0x1020: case 0x1084: v = (1u << 16) | (uint32_t) m; break;
            case 0x1024: v = ((uint32_t)(k - 1) << 16) | (uint32_t) k; break;
            case 0x1028: case 0x3010: case 0x4078: case 0x4084: v = 1; break;
            case 0x102c: v = (uint32_t) m; break;
            case 0x1030: v = (uint32_t) k * (uint32_t) n; break;
            case 0x1034: case 0x1088: v = (uint32_t) k; break;
            case 0x1038: v = 0x01010000u | (uint32_t) n; break;
            case 0x1040: v = (uint32_t) banks; break;
            case 0x1044: v = (uint32_t)((k + 63) / 64); break;
            case 0x104c: v = 11; break;
            case 0x1050: case 0x1054: case 0x1058: case 0x105c: v = 1u << 16; break;
            case 0x1070: v = (uint32_t) lhs; break;
            case 0x1078: v = 0x000f000fu; break;
            case 0x107c: v = (uint32_t)(k / 16); break;
            case 0x1110: v = (uint32_t) rhs; break;
            case 0x3014: case 0x405c: v = (uint32_t)(m - 1) << 16; break;
            case 0x3018: case 0x4058: v = (uint32_t)(n - 1); break;
            case 0x400c: v = 0x1e4; break;
            case 0x4010: v = 0x80000000u; break;
            case 0x4020: v = (uint32_t) dst; break;
            case 0x4024: v = 16; break;
            case 0x4034: v = (uint32_t)(m - 1); break;
            case 0x4038: v = ((uint32_t)(n / 4 - 1) << 16) | (uint32_t)(n / 4 - 1); break;
            case 0x403c: v = ((uint32_t)(n - 1) << 16) | (uint32_t)(n - 1); break;
            case 0x4040: case 0x4060: v = 0x53; break;
            case 0x4050: v = 0x7fc; break;
            case 0x4070: v = 0x383; break;
            case 0x40c0: v = 0x80; break;
            default: break;
        }
        out[i] = rknpu_cmd(kRegs[i].t, kRegs[i].r, v);
    }
}

// --- ARM64 EL0 Cache Maintenance & NEON Math Helpers ---

// --- Low-Latency Pinned-Core ARM64 WFE/SEV Spin-Pool (0.68 us wake) ---

struct SpinPool {
    static constexpr int MAX_THREADS = 4;
    struct alignas(64) Slot {
        std::atomic<uint32_t> go{0};
        std::atomic<uint32_t> done{0};
        std::atomic<uint32_t> asleep{0};
        int nw = 1;
        void (*fn)(void *, int, int) = nullptr;
        void * ctx = nullptr;
    };

    int n_threads = 1;
    std::atomic<bool> stop{false};
    Slot slots[MAX_THREADS];
    uint32_t gen[MAX_THREADS] = {};
    std::vector<std::thread> workers;

    SpinPool() {
        std::vector<int> cpus;
        cpu_set_t set; CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        // Prefer the highest CPU IDs (Cortex-A76 big cores 4..7 on RK3588).
        n_threads = std::max(1, std::min((int) cpus.size(), MAX_THREADS));
        if (n_threads <= 1) return;
        // Restrict caller thread to the big-core set so Linux never migrates single-threaded decode
        // onto a little Cortex-A55 core (saves ~1.5-5 ms/tok and removes scheduling jitter).
        if ((int) cpus.size() > n_threads) {
            cpu_set_t big; CPU_ZERO(&big);
            for (int k = 0; k < n_threads; ++k) CPU_SET(cpus[cpus.size() - 1 - (size_t) k], &big);
            sched_setaffinity(0, sizeof(big), &big);
        }
        workers.reserve(n_threads - 1);
        for (int w = 1; w < n_threads; ++w) {
            const int pin_cpu = cpus[cpus.size() - (size_t) w];
            workers.emplace_back([this, w, pin_cpu]() {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(pin_cpu, &cs);
                sched_setaffinity(0, sizeof(cs), &cs);
                uint32_t last = 0;
                Slot & sl = slots[w];
                for (;;) {
                    uint32_t cur = sl.go.load(std::memory_order_acquire);
                    if (cur == last) {
                        for (int spin = 0; spin < 256; ++spin) {
                            __asm__ volatile("yield" ::: "memory");
                            cur = sl.go.load(std::memory_order_acquire);
                            if (cur != last) break;
                        }
                        if (cur == last) {
                            sl.asleep.store(1, std::memory_order_seq_cst);
                            cur = sl.go.load(std::memory_order_seq_cst);
                            if (cur == last) {
                                syscall(SYS_futex, (uint32_t *) &sl.go, FUTEX_WAIT_PRIVATE, last, nullptr, nullptr, 0);
                                cur = sl.go.load(std::memory_order_acquire);
                            }
                            sl.asleep.store(0, std::memory_order_relaxed);
                            if (cur == last) continue;
                        }
                    }
                    last = cur;
                    if (stop.load(std::memory_order_acquire)) break;
                    sl.fn(sl.ctx, w, sl.nw);
                    sl.done.store(cur, std::memory_order_release);
                    __asm__ volatile("sev" ::: "memory");
                }
            });
        }
    }

    ~SpinPool() {
        if (workers.empty()) return;
        stop.store(true, std::memory_order_release);
        for (int w = 1; w < n_threads; ++w) {
            uint32_t g = ++gen[w];
            slots[w].go.store(g, std::memory_order_seq_cst);
            __asm__ volatile("sev" ::: "memory");
            if (slots[w].asleep.load(std::memory_order_seq_cst)) {
                syscall(SYS_futex, (uint32_t *) &slots[w].go, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            }
        }
        for (auto & t : workers) if (t.joinable()) t.join();
    }

    template <typename Fn>
    inline void run(int nw, Fn && body) {
        nw = std::max(1, std::min(nw, n_threads));
        if (nw <= 1) { body(0, 1); return; }
        auto thunk = [](void * p, int tid, int n) { (*static_cast<Fn *>(p))(tid, n); };
        for (int w = 1; w < nw; ++w) {
            Slot & sl = slots[w];
            sl.fn = thunk; sl.ctx = &body; sl.nw = nw;
            uint32_t g = ++gen[w];
            sl.go.store(g, std::memory_order_seq_cst);
            if (sl.asleep.load(std::memory_order_seq_cst)) {
                syscall(SYS_futex, (uint32_t *) &sl.go, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            }
        }
        __asm__ volatile("sev" ::: "memory");
        body(0, nw);
        for (int w = 1; w < nw; ++w) {
            const uint32_t want = gen[w];
            Slot & sl = slots[w];
            while (sl.done.load(std::memory_order_acquire) != want) {
                __asm__ volatile("wfe" ::: "memory");
            }
        }
    }
};

static SpinPool & rknpu_pool() {
    static SpinPool pool;
    return pool;
}

static int rknpu_nthreads() {
    return rknpu_pool().n_threads;
}

template <bool Inval> static inline void cache_range_nodsb(const void * ptr, size_t bytes) {
    for (uintptr_t p = (uintptr_t) ptr & ~(uintptr_t) 63, e = (uintptr_t) ptr + bytes; p < e; p += 64) {
        if constexpr (Inval) __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
        else                 __asm__ volatile("dc cvac, %0"  :: "r"(p) : "memory");
    }
}

template <bool Inval> static inline void cache_range(const void * ptr, size_t bytes) {
    cache_range_nodsb<Inval>(ptr, bytes);
    __asm__ volatile("dsb sy" ::: "memory");
}

template <bool Inval> static void cache_parallel(const void * ptr, size_t bytes, int nthr) {
    const size_t thr = Inval ? 262144u : 131072u;
    if (bytes >= thr && nthr > 1) {
        const size_t lines = (bytes + 63) / 64;
        rknpu_pool().run(nthr, [&](int t, int nw) {
            size_t l0 = lines * (size_t) t / (size_t) nw, l1 = lines * (size_t)(t + 1) / (size_t) nw;
            if (l1 > l0) cache_range<Inval>((const uint8_t *) ptr + l0 * 64, (l1 - l0) * 64);
        });
    } else {
        cache_range<Inval>(ptr, bytes);
    }
}

static inline float row_amax_neon(const float * xr, int n) {
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a0 = vabsq_f32(vld1q_f32(xr + i)), a1 = vabsq_f32(vld1q_f32(xr + i + 4));
        vmax0 = vmaxq_f32(vmax0, vbslq_f32(vmvnq_u32(vceqq_f32(a0, a0)), zero, a0));
        vmax1 = vmaxq_f32(vmax1, vbslq_f32(vmvnq_u32(vceqq_f32(a1, a1)), zero, a1));
    }
    vmax0 = vmaxq_f32(vmax0, vmax1);
    for (; i + 4 <= n; i += 4) {
        float32x4_t a = vabsq_f32(vld1q_f32(xr + i));
        vmax0 = vmaxq_f32(vmax0, vbslq_f32(vmvnq_u32(vceqq_f32(a, a)), zero, a));
    }
    float best = vmaxvq_f32(vmax0);
    for (; i < n; ++i) { float a = std::fabs(xr[i]); if (a > best) best = a; }
    return best;
}

static inline int8x16_t pack_s32x16_to_s8x16(int32x4_t q0, int32x4_t q1, int32x4_t q2, int32x4_t q3) {
    int16x8_t lo = vqmovn_high_s32(vqmovn_s32(q0), q1);
    int16x8_t hi = vqmovn_high_s32(vqmovn_s32(q2), q3);
    int8x16_t b  = vqmovn_high_s16(vqmovn_s16(lo), hi);
    return vmaxq_s8(b, vdupq_n_s8(-127));
}

static inline void qz_slice_neon(const float * xr, int len, int pad, float inv, int8_t * dst) {
    const float32x4_t vinv = vdupq_n_f32(inv);
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        vst1q_s8(dst + i, pack_s32x16_to_s8x16(
            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + i +  0), vinv)),
            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + i +  4), vinv)),
            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + i +  8), vinv)),
            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + i + 12), vinv))));
    }
    for (; i < len; ++i) dst[i] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyintf(xr[i] * inv)));
    if (pad > len) memset(dst + len, 0, (size_t)(pad - len));
}

static inline float32x4_t fast_rcp_f32x4(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    return vmulq_f32(r, vrecpsq_f32(d, r));
}

// Fast branch-free 2^x on [-125, 125] via degree-6 minimax polynomial + integer exponent add.
static inline float32x4_t fast_exp2_f32x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(125.0f)), vdupq_n_f32(-125.0f));
    int32x4_t q = vcvtnq_s32_f32(x);
    float32x4_t s = vsubq_f32(x, vcvtq_f32_s32(q));
    float32x4_t y = vfmaq_f32(vdupq_n_f32(0.0013392627006396651f), s, vdupq_n_f32(0.00015359208919107914f));
    y = vfmaq_f32(vdupq_n_f32(0.009618384763598442f), s, y);
    y = vfmaq_f32(vdupq_n_f32(0.055503472685813904f), s, y);
    y = vfmaq_f32(vdupq_n_f32(0.24022644758224487f),  s, y);
    y = vfmaq_f32(vdupq_n_f32(0.6931471824645996f),   s, y);
    y = vfmaq_f32(vdupq_n_f32(1.0f),                  s, y);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(q, 23)));
}

static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    return fast_exp2_f32x4(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
}

static inline float32x4_t silu_mul_f32x4(float32x4_t g, float32x4_t u) {
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), fast_exp2_f32x4(vmulq_f32(g, vdupq_n_f32(-1.4426950408889634f))));
    return vmulq_f32(vmulq_f32(g, fast_rcp_f32x4(d)), u);
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// 8-wide FP16 sigmoid(g) * (g * u): 2.2x fewer NEON ops, keeps g/u/product in FP32 (zero overflow).
static inline void silu_mul_f32x8(float32x4_t g0, float32x4_t u0, float32x4_t g1, float32x4_t u1,
                                  float32x4_t & out0, float32x4_t & out1) {
    float16x8_t gh = vcombine_f16(vcvt_f16_f32(g0), vcvt_f16_f32(g1));
    float16x8_t x  = vmaxq_f16(vminq_f16(vmulq_f16(gh, vdupq_n_f16((float16_t)-1.442695f)),
                                         vdupq_n_f16((float16_t) 13.0f)), vdupq_n_f16((float16_t)-13.0f));
    int16x8_t   q  = vcvtnq_s16_f16(x);
    float16x8_t s  = vsubq_f16(x, vcvtq_f16_s16(q));
    float16x8_t y  = vfmaq_f16(vdupq_n_f16((float16_t)0.240226f), s, vdupq_n_f16((float16_t)0.055503f));
    y = vfmaq_f16(vdupq_n_f16((float16_t)0.693147f), s, y);
    y = vfmaq_f16(vdupq_n_f16((float16_t)1.0f),      s, y);
    float16x8_t e  = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(y), vshlq_n_s16(q, 10)));
    float16x8_t d  = vaddq_f16(vdupq_n_f16((float16_t)1.0f), e);
    float16x8_t r  = vrecpeq_f16(d);
    r = vmulq_f16(r, vrecpsq_f16(d, r));
    r = vbslq_f16(vcgtq_f16(gh, vdupq_n_f16((float16_t)-10.0f)), r, vdupq_n_f16((float16_t)0.0f));
    out0 = vmulq_f32(vmulq_f32(g0, u0), vcvt_f32_f16(vget_low_f16(r)));
    out1 = vmulq_f32(vmulq_f32(g1, u1), vcvt_f32_f16(vget_high_f16(r)));
}
#endif

// 2-pass multiply-only NEON RMSNorm + INT8 quantize (zero vdivq_f32).
static inline float qz_row_norm_neon(const float * xr, const float * w, float eps, int K,
                                     const std::vector<struct KTile> & ktiles, const std::vector<size_t> & a_off,
                                     int8_t * a_base, int r);

template <bool HasBias, bool HasRes>
static inline void dequant_neon_impl(const int32_t * const * srcs, int nk, const float * sa_k, const float * ws,
                                     const float * bias, const float * res, float * dst, int n) {
    int j = 0;
    if (nk == 1) {
        const int32_t * s0 = srcs[0];
        const float32x4_t vsa = vdupq_n_f32(sa_k[0]);
        for (; j + 16 <= n; j += 16) {
            auto step = [&](int o) {
                float32x4_t v = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j + o)), vsa), vld1q_f32(ws + j + o));
                if constexpr (HasBias) v = vaddq_f32(v, vld1q_f32(bias + j + o));
                if constexpr (HasRes)  v = vaddq_f32(v, vld1q_f32(res  + j + o));
                vst1q_f32(dst + j + o, v);
            };
            step(0); step(4); step(8); step(12);
        }
        for (; j + 4 <= n; j += 4) {
            float32x4_t v = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j)), vsa), vld1q_f32(ws + j));
            if constexpr (HasBias) v = vaddq_f32(v, vld1q_f32(bias + j));
            if constexpr (HasRes)  v = vaddq_f32(v, vld1q_f32(res  + j));
            vst1q_f32(dst + j, v);
        }
    } else if (nk == 3) {
        const int32_t * s0 = srcs[0], * s1 = srcs[1], * s2 = srcs[2];
        const float32x4_t va0 = vdupq_n_f32(sa_k[0]), va1 = vdupq_n_f32(sa_k[1]), va2 = vdupq_n_f32(sa_k[2]);
        for (; j + 8 <= n; j += 8) {
            float32x4_t a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j)),     va0),
                                                 vcvtq_f32_s32(vld1q_s32(s1 + j)),     va1),
                                       vcvtq_f32_s32(vld1q_s32(s2 + j)),     va2);
            float32x4_t a1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j + 4)), va0),
                                                 vcvtq_f32_s32(vld1q_s32(s1 + j + 4)), va1),
                                       vcvtq_f32_s32(vld1q_s32(s2 + j + 4)), va2);
            a0 = vmulq_f32(a0, vld1q_f32(ws + j));
            a1 = vmulq_f32(a1, vld1q_f32(ws + j + 4));
            if constexpr (HasBias) { a0 = vaddq_f32(a0, vld1q_f32(bias + j)); a1 = vaddq_f32(a1, vld1q_f32(bias + j + 4)); }
            if constexpr (HasRes)  { a0 = vaddq_f32(a0, vld1q_f32(res  + j)); a1 = vaddq_f32(a1, vld1q_f32(res  + j + 4)); }
            vst1q_f32(dst + j, a0); vst1q_f32(dst + j + 4, a1);
        }
        for (; j + 4 <= n; j += 4) {
            float32x4_t a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + j)), va0),
                                                 vcvtq_f32_s32(vld1q_s32(s1 + j)), va1),
                                       vcvtq_f32_s32(vld1q_s32(s2 + j)), va2);
            a0 = vmulq_f32(a0, vld1q_f32(ws + j));
            if constexpr (HasBias) a0 = vaddq_f32(a0, vld1q_f32(bias + j));
            if constexpr (HasRes)  a0 = vaddq_f32(a0, vld1q_f32(res  + j));
            vst1q_f32(dst + j, a0);
        }
    } else {
        float32x4_t vsa[16];
        for (int k = 0; k < nk; ++k) vsa[k] = vdupq_n_f32(sa_k[k]);
        for (; j + 4 <= n; j += 4) {
            float32x4_t acc = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] + j)), vsa[0]);
            for (int k = 1; k < nk; ++k) acc = vfmaq_f32(acc, vcvtq_f32_s32(vld1q_s32(srcs[k] + j)), vsa[k]);
            float32x4_t v = vmulq_f32(acc, vld1q_f32(ws + j));
            if constexpr (HasBias) v = vaddq_f32(v, vld1q_f32(bias + j));
            if constexpr (HasRes)  v = vaddq_f32(v, vld1q_f32(res  + j));
            vst1q_f32(dst + j, v);
        }
    }
    for (; j < n; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < nk; ++k) acc += (float) srcs[k][j] * sa_k[k];
        float v = acc * ws[j];
        if constexpr (HasBias) v += bias[j];
        if constexpr (HasRes)  v += res[j];
        dst[j] = v;
    }
}

static inline void dequant_neon(const int32_t * const * srcs, int nk, const float * sa_k, const float * ws,
                                const float * bias, const float * res, float * dst, int n) {
    if (bias) {
        if (res) dequant_neon_impl<true,  true >(srcs, nk, sa_k, ws, bias, res, dst, n);
        else     dequant_neon_impl<true,  false>(srcs, nk, sa_k, ws, bias, res, dst, n);
    } else {
        if (res) dequant_neon_impl<false, true >(srcs, nk, sa_k, ws, bias, res, dst, n);
        else     dequant_neon_impl<false, false>(srcs, nk, sa_k, ws, bias, res, dst, n);
    }
}

// --- DRM State, Packed Weight Cache & Chained Plan Cache ---

struct RknpuBuf   { void * ptr = nullptr; uint64_t dma = 0, obj = 0, size = 0; uint32_t handle = 0; int domain = 0; };
struct KTile      { int k_off, k_len, k_pad; uint64_t w_off; };
struct PartSlice  { int col_off, width; size_t c_off; };
struct ItemLayout { int N, n_ktiles, max_m, n_rtiles; std::vector<std::vector<PartSlice>> slices; };
struct PackedWeight { int K = 0, N = 0, N_pad = 0, domain = 0, split_hint = 0; RknpuBuf buf; std::vector<KTile> ktiles; std::vector<float> scales; };
struct ChainedPlan  { RknpuBuf cmd, task; rknpu_submit submit = {}; int domain = 0; bool sdk = false; size_t a_sync = 0, c_sync = 0; std::vector<size_t> a_off; std::vector<ItemLayout> items; };

static inline float qz_row_norm_neon(const float * xr, const float * w, float eps, int K,
                                     const std::vector<KTile> & ktiles, const std::vector<size_t> & a_off,
                                     int8_t * a_base, int r) {
    float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        float32x4_t x0 = vld1q_f32(xr + i),     x1 = vld1q_f32(xr + i + 4);
        float32x4_t w0 = vld1q_f32(w  + i),     w1 = vld1q_f32(w  + i + 4);
        vsum0 = vfmaq_f32(vsum0, x0, x0);       vsum1 = vfmaq_f32(vsum1, x1, x1);
        float32x4_t a0 = vabsq_f32(vmulq_f32(x0, w0)), a1 = vabsq_f32(vmulq_f32(x1, w1));
        a0 = vbslq_f32(vmvnq_u32(vceqq_f32(a0, a0)), zero, a0);
        a1 = vbslq_f32(vmvnq_u32(vceqq_f32(a1, a1)), zero, a1);
        vmax0 = vmaxq_f32(vmax0, a0);           vmax1 = vmaxq_f32(vmax1, a1);
    }
    float sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    float largest_xw = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; i < K; ++i) {
        float x = xr[i]; sum += x * x;
        float a = std::fabs(x * w[i]); if (a > largest_xw) largest_xw = a;
    }
    const float inv_r = 1.0f / std::sqrt(sum / (float) K + eps);
    const float sc = std::max((largest_xw * inv_r) / 127.0f, 1e-8f);
    const float eff = inv_r / sc;
    const float32x4_t veff = vdupq_n_f32(eff);
    for (size_t ki = 0; ki < ktiles.size(); ++ki) {
        const auto & kt = ktiles[ki];
        const float * xk = xr + kt.k_off, * wk = w + kt.k_off;
        int8_t * dst = a_base + a_off[ki] + (size_t) r * kt.k_pad;
        int j = 0;
        for (; j + 16 <= kt.k_len; j += 16) {
            vst1q_s8(dst + j, pack_s32x16_to_s8x16(
                vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk + j +  0), vld1q_f32(wk + j +  0)), veff)),
                vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk + j +  4), vld1q_f32(wk + j +  4)), veff)),
                vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk + j +  8), vld1q_f32(wk + j +  8)), veff)),
                vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk + j + 12), vld1q_f32(wk + j + 12)), veff))));
        }
        for (; j < kt.k_len; ++j) dst[j] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyintf((xk[j] * wk[j]) * eff)));
        if (kt.k_pad > kt.k_len) memset(dst + kt.k_len, 0, (size_t)(kt.k_pad - kt.k_len));
    }
    return sc;
}

static inline bool is_pure_view_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * strip_views(const ggml_tensor * t) {
    while (t && is_pure_view_op(t->op) && t->view_src) t = t->view_src;
    return t;
}

struct WeightPart {
    const void * data; int K, N, type; size_t row_bytes;
    bool operator==(const WeightPart & o) const { return data == o.data && K == o.K && N == o.N && type == o.type; }
};
struct WeightKey {
    std::vector<WeightPart> parts;
    int split_hint = 0;
    bool operator==(const WeightKey & o) const { return split_hint == o.split_hint && parts == o.parts; }
};
struct WeightKeyHash {
    size_t operator()(const WeightKey & k) const {
        size_t h = (size_t) k.split_hint * 1315423911u;
        for (const auto & p : k.parts) {
            h ^= std::hash<const void *>()(p.data) ^ ((size_t) p.K * 2654435761u) ^ ((size_t) p.N << 13) ^ ((size_t) p.type << 27);
            h = (h << 5) | (h >> 59);
        }
        return h;
    }
};
struct PlanKey {
    int m, domain; std::vector<const PackedWeight *> w;
    bool operator==(const PlanKey & o) const { return m == o.m && domain == o.domain && w == o.w; }
};
struct PlanKeyHash {
    size_t operator()(const PlanKey & k) const {
        size_t h = (size_t) k.m * 31u ^ (size_t) k.domain;
        for (const auto * p : k.w) h ^= std::hash<const void *>()(p) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

static std::string find_drm_path() {
    if (DIR * dir = opendir("/sys/class/drm")) {
        while (struct dirent * e = readdir(dir)) {
            if (strncmp(e->d_name, "card", 4) != 0 || strchr(e->d_name, '-')) continue;
            char tgt[256];
            ssize_t n = readlink((std::string("/sys/class/drm/") + e->d_name + "/device/driver").c_str(), tgt, sizeof(tgt) - 1);
            if (n > 0) {
                tgt[n] = '\0';
                if (strstr(tgt, "RKNPU") || strstr(tgt, "rknpu")) {
                    std::string dev = std::string("/dev/dri/") + e->d_name;
                    closedir(dir);
                    return dev;
                }
            }
        }
        closedir(dir);
    }
    return {};
}

struct RknpuState {
    int        fd = -1, lock_fd = -1;
    bool       poisoned = false;
    std::mutex mu;
    uint64_t   domain_used[16] = {};
    RknpuBuf   scratch_a[16], scratch_c[16];
    std::unordered_map<WeightKey, std::unique_ptr<PackedWeight>, WeightKeyHash> weights;
    std::unordered_map<PlanKey,   std::unique_ptr<ChainedPlan>,  PlanKeyHash>   plans;
    // Cached RoPE cos/sin table (shared across all layers and Q/K projections)
    int   rope_ndims = 0;
    float rope_fbase = 0.0f, rope_fscale = 0.0f, rope_afac = 0.0f;
    std::vector<float> rope_cos, rope_sin;
    std::vector<float> rope_ff_vals;
    // O(N) per-graph last-use table (generation-tagged, zero per-call allocs)
    struct LastUseEntry { const ggml_tensor * ptr = nullptr; int idx = -1; uint32_t gen = 0; };
    std::vector<LastUseEntry> last_use_tbl;
    uint32_t last_use_gen = 0;

    void build_last_use(const ggml_cgraph * cg) {
        size_t need = 64;
        while (need < (size_t) cg->n_nodes * 4) need <<= 1;
        if (last_use_tbl.size() < need) last_use_tbl.assign(need, {});
        if (++last_use_gen == 0) { last_use_tbl.assign(last_use_tbl.size(), {}); last_use_gen = 1; }
        const size_t mask = last_use_tbl.size() - 1;
        const uint32_t g = last_use_gen;
        auto mark = [&](const ggml_tensor * t, int k) {
            if (!t) return;
            size_t h = (((uintptr_t) t >> 6) ^ ((uintptr_t) t >> 16)) & mask;
            while (last_use_tbl[h].gen == g && last_use_tbl[h].ptr != t) h = (h + 1) & mask;
            last_use_tbl[h] = { t, k, g };
        };
        for (int k = 0; k < cg->n_nodes; ++k) {
            const ggml_tensor * n = cg->nodes[k];
            if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (n->view_src) mark(n->view_src, k);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = n->src[s];
                if (!src) continue;
                mark(src, k);
                const ggml_tensor * base = strip_views(src);
                if (base != src) mark(base, k);
            }
        }
    }

    bool unused_after(int from, const ggml_tensor * t) const {
        if (!t || last_use_tbl.empty()) return true;
        const size_t mask = last_use_tbl.size() - 1;
        const uint32_t g = last_use_gen;
        size_t h = (((uintptr_t) t >> 6) ^ ((uintptr_t) t >> 16)) & mask;
        while (last_use_tbl[h].gen == g) {
            if (last_use_tbl[h].ptr == t) return last_use_tbl[h].idx < from;
            h = (h + 1) & mask;
        }
        return true;
    }

    void ensure_rope_table(const ggml_tensor * rope, int32_t max_pos) {
        const int nd = ggml_get_op_params_i32(rope, 1);
        float fb = 10000.0f, fs = 1.0f, af = 1.0f;
        memcpy(&fb, (const int32_t *) rope->op_params + 5, sizeof(float));
        memcpy(&fs, (const int32_t *) rope->op_params + 6, sizeof(float));
        memcpy(&af, (const int32_t *) rope->op_params + 8, sizeof(float));
        const int half = nd / 2;
        const float * ff = (rope->src[2] && rope->src[2]->data) ? (const float *) rope->src[2]->data : nullptr;
        bool ff_same = (!ff && rope_ff_vals.empty()) ||
                       (ff && (int) rope_ff_vals.size() == half && memcmp(rope_ff_vals.data(), ff, (size_t) half * sizeof(float)) == 0);
        if (nd != rope_ndims || fb != rope_fbase || fs != rope_fscale || af != rope_afac || !ff_same) {
            rope_ndims = nd; rope_fbase = fb; rope_fscale = fs; rope_afac = af;
            if (ff) rope_ff_vals.assign(ff, ff + half); else rope_ff_vals.clear();
            rope_cos.clear(); rope_sin.clear();
        }
        int cur_n = (int) rope_cos.size() / half;
        if (max_pos < 0 || max_pos < cur_n) return;
        int new_n = std::max(max_pos + 1, std::max(512, cur_n * 2));
        rope_cos.resize((size_t) new_n * half);
        rope_sin.resize((size_t) new_n * half);
        const float theta_scale = std::pow(fb, -2.0f / (float) nd);
        std::vector<float> inv_freq(half);
        float t = fs;
        for (int i = 0; i < half; ++i) { inv_freq[i] = ff ? (t / ff[i]) : t; t *= theta_scale; }
        for (int p = cur_n; p < new_n; ++p) {
            float * cp = rope_cos.data() + (size_t) p * half;
            float * sp = rope_sin.data() + (size_t) p * half;
            for (int i = 0; i < half; ++i) {
                float ang = (float) p * inv_freq[i];
                cp[i] = std::cos(ang) * af;
                sp[i] = std::sin(ang) * af;
            }
        }
    }

    bool init() {
        std::string path = find_drm_path();
        if (path.empty()) return false;
        lock_fd = open("/tmp/rk3588_npu_submit.lock", O_CREAT | O_RDWR, 0666);
        if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
            if (lock_fd >= 0) close(lock_fd);
            lock_fd = -1;
            return false;
        }
        fd = open(path.c_str(), O_RDWR);
        if (fd < 0) { flock(lock_fd, LOCK_UN); close(lock_fd); lock_fd = -1; return false; }
        rknpu_action act = { ACT_RESET, 0 };
        ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &act);
        return true;
    }

    ~RknpuState() {
        for (auto & kv : plans)   { free_buf(kv.second->cmd); free_buf(kv.second->task); }
        for (auto & kv : weights) free_buf(kv.second->buf);
        for (int d = 0; d < 16; ++d) { free_buf(scratch_a[d]); free_buf(scratch_c[d]); }
        if (fd >= 0)      { rknpu_action act = { ACT_SET_DOM, 0 }; ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &act); close(fd); }
        if (lock_fd >= 0) { flock(lock_fd, LOCK_UN); close(lock_fd); }
    }

    bool alloc_buf(RknpuBuf & out, uint64_t bytes, int domain, uint32_t extra = 0) {
        bytes = std::max<uint64_t>(4096, align_up<uint64_t>(bytes, 4096));
        rknpu_mem_create mc = {}; mc.size = bytes; mc.flags = MEM_DEFAULT | extra; mc.iommu_domain_id = domain;
        if (ioctl(fd, DRM_IOCTL_RKNPU_MEM_CREATE, &mc) != 0) return false;
        rknpu_mem_map mm = { mc.handle, 0, 0 };
        void * p = (ioctl(fd, DRM_IOCTL_RKNPU_MEM_MAP, &mm) == 0)
            ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) mm.offset) : MAP_FAILED;
        if (p == MAP_FAILED) {
            rknpu_mem_destroy md = { mc.handle, 0, mc.obj_addr };
            ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &md);
            return false;
        }
        out = { p, mc.dma_addr, mc.obj_addr, bytes, mc.handle, domain };
        return true;
    }

    void free_buf(RknpuBuf & b) {
        if (!b.ptr) return;
        munmap(b.ptr, b.size);
        if (!poisoned && fd >= 0) { rknpu_mem_destroy md = { b.handle, 0, b.obj }; ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &md); }
        b = {};
    }

    void sync_to_dev(const RknpuBuf & b, uint64_t size) {
        rknpu_mem_sync ms = { SYNC_TO_DEV, 0, b.obj, 0, std::min(b.size, align_up<uint64_t>(size, 64)) };
        ioctl(fd, DRM_IOCTL_RKNPU_MEM_SYNC, &ms);
    }

    bool ensure_scratch(int domain, size_t need_a, size_t need_c) {
        bool resized = false;
        auto grow = [&](RknpuBuf & buf, size_t need, size_t min_sz) {
            if (buf.size >= need) return true;
            size_t sz = std::max(min_sz, align_up<size_t>(need, 4096));
            free_buf(buf);
            if (!alloc_buf(buf, sz, domain)) return false;
            sync_to_dev(buf, sz);
            resized = true;
            return true;
        };
        if (!grow(scratch_a[domain], need_a, 2ULL << 20) || !grow(scratch_c[domain], need_c, 16ULL << 20)) return false;
        if (resized) {
            for (auto it = plans.begin(); it != plans.end(); ) {
                if (it->first.domain == domain) { free_buf(it->second->cmd); free_buf(it->second->task); it = plans.erase(it); }
                else ++it;
            }
        }
        return true;
    }

    const PackedWeight * get_merged_weight(const std::vector<const ggml_tensor *> & srcs, int split_hint = 0) {
        WeightKey key;
        key.split_hint = split_hint;
        key.parts.reserve(srcs.size());
        int K = (int) srcs[0]->ne[0], N = 0;
        for (const ggml_tensor * s : srcs) {
            key.parts.push_back({ s->data, (int) s->ne[0], (int) s->ne[1], (int) s->type, s->nb[1] });
            N += (int) s->ne[1];
        }
        if (auto it = weights.find(key); it != weights.end()) return it->second.get();

        auto pw = std::make_unique<PackedWeight>();
        pw->K = K; pw->N = N; pw->N_pad = align_up(N, 32); pw->split_hint = split_hint;
        pw->scales.assign(pw->N_pad, 0.0f);

        uint64_t total = 0;
        for (int k0 = 0; k0 < K; ) {
            int kl = std::min(K_TILE, K - k0), kp = (kl == K_TILE) ? K_TILE : padded_depth(kl);
            pw->ktiles.push_back({ k0, kl, kp, total });
            total += (uint64_t) pw->N_pad * (uint64_t) kp;
            k0 += kl;
        }
        int dom = 0;
        while (dom < 16 && domain_used[dom] + total > DOMAIN_BUDGET) ++dom;
        if (dom >= 16 || !alloc_buf(pw->buf, total, dom)) return nullptr;
        pw->domain = dom;
        domain_used[dom] += pw->buf.size;

        uint8_t * dst_base = (uint8_t *) pw->buf.ptr;
        if (pw->N_pad > N) memset(dst_base, 0, total);

        std::vector<int> part_off(srcs.size() + 1, 0);
        for (size_t pi = 0; pi < srcs.size(); ++pi) part_off[pi + 1] = part_off[pi] + (int) srcs[pi]->ne[1];

        rknpu_pool().run(rknpu_nthreads(), [&](int tid, int nw) {
            const int n0 = N * tid / nw, n1 = N * (tid + 1) / nw;
            std::vector<float>  frow(K);
            std::vector<int8_t> qrow(K);
            for (int n = n0; n < n1; ++n) {
                size_t pi = 0;
                while (pi + 1 < srcs.size() && n >= part_off[pi + 1]) ++pi;
                const ggml_tensor * s = srcs[pi];
                const int ln = n - part_off[pi];
                const auto to_float = ggml_get_type_traits(s->type)->to_float;
                const uint8_t * row = (const uint8_t *) s->data + (size_t) ln * s->nb[1];
                if (to_float) to_float(row, frow.data(), K);
                else          memcpy(frow.data(), row, (size_t) K * sizeof(float));

                float sc = std::max(row_amax_neon(frow.data(), K) / 127.0f, 1e-8f);
                pw->scales[n] = sc;
                qz_slice_neon(frow.data(), K, K, 1.0f / sc, qrow.data());

                const int nb = n >> 5, nn = n & 31;
                for (const auto & kt : pw->ktiles) {
                    const int kblocks = kt.k_pad >> 5;
                    uint8_t * tile = dst_base + kt.w_off + (size_t) nb * kblocks * 1024 + (size_t) nn * 32;
                    for (int kb = 0; kb < kblocks; ++kb) {
                        uint8_t * d32 = tile + (size_t) kb * 1024;
                        int kp = kt.k_off + (kb << 5), av = std::min(32, K - kp);
                        if (av == 32) memcpy(d32, qrow.data() + kp, 32);
                        else { if (av > 0) memcpy(d32, qrow.data() + kp, (size_t) av); memset(d32 + std::max(0, av), 0, (size_t)(32 - std::max(0, av))); }
                    }
                }
            }
        });
        sync_to_dev(pw->buf, total);
        const PackedWeight * res = pw.get();
        weights.emplace(std::move(key), std::move(pw));
        return res;
    }

    const PackedWeight * get_weight(const ggml_tensor * src0) {
        return get_merged_weight({ src0 }, 0);
    }

    ChainedPlan * get_plan(int m, int domain, const std::vector<const PackedWeight *> & gw) {
        PlanKey key { m, domain, gw };
        if (auto it = plans.find(key); it != plans.end()) return it->second.get();

        const auto & ktiles = gw[0]->ktiles;
        int max_k = 0;
        for (const auto & kt : ktiles) max_k = std::max(max_k, kt.k_pad);
        const int max_m = (max_k <= 2048) ? 128 : 64;
        const int n_rtiles = (m + max_m - 1) / max_m;
        const int cores = (gw.size() == 1 && gw[0]->N_pad < 96) ? (gw[0]->N_pad / 32) : 3;

        std::vector<size_t> a_off(ktiles.size());
        size_t a_total = 0, c_elems = 0;
        for (size_t ti = 0; ti < ktiles.size(); ++ti) { a_off[ti] = a_total; a_total += align_up<size_t>((size_t) m * ktiles[ti].k_pad, 64); }
        for (const auto * pw : gw) c_elems += (size_t) m * pw->N_pad * ktiles.size();
        const size_t c_bytes = c_elems * sizeof(int32_t);
        if (!ensure_scratch(domain, a_total, c_bytes)) return nullptr;

        struct Body { int m, n, k, sdk_h, sdk_w, sdk_db; bool data_reuse; uint64_t lhs, rhs, dst; };
        std::vector<Body> cb[3];
        bool use_sdk = true;
        for (int ri = 0; ri < n_rtiles && use_sdk; ++ri) {
            const int mr = std::min(max_m, m - ri * max_m);
            for (const auto & kt : ktiles) {
                int sh, sw, sdb;
                if (!pick_sdk_hw(mr, kt.k_pad, sh, sw, sdb)) { use_sdk = false; break; }
            }
        }
        auto plan = std::make_unique<ChainedPlan>();
        plan->domain = domain; plan->sdk = use_sdk; plan->a_sync = a_total; plan->c_sync = c_bytes;
        plan->a_off = a_off; plan->items.resize(gw.size());

        size_t c_cur = 0;
        for (size_t gi = 0; gi < gw.size(); ++gi) {
            const PackedWeight * pw = gw[gi];
            ItemLayout & il = plan->items[gi];
            il = { pw->N, (int) ktiles.size(), max_m, n_rtiles, std::vector<std::vector<PartSlice>>((size_t) n_rtiles * ktiles.size()) };

            for (int ri = 0; ri < n_rtiles; ++ri) {
                const int r0 = ri * max_m, mr = std::min(max_m, m - r0);
                const int max_nt = (mr == 1) ? 24384 : 12288;
                std::vector<std::pair<int, int>> ctiles;
                if (pw->split_hint > 0 && pw->split_hint <= max_nt && pw->N_pad > max_nt &&
                    (pw->split_hint % 32) == 0 && pw->N_pad - pw->split_hint <= max_nt &&
                    pw->split_hint >= 96 && pw->N_pad - pw->split_hint >= 96) {
                    ctiles.emplace_back(0, pw->split_hint);
                    ctiles.emplace_back(pw->split_hint, pw->N_pad - pw->split_hint);
                } else {
                    for (int c0 = 0; c0 < pw->N_pad; ) {
                        int cw = std::min(max_nt, pw->N_pad - c0);
                        if (cores == 3 && pw->N_pad - (c0 + cw) > 0 && pw->N_pad - (c0 + cw) < 96) cw -= 64;
                        ctiles.emplace_back(c0, cw);
                        c0 += cw;
                    }
                }
                for (size_t ki = 0; ki < ktiles.size(); ++ki) {
                    const auto & kt = ktiles[ki];
                    auto & sl = il.slices[(size_t) ri * ktiles.size() + ki];
                    const uint64_t lhs = scratch_a[domain].dma + a_off[ki] + (uint64_t) r0 * kt.k_pad;
                    int sh = 0, sw = 0, sdb = 0;
                    if (use_sdk) pick_sdk_hw(mr, kt.k_pad, sh, sw, sdb);
                    for (size_t cti = 0; cti < ctiles.size(); ++cti) {
                        const int c0 = ctiles[cti].first, cw = ctiles[cti].second;
                        const bool reuse = (use_sdk && cti > 0);
                        int nblk = cw / 32, base = nblk / cores, rem = nblk % cores;
                        for (int ci = 0, off = 0; ci < cores; ++ci) {
                            int w = (base + (ci < rem ? 1 : 0)) * 32, col = c0 + off;
                            cb[ci].push_back({ mr, w, kt.k_pad, sh, sw, sdb, reuse, lhs,
                                               pw->buf.dma + kt.w_off + (uint64_t) col * kt.k_pad,
                                               scratch_c[domain].dma + c_cur * sizeof(int32_t) });
                            sl.push_back({ col, w, c_cur });
                            c_cur += (size_t) mr * w;
                            off += w;
                        }
                    }
                }
            }
        }

        const int per_core = (int) cb[0].size(), ntasks = per_core * cores;
        if (!alloc_buf(plan->cmd,  (uint64_t) ntasks * 112 * 8, domain)) return nullptr;
        if (!alloc_buf(plan->task, (uint64_t) ntasks * sizeof(rknpu_task), domain, MEM_KMAP)) { free_buf(plan->cmd); return nullptr; }

        memset(plan->cmd.ptr, 0, plan->cmd.size);
        uint64_t * words = (uint64_t *) plan->cmd.ptr;
        auto * descs = (rknpu_task *) plan->task.ptr;
        for (int ci = 0, tid = 0; ci < cores; ++ci) {
            for (int j = 0; j < per_core; ++j, ++tid) {
                const auto & b = cb[ci][j];
                const size_t wo = (size_t) tid * 112;
                if (use_sdk) emit_int8_sdk_body(words + wo, b.sdk_h, b.sdk_w, b.n, b.k, b.lhs, b.rhs, b.dst, b.sdk_db, b.data_reuse);
                else         emit_int8_body(words + wo, b.m, b.n, b.k, b.lhs, b.rhs, b.dst);
                words[wo + 108] = (j + 1 < per_core) ? rknpu_cmd(0x0101, 0x0010, (uint32_t)((plan->cmd.dma + (wo + 112) * 8) & 0xfffffff0ULL))
                                                     : rknpu_cmd(0x0001, 0x0000, 0);
                words[wo + 109] = rknpu_cmd(0x0101, 0x0014, (j + 1 < per_core) ? 55u : 0u);
                words[wo + 110] = rknpu_cmd(0x0041, 0x0000, 0);
                words[wo + 111] = rknpu_cmd(0x0081, 0x0008, 0xd);
                descs[tid] = { 0, 0, 0xd, 0x300, 0x1ffff, 0, 108, 0, plan->cmd.dma + wo * 8 };
            }
        }
        sync_to_dev(plan->cmd,  plan->cmd.size);
        sync_to_dev(plan->task, plan->task.size);

        rknpu_submit & sub = plan->submit;
        sub.flags = JOB_FLAGS; sub.timeout = 6000; sub.task_number = (uint32_t) ntasks;
        sub.task_obj_addr = plan->task.obj; sub.iommu_domain_id = (uint32_t) domain;
        sub.core_mask = (uint32_t)((1u << cores) - 1u); sub.fence_fd = -1;
        if      (cores == 1) { sub.subcore_task[0] = { 0, (uint32_t) per_core }; }
        else if (cores == 2) { sub.subcore_task[0] = { 0, (uint32_t) per_core }; sub.subcore_task[1] = { (uint32_t) per_core, (uint32_t) per_core }; }
        else for (int c = 0; c < 3; ++c) sub.subcore_task[c + 2] = { (uint32_t)(c * per_core), (uint32_t) per_core };

        ChainedPlan * res = plan.get();
        plans.emplace(std::move(key), std::move(plan));
        return res;
    }

    bool run_plan(const ChainedPlan & plan, int nthr, bool need_clean = true, bool need_inval = true) {
        if (need_clean) cache_parallel<false>(scratch_a[plan.domain].ptr, plan.a_sync, nthr);
        else            __asm__ volatile("dsb sy" ::: "memory");
        rknpu_submit sub = plan.submit;
        if (ioctl(fd, DRM_IOCTL_RKNPU_SUBMIT, &sub) != 0) { poisoned = true; return false; }
        if (need_inval) cache_parallel<true>(scratch_c[plan.domain].ptr, plan.c_sync, nthr);
        return true;
    }

    void evict_range(const void * base, size_t size) {
        std::lock_guard<std::mutex> lock(mu);
        uintptr_t lo = (uintptr_t) base, hi = lo + size;
        bool removed = false;
        for (auto it = weights.begin(); it != weights.end(); ) {
            bool hit = false;
            for (const auto & pt : it->first.parts) {
                uintptr_t p = (uintptr_t) pt.data;
                if (p >= lo && p < hi) { hit = true; break; }
            }
            if (hit) {
                int d = it->second->domain;
                domain_used[d] -= std::min(domain_used[d], it->second->buf.size);
                free_buf(it->second->buf);
                it = weights.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        if (removed) {
            for (auto & kv : plans) { free_buf(kv.second->cmd); free_buf(kv.second->task); }
            plans.clear();
        }
    }
};

static std::mutex g_mu;
static std::weak_ptr<RknpuState> g_state;
static std::shared_ptr<RknpuState> acquire_state() {
    std::lock_guard<std::mutex> lock(g_mu);
    auto sp = g_state.lock();
    if (!sp) { sp = std::make_shared<RknpuState>(); if (!sp->init()) return nullptr; g_state = sp; }
    return sp;
}

// --- Op Support & Fused Graph Execution ---

static bool is_supported_mm(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT) return false;
    if (ggml_prec_get_src(op, 1) == GGML_PREC_F32) return false;
    const ggml_tensor * s0 = op->src[0], * s1 = op->src[1];
    if (!s0 || !s1 || op->src[2] || op->src[3] || s1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
    if (s0->type != GGML_TYPE_F32 && !ggml_get_type_traits(s0->type)->to_float) return false;
    if (s0->ne[2] != 1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1) return false;
    if (s0->ne[0] != s1->ne[0] || s0->ne[0] < 32 || s0->ne[1] < 16 || s1->ne[1] < 1) return false;
    if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1) || s0->op != GGML_OP_NONE) return false;
    return !s0->buffer || ggml_backend_buffer_get_usage(s0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
}

static bool is_supported_scale(const ggml_tensor * op) {
    return op->op == GGML_OP_SCALE && op->src[0] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
}

static bool is_supported_mm_or_scaled(const ggml_tensor * op) {
    if (!op) return false;
    if (is_supported_mm(op)) return true;
    if (is_supported_scale(op) && is_supported_mm(op->src[0])) {
        float bias_v = 0.0f; memcpy(&bias_v, (const float *) op->op_params + 1, sizeof(float));
        return bias_v == 0.0f;
    }
    return false;
}

static bool is_supported_bias(const ggml_tensor * op) {
    return op->op == GGML_OP_ADD && op->src[0] && op->src[1] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           is_supported_mm(op->src[0]) && op->src[1]->op == GGML_OP_NONE &&
           op->src[1]->ne[0] == op->src[0]->ne[0] && ggml_nrows(op->src[1]) == 1 && ggml_is_contiguous(op->src[1]);
}

static bool is_supported_res_add(const ggml_tensor * op) {
    return op->op == GGML_OP_ADD && op->src[0] && op->src[1] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(op->src[0], op->src[1]) && ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op) &&
           (is_supported_mm_or_scaled(op->src[0]) || is_supported_mm_or_scaled(op->src[1]));
}

static bool is_supported_swiglu(const ggml_tensor * op) {
    return op->op == GGML_OP_GLU && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU &&
           op->src[0] && op->src[1] && ggml_get_op_params_i32(op, 1) == 0 &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           is_supported_mm(op->src[0]) && is_supported_mm(op->src[1]) &&
           op->src[0]->src[1] == op->src[1]->src[1] && op->src[0]->ne[0] == op->src[1]->ne[0] &&
           (op->src[0]->ne[0] & 3) == 0;
}

static bool is_supported_rms_norm(const ggml_tensor * op) {
    return op->op == GGML_OP_RMS_NORM && op->src[0] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
           op->ne[0] >= 32 && op->ne[2] == 1 && op->ne[3] == 1 &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
}

static bool is_supported_norm_mul(const ggml_tensor * op) {
    return op->op == GGML_OP_MUL && op->src[0] && op->src[1] &&
           op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
           is_supported_rms_norm(op->src[0]) && op->src[1]->op == GGML_OP_NONE &&
           op->src[1]->ne[0] == op->src[0]->ne[0] && ggml_nrows(op->src[1]) == 1 &&
           ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
}

static bool is_supported_rope(const ggml_tensor * op) {
    if (op->op != GGML_OP_ROPE || !op->src[0] || !op->src[1]) return false;
    if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_I32) return false;
    if (op->ne[3] != 1 || !ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op)) return false;
    const int n_dims = ggml_get_op_params_i32(op, 1);
    const int mode   = ggml_get_op_params_i32(op, 2);
    const int n_offs = ggml_get_op_params_i32(op, 15);
    float ext_factor = 0.0f;
    memcpy(&ext_factor, (const int32_t *) op->op_params + 7, sizeof(float));
    if ((mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) || ext_factor != 0.0f || n_offs != 0) return false;
    if (n_dims <= 0 || n_dims > op->ne[0] || (n_dims & 1)) return false;
    if (op->src[2] && (op->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[2]) || op->src[2]->ne[0] < n_dims / 2)) return false;
    const ggml_tensor * base = strip_views(op->src[0]);
    return base && (is_supported_mm(base) || is_supported_bias(base));
}

static bool is_supported_set_rows(const ggml_tensor * op) {
    if (op->op != GGML_OP_SET_ROWS || !op->src[0] || !op->src[1]) return false;
    if (op->src[0]->type != GGML_TYPE_F32) return false;
    if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) return false;
    if (op->src[1]->type != GGML_TYPE_I64 && op->src[1]->type != GGML_TYPE_I32) return false;
    return op->src[0]->nb[0] == sizeof(float) && op->nb[0] == ggml_type_size(op->type);
}

static bool is_supported_flash_attn(const ggml_tensor * op) {
    if (op->op != GGML_OP_FLASH_ATTN_EXT || !op->src[0] || !op->src[1] || !op->src[2]) return false;
    if (op->src[4] || op->src[5] || op->src[6] || op->src[7]) return false;
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2], * mask = op->src[3];
    if (op->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != 2 || mask->ne[3] != 1)) return false;
    if (op->ne[3] != 1 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) return false;
    if (q->nb[0] != sizeof(float) || k->nb[0] != 2 || v->nb[0] != 2 || op->nb[0] != sizeof(float)) return false;
    const int64_t DK = k->ne[0], DV = v->ne[0];
    if (DK != DV || (DK % 16) != 0 || DK > 256) return false;
    if (k->ne[2] <= 0 || v->ne[2] <= 0 || (q->ne[2] % k->ne[2]) != 0 || (q->ne[2] % v->ne[2]) != 0) return false;
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) op->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) op->op_params + 2, sizeof(float));
    return max_bias == 0.0f && logit_softcap == 0.0f;
}

static bool is_supported_gdn(const ggml_tensor * op) {
    if (op->op != GGML_OP_GATED_DELTA_NET || op->type != GGML_TYPE_F32) return false;
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || !op->src[4] || !op->src[5]) return false;
    if (op->src[6] != nullptr) return false; // let CPU handle replay
    if (ggml_get_op_params_i32(op, 0) != 1) return false; // K == 1 fast path
    for (int s = 0; s < 6; ++s) if (op->src[s]->type != GGML_TYPE_F32) return false;
    const ggml_tensor * q = op->src[0], * k = op->src[1], * v = op->src[2];
    const ggml_tensor * g = op->src[3], * b = op->src[4], * st = op->src[5];
    const int64_t S_v = v->ne[0];
    if (S_v < 16 || (S_v & 3) != 0 || S_v > 256) return false;
    if (g->ne[0] != 1 || b->ne[0] != 1) return false;
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v)) return false;
    return ggml_is_contiguous(g) && ggml_is_contiguous(b) && ggml_is_contiguous(st);
}

// L1-tiled j_block=4 outer / t inner NEON GatedDeltaNet: collapses 4x 64KB state passes/token
// into 1x 2KB L1-pinned block across all tokens with zero transposes (and zero memcpy for decode).
static void execute_gdn(ggml_tensor * dst, int nthr) {
    const ggml_tensor * src_q = dst->src[0], * src_k = dst->src[1], * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3], * src_beta = dst->src[4], * src_state = dst->src[5];
    const int64_t S_v = src_v->ne[0], H = src_v->ne[1], n_tokens = src_v->ne[2], n_seqs = src_v->ne[3];
    const int64_t neq1 = src_q->ne[1], nek1 = src_k->ne[1];
    const int64_t rq3 = n_seqs / src_q->ne[3], rk3 = n_seqs / src_k->ne[3];
    const size_t nbq1 = src_q->nb[1], nbq2 = src_q->nb[2], nbq3 = src_q->nb[3];
    const size_t nbk1 = src_k->nb[1], nbk2 = src_k->nb[2], nbk3 = src_k->nb[3];
    const size_t nbv1 = src_v->nb[1], nbv2 = src_v->nb[2], nbv3 = src_v->nb[3];
    const size_t nbg1 = src_g->nb[1], nbg2 = src_g->nb[2], nbg3 = src_g->nb[3];
    const size_t nbb1 = src_beta->nb[1], nbb2 = src_beta->nb[2], nbb3 = src_beta->nb[3];
    const int64_t state_seq_stride = (int64_t)(src_state->nb[3] / sizeof(float));
    const float * state_in_base = (const float *) src_state->data;
    float * attn_out_base  = (float *) dst->data;
    float * state_out_base = attn_out_base + S_v * H * n_tokens * n_seqs;
    const float scale = 1.0f / std::sqrt((float) S_v);
    const int64_t total_heads = H * n_seqs;
    const int nw = (total_heads > 1) ? std::min(nthr, (int) total_heads) : 1;

    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int64_t ir0 = total_heads * tid / n_w, ir1 = total_heads * (tid + 1) / n_w;
        std::vector<float> decay_v, beta_v, q_loc, k_loc, v_loc;
        alignas(16) float sbuf[4][256];
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t iv1 = ir % H, iv3 = ir / H;
            const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1;
            const int64_t iq3 = iv3 / rq3,  ik3 = iv3 / rk3;
            const float * s_in  = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
            float       * s_out = state_out_base + (iv3 * H + iv1) * S_v * S_v;
            float       * attn0 = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;
            const char  * q_h   = (const char *) src_q->data    + iq3 * nbq3 + iq1 * nbq1;
            const char  * k_h   = (const char *) src_k->data    + ik3 * nbk3 + ik1 * nbk1;
            const char  * v_h   = (const char *) src_v->data    + iv3 * nbv3 + iv1 * nbv1;
            const char  * g_h   = (const char *) src_g->data    + iv3 * nbg3 + iv1 * nbg1;
            const char  * b_h   = (const char *) src_beta->data + iv3 * nbb3 + iv1 * nbb1;

            if (n_tokens == 1) {
                // Zero-memcpy decode fast path: 4 rows (2 KB) L1-hot, 1 DRAM read + 1 DRAM write.
                const float * q_d = (const float *) q_h;
                const float * k_d = (const float *) k_h;
                const float * v_d = (const float *) v_h;
                const float dc = std::exp(*(const float *) g_h);
                const float bt = *(const float *) b_h;
                const float32x4_t vdc = vdupq_n_f32(dc);
                for (int64_t j = 0; j < S_v; j += 4) {
                    const float * r0 = s_in + (j + 0) * S_v, * r1 = s_in + (j + 1) * S_v;
                    const float * r2 = s_in + (j + 2) * S_v, * r3 = s_in + (j + 3) * S_v;
                    float32x4_t p0 = vdupq_n_f32(0), p1 = vdupq_n_f32(0), p2 = vdupq_n_f32(0), p3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < S_v; i += 4) {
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
                    float * w0 = s_out + (j + 0) * S_v, * w1 = s_out + (j + 1) * S_v;
                    float * w2 = s_out + (j + 2) * S_v, * w3 = s_out + (j + 3) * S_v;
                    float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0), o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < S_v; i += 4) {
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
                    attn0[j + 0] = vaddvq_f32(o0) * scale; attn0[j + 1] = vaddvq_f32(o1) * scale;
                    attn0[j + 2] = vaddvq_f32(o2) * scale; attn0[j + 3] = vaddvq_f32(o3) * scale;
                }
                continue;
            }

            // Pack this head's q, k, v contiguously ONCE (fits in private L2 cache, eliminating 24KB-strided reads).
            decay_v.resize((size_t) n_tokens); beta_v.resize((size_t) n_tokens);
            q_loc.resize((size_t) n_tokens * S_v);
            k_loc.resize((size_t) n_tokens * S_v);
            v_loc.resize((size_t) n_tokens * S_v);
            for (int64_t t = 0; t < n_tokens; ++t) {
                decay_v[t] = std::exp(*(const float *)(g_h + t * nbg2));
                beta_v[t]  = *(const float *)(b_h + t * nbb2);
                memcpy(q_loc.data() + t * S_v, q_h + t * nbq2, (size_t) S_v * sizeof(float));
                memcpy(k_loc.data() + t * S_v, k_h + t * nbk2, (size_t) S_v * sizeof(float));
                memcpy(v_loc.data() + t * S_v, v_h + t * nbv2, (size_t) S_v * sizeof(float));
            }
            // Value-row outer, token inner: 4 rows (2 KB) stay L1D-resident across all n_tokens!
            for (int64_t j = 0; j < S_v; j += 4) {
                for (int r = 0; r < 4; ++r) memcpy(sbuf[r], s_in + (j + r) * S_v, (size_t) S_v * sizeof(float));
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float * q_d = q_loc.data() + t * S_v;
                    const float * k_d = k_loc.data() + t * S_v;
                    const float * v_d = v_loc.data() + t * S_v;
                    const float dc = decay_v[t], bt = beta_v[t];
                    const float32x4_t vdc = vdupq_n_f32(dc);
                    float32x4_t p0 = vdupq_n_f32(0), p1 = vdupq_n_f32(0), p2 = vdupq_n_f32(0), p3 = vdupq_n_f32(0);
                    for (int64_t i = 0; i < S_v; i += 4) {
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
                    for (int64_t i = 0; i < S_v; i += 4) {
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
                    float * ao = attn0 + t * S_v * H + j;
                    ao[0] = vaddvq_f32(o0) * scale; ao[1] = vaddvq_f32(o1) * scale;
                    ao[2] = vaddvq_f32(o2) * scale; ao[3] = vaddvq_f32(o3) * scale;
                }
                for (int r = 0; r < 4; ++r) memcpy(s_out + (j + r) * S_v, sbuf[r], (size_t) S_v * sizeof(float));
            }
        }
    });
}

static void execute_scale_standalone(const ggml_tensor * op, int nthr) {
    float s = 1.0f, b = 0.0f;
    memcpy(&s, (const float *) op->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) op->op_params + 1, sizeof(float));
    const float * src = (const float *) op->src[0]->data;
    float * dst = (float *) op->data;
    const int64_t n = ggml_nelements(op);
    const int nw = (n >= 32768) ? nthr : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        int64_t i0 = (n * tid / n_w) & ~(int64_t) 3;
        int64_t i1 = (tid + 1 == n_w) ? n : ((n * (tid + 1) / n_w) & ~(int64_t) 3);
        const float32x4_t vs = vdupq_n_f32(s), vb = vdupq_n_f32(b);
        int64_t i = i0;
        if (b == 0.0f) {
            for (; i + 4 <= i1; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vs));
            for (; i < i1; ++i) dst[i] = src[i] * s;
        } else {
            for (; i + 4 <= i1; i += 4) vst1q_f32(dst + i, vfmaq_f32(vb, vld1q_f32(src + i), vs));
            for (; i < i1; ++i) dst[i] = src[i] * s + b;
        }
    });
}

static void execute_set_rows(const ggml_tensor * dst, int nthr) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const int64_t nc = src0->ne[0], nr = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2];
    const bool is_f16 = (dst->type == GGML_TYPE_F16), is_i64 = (src1->type == GGML_TYPE_I64);
    const int64_t total_rows = ne03 * ne02 * nr;
    const int nw = (total_rows >= 4 && total_rows * nc >= 16384) ? std::min(nthr, (int) total_rows) : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int64_t r0 = total_rows * tid / n_w, r1 = total_rows * (tid + 1) / n_w;
        for (int64_t idx = r0; idx < r1; ++idx) {
            const int64_t i   = idx % nr;
            const int64_t tmp = idx / nr;
            const int64_t i02 = tmp % ne02;
            const int64_t i03 = tmp / ne02;
            const int64_t i11 = i02 % ne11;
            const int64_t i12 = i03 % ne12;
            const char * ip = (const char *) src1->data + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2];
            const int64_t i1 = is_i64 ? *(const int64_t *) ip : (int64_t) *(const int32_t *) ip;
            const float * s = (const float *)((const char *) src0->data + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3]);
            char * d = (char *) dst->data + i1 * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3];
            if (is_f16) {
                float16_t * dh = (float16_t *) d;
                int64_t c = 0;
                for (; c + 8 <= nc; c += 8) {
                    vst1_f16(dh + c + 0, vcvt_f16_f32(vld1q_f32(s + c + 0)));
                    vst1_f16(dh + c + 4, vcvt_f16_f32(vld1q_f32(s + c + 4)));
                }
                for (; c + 4 <= nc; c += 4) vst1_f16(dh + c, vcvt_f16_f32(vld1q_f32(s + c)));
                for (; c < nc; ++c) dh[c] = (float16_t) s[c];
            } else {
                memcpy(d, s, (size_t) nc * sizeof(float));
            }
        }
    });
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static inline float hsum_f16x8(float16x8_t v) {
    return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
}
#endif

static inline void find_mask_range_8(const float16_t * const mp[8], int n_kv, int & j_lo, int & j_hi) {
    const uint16_t * u[8];
    for (int qi = 0; qi < 8; ++qi) u[qi] = (const uint16_t *) mp[qi];
    int lo = 0;
    for (; lo < n_kv; ++lo) {
        if ((u[0][lo] != 0xfc00) | (u[1][lo] != 0xfc00) | (u[2][lo] != 0xfc00) | (u[3][lo] != 0xfc00) |
            (u[4][lo] != 0xfc00) | (u[5][lo] != 0xfc00) | (u[6][lo] != 0xfc00) | (u[7][lo] != 0xfc00)) break;
    }
    if (lo >= n_kv) { j_lo = n_kv; j_hi = -1; return; }
    int hi = n_kv - 1;
    for (; hi >= lo; --hi) {
        if ((u[7][hi] != 0xfc00) | (u[6][hi] != 0xfc00) | (u[5][hi] != 0xfc00) | (u[4][hi] != 0xfc00) |
            (u[3][hi] != 0xfc00) | (u[2][hi] != 0xfc00) | (u[1][hi] != 0xfc00) | (u[0][hi] != 0xfc00)) break;
    }
    j_lo = lo; j_hi = hi;
}

static inline void find_mask_range_1(const float16_t * mp, int n_kv, int & j_lo, int & j_hi) {
    const uint16_t * u = (const uint16_t *) mp;
    int lo = 0;
    while (lo < n_kv && u[lo] == 0xfc00) ++lo;
    if (lo >= n_kv) { j_lo = n_kv; j_hi = -1; return; }
    int hi = n_kv - 1;
    while (hi >= lo && u[hi] == 0xfc00) --hi;
    j_lo = lo; j_hi = hi;
}

// ARMv8.2-A asimdhp FlashAttention: 8-query x 2-key vfmaq_f16 QK (for D<=128) + 8-query x 16-dim
// vfmaq_laneq_f16 PV (matching tinygrad's 1.83x-faster QK16F+PV16 kernel).
static void execute_flash_attn(ggml_tensor * dst, int nthr) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int D = (int) k->ne[0], N = (int) q->ne[1], H = (int) q->ne[2];
    const int n_kv = (int) k->ne[1], rk2 = H / (int) k->ne[2], rv2 = H / (int) v->ne[2];
    const size_t nbk1 = k->nb[1], nbv1 = v->nb[1], nbq1 = q->nb[1], nbm1 = mask ? mask->nb[1] : 0;
    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    // Precompute active [j_lo, j_hi] per 8-query block once when mask is shared across heads.
    const int n_blk = N / 8;
    const bool shared_mask = (mask != nullptr && mask->ne[2] == 1);
    int blk_lo_s[64], blk_hi_s[64];
    std::vector<int> blk_lo_v, blk_hi_v;
    int * blk_lo = blk_lo_s, * blk_hi = blk_hi_s;
    if (shared_mask && n_blk > 0) {
        if (n_blk > 64) { blk_lo_v.resize(n_blk); blk_hi_v.resize(n_blk); blk_lo = blk_lo_v.data(); blk_hi = blk_hi_v.data(); }
        const char * m0 = (const char *) mask->data;
        for (int b = 0; b < n_blk; ++b) {
            const float16_t * mp[8];
            for (int qi = 0; qi < 8; ++qi) mp[qi] = (const float16_t *)(m0 + (size_t)(b * 8 + qi) * nbm1);
            find_mask_range_8(mp, n_kv, blk_lo[b], blk_hi[b]);
        }
    }

    const bool par = (N >= 8 || (N > 1 && (int64_t) H * n_kv * D >= 262144) || (N == 1 && (int64_t) H * n_kv * D >= 524288));
    const int n_workers = par ? std::min(nthr, H) : 1;
    rknpu_pool().run(n_workers, [&](int tid, int nw) {
        const int h_first = H * tid / nw, h_last = H * (tid + 1) / nw;

        alignas(16) float sc_stack[8 * 512];
        alignas(16) float16_t sc16_stack[4 * 512 * 8];
        std::vector<float> sc_heap;
        std::vector<float16_t> sc16_heap;
        float * sc_buf = sc_stack;
        float16_t * sc16_buf = sc16_stack;
        if (n_kv > 512) {
            sc_heap.resize((size_t) 8 * n_kv); sc16_heap.resize((size_t) n_kv * 8);
            sc_buf = sc_heap.data(); sc16_buf = sc16_heap.data();
        }

        // Partition this worker's heads into contiguous chunks sharing the same (ik2, iv2) KV head
        // so K and V stay L1-resident across all query heads in the group.
        for (int ha = h_first; ha < h_last; ) {
            const int ik2 = ha / rk2, iv2 = ha / rv2;
            int hb = ha + 1;
            while (hb < h_last && hb / rk2 == ik2 && hb / rv2 == iv2) ++hb;
            const char * k_head = (const char *) k->data + (size_t) ik2 * k->nb[2];
            const char * v_head = (const char *) v->data + (size_t) iv2 * v->nb[2];

            int iq0 = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const float32x4_t vscale = vdupq_n_f32(scale);
            const float32x4_t vninf  = vdupq_n_f32(-INFINITY);
            const float32x4_t vmthr  = vdupq_n_f32(-1e30f);
            // Group up to 4 GQA heads per pass when n_kv<=512 so K stays L1-hot across all QK
            // and V stays L1-hot across all PV without evicting each other.
            const int g_step = (n_kv <= 512) ? 4 : 1;
            for (int b = 0; b < n_blk; ++b, iq0 += 8) {
                for (int hg = ha; hg < hb; hg += g_step) {
                    const int hg_end = std::min(hb, hg + g_step);
                    int g_jlo[4], g_jhi[4];
                    // Phase 1: QK + Softmax + transpose into sc16_buf[slot] (K stays hot in L1).
                    for (int h = hg; h < hg_end; ++h) {
                        const int slot = h - hg;
                        float16_t * sc16_h = sc16_buf + (size_t) slot * 512 * 8;
                        const char * q_head = (const char *) q->data + (size_t) h * q->nb[2];
                        const char * m_head = mask ? ((const char *) mask->data + (size_t)(h % mask->ne[2]) * mask->nb[2]) : nullptr;
                        const float16_t * mp[8];
                        for (int qi = 0; qi < 8; ++qi) mp[qi] = m_head ? (const float16_t *)(m_head + (size_t)(iq0 + qi) * nbm1) : nullptr;
                        int j_lo = 0, j_hi = n_kv - 1;
                        if (shared_mask) {
                            j_lo = blk_lo[b]; j_hi = blk_hi[b];
                        } else if (m_head) {
                            find_mask_range_8(mp, n_kv, j_lo, j_hi);
                        }
                        g_jlo[slot] = j_lo; g_jhi[slot] = j_hi;
                        if (j_hi < j_lo) {
                            for (int qi = 0; qi < 8; ++qi)
                                memset((char *) dst->data + (size_t)(iq0 + qi) * dst->nb[2] + (size_t) h * dst->nb[1], 0, (size_t) D * sizeof(float));
                            continue;
                        }
                        const int j_len = j_hi - j_lo + 1;
                        if (D <= 256) {
                            alignas(16) float16_t qh[8][256];
                            for (int qi = 0; qi < 8; ++qi) {
                                const float * qs = (const float *)(q_head + (size_t)(iq0 + qi) * nbq1);
                                for (int d = 0; d < D; d += 4) vst1_f16(qh[qi] + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vscale)));
                            }
                            for (int jj = 0; jj < j_len; jj += 2) {
                                const int j = j_lo + jj;
                                const bool two = (jj + 1 < j_len);
                                const float16_t * kj0 = (const float16_t *)(k_head + (size_t) j * nbk1);
                                const float16_t * kj1 = two ? (const float16_t *)(k_head + (size_t)(j + 1) * nbk1) : nullptr;
                                float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                                float16x8_t a4 = vdupq_n_f16(0), a5 = vdupq_n_f16(0), a6 = vdupq_n_f16(0), a7 = vdupq_n_f16(0);
                                if (two) {
                                    float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0), b2 = vdupq_n_f16(0), b3 = vdupq_n_f16(0);
                                    float16x8_t b4 = vdupq_n_f16(0), b5 = vdupq_n_f16(0), b6 = vdupq_n_f16(0), b7 = vdupq_n_f16(0);
                                    for (int d = 0; d < D; d += 8) {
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
                                    sc_buf[0 * n_kv + jj] = hsum_f16x8(a0); sc_buf[1 * n_kv + jj] = hsum_f16x8(a1);
                                    sc_buf[2 * n_kv + jj] = hsum_f16x8(a2); sc_buf[3 * n_kv + jj] = hsum_f16x8(a3);
                                    sc_buf[4 * n_kv + jj] = hsum_f16x8(a4); sc_buf[5 * n_kv + jj] = hsum_f16x8(a5);
                                    sc_buf[6 * n_kv + jj] = hsum_f16x8(a6); sc_buf[7 * n_kv + jj] = hsum_f16x8(a7);
                                    sc_buf[0 * n_kv + jj + 1] = hsum_f16x8(b0); sc_buf[1 * n_kv + jj + 1] = hsum_f16x8(b1);
                                    sc_buf[2 * n_kv + jj + 1] = hsum_f16x8(b2); sc_buf[3 * n_kv + jj + 1] = hsum_f16x8(b3);
                                    sc_buf[4 * n_kv + jj + 1] = hsum_f16x8(b4); sc_buf[5 * n_kv + jj + 1] = hsum_f16x8(b5);
                                    sc_buf[6 * n_kv + jj + 1] = hsum_f16x8(b6); sc_buf[7 * n_kv + jj + 1] = hsum_f16x8(b7);
                                } else {
                                    for (int d = 0; d < D; d += 8) {
                                        const float16x8_t kv0 = vld1q_f16(kj0 + d);
                                        a0 = vfmaq_f16(a0, vld1q_f16(qh[0] + d), kv0); a1 = vfmaq_f16(a1, vld1q_f16(qh[1] + d), kv0);
                                        a2 = vfmaq_f16(a2, vld1q_f16(qh[2] + d), kv0); a3 = vfmaq_f16(a3, vld1q_f16(qh[3] + d), kv0);
                                        a4 = vfmaq_f16(a4, vld1q_f16(qh[4] + d), kv0); a5 = vfmaq_f16(a5, vld1q_f16(qh[5] + d), kv0);
                                        a6 = vfmaq_f16(a6, vld1q_f16(qh[6] + d), kv0); a7 = vfmaq_f16(a7, vld1q_f16(qh[7] + d), kv0);
                                    }
                                    sc_buf[0 * n_kv + jj] = hsum_f16x8(a0); sc_buf[1 * n_kv + jj] = hsum_f16x8(a1);
                                    sc_buf[2 * n_kv + jj] = hsum_f16x8(a2); sc_buf[3 * n_kv + jj] = hsum_f16x8(a3);
                                    sc_buf[4 * n_kv + jj] = hsum_f16x8(a4); sc_buf[5 * n_kv + jj] = hsum_f16x8(a5);
                                    sc_buf[6 * n_kv + jj] = hsum_f16x8(a6); sc_buf[7 * n_kv + jj] = hsum_f16x8(a7);
                                }
                            }
                        } else {
                            const float * qp[8];
                            for (int qi = 0; qi < 8; ++qi) qp[qi] = (const float *)(q_head + (size_t)(iq0 + qi) * nbq1);
                            for (int jj = 0; jj < j_len; ++jj) {
                                const float16_t * kj = (const float16_t *)(k_head + (size_t)(j_lo + jj) * nbk1);
                                float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
                                float32x4_t a4 = vdupq_n_f32(0), a5 = vdupq_n_f32(0), a6 = vdupq_n_f32(0), a7 = vdupq_n_f32(0);
                                for (int d = 0; d < D; d += 4) {
                                    const float32x4_t kv = vcvt_f32_f16(vld1_f16(kj + d));
                                    a0 = vfmaq_f32(a0, vld1q_f32(qp[0] + d), kv); a1 = vfmaq_f32(a1, vld1q_f32(qp[1] + d), kv);
                                    a2 = vfmaq_f32(a2, vld1q_f32(qp[2] + d), kv); a3 = vfmaq_f32(a3, vld1q_f32(qp[3] + d), kv);
                                    a4 = vfmaq_f32(a4, vld1q_f32(qp[4] + d), kv); a5 = vfmaq_f32(a5, vld1q_f32(qp[5] + d), kv);
                                    a6 = vfmaq_f32(a6, vld1q_f32(qp[6] + d), kv); a7 = vfmaq_f32(a7, vld1q_f32(qp[7] + d), kv);
                                }
                                sc_buf[0 * n_kv + jj] = vaddvq_f32(a0) * scale; sc_buf[1 * n_kv + jj] = vaddvq_f32(a1) * scale;
                                sc_buf[2 * n_kv + jj] = vaddvq_f32(a2) * scale; sc_buf[3 * n_kv + jj] = vaddvq_f32(a3) * scale;
                                sc_buf[4 * n_kv + jj] = vaddvq_f32(a4) * scale; sc_buf[5 * n_kv + jj] = vaddvq_f32(a5) * scale;
                                sc_buf[6 * n_kv + jj] = vaddvq_f32(a6) * scale; sc_buf[7 * n_kv + jj] = vaddvq_f32(a7) * scale;
                            }
                        }
                        // Vectorized Softmax + 8x4 NEON transpose into sc16_h[jj * 8 + qi]
                        float inv_s[8];
                        for (int qi = 0; qi < 8; ++qi) {
                            float * s = sc_buf + (size_t) qi * n_kv;
                            float32x4_t vmx = vninf;
                            int jj = 0;
                            if (mp[qi]) {
                                const float16_t * mq = mp[qi] + j_lo;
                                for (; jj + 4 <= j_len; jj += 4) {
                                    float32x4_t mv = vcvt_f32_f16(vld1_f16(mq + jj));
                                    float32x4_t vq = vbslq_f32(vcleq_f32(mv, vmthr), vninf, vaddq_f32(vld1q_f32(s + jj), mv));
                                    vst1q_f32(s + jj, vq);
                                    vmx = vmaxq_f32(vmx, vq);
                                }
                                float mx = vmaxvq_f32(vmx);
                                for (; jj < j_len; ++jj) {
                                    float mv = (float) mq[jj];
                                    float vq = (mv <= -1e30f) ? -INFINITY : (s[jj] + mv);
                                    s[jj] = vq;
                                    if (vq > mx) mx = vq;
                                }
                                vmx = vdupq_n_f32(mx);
                            } else {
                                for (; jj + 4 <= j_len; jj += 4) vmx = vmaxq_f32(vmx, vld1q_f32(s + jj));
                                float mx = vmaxvq_f32(vmx);
                                for (; jj < j_len; ++jj) if (s[jj] > mx) mx = s[jj];
                                vmx = vdupq_n_f32(mx);
                            }
                            const float mx = vgetq_lane_f32(vmx, 0);
                            if (!std::isfinite(mx)) {
                                memset(s, 0, (size_t) j_len * sizeof(float));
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
                                s[jj] = e; sum += e;
                            }
                            inv_s[qi] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        }
                        const float32x4_t vi0 = vdupq_n_f32(inv_s[0]), vi1 = vdupq_n_f32(inv_s[1]);
                        const float32x4_t vi2 = vdupq_n_f32(inv_s[2]), vi3 = vdupq_n_f32(inv_s[3]);
                        const float32x4_t vi4 = vdupq_n_f32(inv_s[4]), vi5 = vdupq_n_f32(inv_s[5]);
                        const float32x4_t vi6 = vdupq_n_f32(inv_s[6]), vi7 = vdupq_n_f32(inv_s[7]);
                        int jj = 0;
                        for (; jj + 4 <= j_len; jj += 4) {
                            float16x4_t r0 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 0 * n_kv + jj), vi0));
                            float16x4_t r1 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 1 * n_kv + jj), vi1));
                            float16x4_t r2 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 2 * n_kv + jj), vi2));
                            float16x4_t r3 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 3 * n_kv + jj), vi3));
                            float16x4_t r4 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 4 * n_kv + jj), vi4));
                            float16x4_t r5 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 5 * n_kv + jj), vi5));
                            float16x4_t r6 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 6 * n_kv + jj), vi6));
                            float16x4_t r7 = vcvt_f16_f32(vmulq_f32(vld1q_f32(sc_buf + 7 * n_kv + jj), vi7));
                            float16x4x2_t t01 = vzip_f16(r0, r1), t23 = vzip_f16(r2, r3);
                            float16x4x2_t t45 = vzip_f16(r4, r5), t67 = vzip_f16(r6, r7);
                            uint32x2x2_t u0a = vzip_u32(vreinterpret_u32_f16(t01.val[0]), vreinterpret_u32_f16(t23.val[0]));
                            uint32x2x2_t u1a = vzip_u32(vreinterpret_u32_f16(t45.val[0]), vreinterpret_u32_f16(t67.val[0]));
                            uint32x2x2_t u0b = vzip_u32(vreinterpret_u32_f16(t01.val[1]), vreinterpret_u32_f16(t23.val[1]));
                            uint32x2x2_t u1b = vzip_u32(vreinterpret_u32_f16(t45.val[1]), vreinterpret_u32_f16(t67.val[1]));
                            vst1q_f16(sc16_h + (size_t)(jj + 0) * 8, vcombine_f16(vreinterpret_f16_u32(u0a.val[0]), vreinterpret_f16_u32(u1a.val[0])));
                            vst1q_f16(sc16_h + (size_t)(jj + 1) * 8, vcombine_f16(vreinterpret_f16_u32(u0a.val[1]), vreinterpret_f16_u32(u1a.val[1])));
                            vst1q_f16(sc16_h + (size_t)(jj + 2) * 8, vcombine_f16(vreinterpret_f16_u32(u0b.val[0]), vreinterpret_f16_u32(u1b.val[0])));
                            vst1q_f16(sc16_h + (size_t)(jj + 3) * 8, vcombine_f16(vreinterpret_f16_u32(u0b.val[1]), vreinterpret_f16_u32(u1b.val[1])));
                        }
                        for (; jj < j_len; ++jj) {
                            for (int qi = 0; qi < 8; ++qi)
                                sc16_h[(size_t) jj * 8 + qi] = (float16_t)(sc_buf[(size_t) qi * n_kv + jj] * inv_s[qi]);
                        }
                    }
                    // Phase 2: 16-lane vfmaq_laneq_f16 PV across grouped heads (V stays hot in L1).
                    for (int h = hg; h < hg_end; ++h) {
                        const int slot = h - hg;
                        const int j_lo = g_jlo[slot], j_hi = g_jhi[slot];
                        if (j_hi < j_lo) continue;
                        const int j_len = j_hi - j_lo + 1;
                        const float16_t * sc16_h = sc16_buf + (size_t) slot * 512 * 8;
                        for (int d0 = 0; d0 < D; d0 += 16) {
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                            float16x8_t a4 = vdupq_n_f16(0), a5 = vdupq_n_f16(0), a6 = vdupq_n_f16(0), a7 = vdupq_n_f16(0);
                            float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0), b2 = vdupq_n_f16(0), b3 = vdupq_n_f16(0);
                            float16x8_t b4 = vdupq_n_f16(0), b5 = vdupq_n_f16(0), b6 = vdupq_n_f16(0), b7 = vdupq_n_f16(0);
                            for (int kjj = 0; kjj < j_len; ++kjj) {
                                const float16_t * vj = (const float16_t *)(v_head + (size_t)(j_lo + kjj) * nbv1) + d0;
                                const float16x8_t vp = vld1q_f16(sc16_h + (size_t) kjj * 8);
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
                                float * oi = (float *)((char *) dst->data + (size_t)(iq0 + qi) * dst->nb[2] + (size_t) h * dst->nb[1]) + d0;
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
            // Decode / tail queries (iq0 .. N-1)
            for (int iq = iq0; iq < N; ++iq) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                if (D <= 256 && (!mask || mask->ne[2] == 1) && (hb - ha) >= 2) {
                    const float16_t * mp = mask ? (const float16_t *)((const char *) mask->data + (size_t) iq * nbm1) : nullptr;
                    int j_lo = 0, j_hi = n_kv - 1;
                    if (mp) find_mask_range_1(mp, n_kv, j_lo, j_hi);
                    if (j_hi < j_lo) {
                        for (int h = ha; h < hb; ++h)
                            memset((char *) dst->data + (size_t) iq * dst->nb[2] + (size_t) h * dst->nb[1], 0, (size_t) D * sizeof(float));
                        continue;
                    }
                    const int j_len = j_hi - j_lo + 1;
                    const float32x4_t vs = vdupq_n_f32(scale);
                    const uint16_t * mu = (const uint16_t *) mp;
                    // Hoist GQA query heads (up to 8) to load K and V ONCE per KV head (up to 6x less KV BW).
                    for (int hg = ha; hg < hb; hg += 8) {
                        const int gh = std::min(8, hb - hg);
                        alignas(16) float16_t qh[8][256];
                        float mx[8];
                        for (int u = 0; u < gh; ++u) {
                            mx[u] = -INFINITY;
                            const float * qs = (const float *)((const char *) q->data + (size_t)(hg + u) * q->nb[2] + (size_t) iq * nbq1);
                            for (int d = 0; d < D; d += 4) vst1_f16(qh[u] + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vs)));
                        }
                        for (int jj = 0; jj < j_len; ++jj) {
                            const int j = j_lo + jj;
                            if (mu && mu[j] == 0xfc00) {
                                for (int u = 0; u < gh; ++u) sc_buf[(size_t) u * n_kv + jj] = -INFINITY;
                                continue;
                            }
                            const float16_t * kj = (const float16_t *)(k_head + (size_t) j * nbk1);
                            const float mv = mp ? (float) mp[j] : 0.0f;
                            float16x8_t a0[8], a1[8];
                            for (int u = 0; u < gh; ++u) { a0[u] = vdupq_n_f16(0); a1[u] = vdupq_n_f16(0); }
                            for (int d = 0; d < D; d += 16) {
                                const float16x8_t kv0 = vld1q_f16(kj + d), kv1 = vld1q_f16(kj + d + 8);
                                for (int u = 0; u < gh; ++u) {
                                    a0[u] = vfmaq_f16(a0[u], vld1q_f16(qh[u] + d),     kv0);
                                    a1[u] = vfmaq_f16(a1[u], vld1q_f16(qh[u] + d + 8), kv1);
                                }
                            }
                            for (int u = 0; u < gh; ++u) {
                                float vq = hsum_f16x8(vaddq_f16(a0[u], a1[u])) + mv;
                                sc_buf[(size_t) u * n_kv + jj] = vq;
                                if (vq > mx[u]) mx[u] = vq;
                            }
                        }
                        float inv_s[8] = {};
                        const float32x4_t vcut = vdupq_n_f32(-88.0f), vzero = vdupq_n_f32(0.0f);
                        for (int u = 0; u < gh; ++u) {
                            float * s = sc_buf + (size_t) u * n_kv;
                            if (!std::isfinite(mx[u])) {
                                memset(s, 0, (size_t) j_len * sizeof(float));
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
                                s[jj] = e; sum += e;
                            }
                            inv_s[u] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        }
                        for (int jj = 0; jj < j_len; ++jj) {
                            float16_t * p8 = sc16_buf + (size_t) jj * 8;
                            for (int u = 0; u < gh; ++u) p8[u] = (float16_t)(sc_buf[(size_t) u * n_kv + jj] * inv_s[u]);
                            for (int u = gh; u < 8; ++u) p8[u] = (float16_t) 0.0f;
                        }
                        for (int d0 = 0; d0 < D; d0 += 16) {
                            float16x8_t b0[8], b1[8];
                            for (int u = 0; u < gh; ++u) { b0[u] = vdupq_n_f16(0); b1[u] = vdupq_n_f16(0); }
                            for (int kjj = 0; kjj < j_len; ++kjj) {
                                const float16_t * vj = (const float16_t *)(v_head + (size_t)(j_lo + kjj) * nbv1) + d0;
                                const float16x8_t vp = vld1q_f16(sc16_buf + (size_t) kjj * 8);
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
                                float * oi = (float *)((char *) dst->data + (size_t) iq * dst->nb[2] + (size_t)(hg + u) * dst->nb[1]) + d0;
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
                    const char * q_head = (const char *) q->data + (size_t) h * q->nb[2];
                    const char * m_head = mask ? ((const char *) mask->data + (size_t)(h % mask->ne[2]) * mask->nb[2]) : nullptr;
                    const float * qs = (const float *)(q_head + (size_t) iq * nbq1);
                    const float16_t * mp = m_head ? (const float16_t *)(m_head + (size_t) iq * nbm1) : nullptr;
                    float * oi = (float *)((char *) dst->data + (size_t) iq * dst->nb[2] + (size_t) h * dst->nb[1]);
                    int j_lo = 0, j_hi = n_kv - 1;
                    if (mp) find_mask_range_1(mp, n_kv, j_lo, j_hi);
                    if (j_hi < j_lo) { memset(oi, 0, (size_t) D * sizeof(float)); continue; }
                    const int j_len = j_hi - j_lo + 1;
                    float * s = sc_buf;
                    float mx = -INFINITY;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    alignas(16) float16_t qh[256];
                    if (D <= 256) {
                        const float32x4_t vs = vdupq_n_f32(scale);
                        for (int d = 0; d < D; d += 4) vst1_f16(qh + d, vcvt_f16_f32(vmulq_f32(vld1q_f32(qs + d), vs)));
                    }
#endif
                    const uint16_t * mu = (const uint16_t *) mp;
                    for (int jj = 0; jj < j_len; ++jj) {
                        const int j = j_lo + jj;
                        if (mu && mu[j] == 0xfc00) { s[jj] = -INFINITY; continue; }
                        const float16_t * kj = (const float16_t *)(k_head + (size_t) j * nbk1);
                        float dot;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        if (D <= 256) {
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
                            for (int d = 0; d < D; d += 16) {
                                a0 = vfmaq_f16(a0, vld1q_f16(qh + d),     vld1q_f16(kj + d));
                                a1 = vfmaq_f16(a1, vld1q_f16(qh + d + 8), vld1q_f16(kj + d + 8));
                            }
                            dot = hsum_f16x8(vaddq_f16(a0, a1));
                        } else
#endif
                        {
                            float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
                            for (int d = 0; d < D; d += 8) {
                                a0 = vfmaq_f32(a0, vld1q_f32(qs + d),     vcvt_f32_f16(vld1_f16(kj + d)));
                                a1 = vfmaq_f32(a1, vld1q_f32(qs + d + 4), vcvt_f32_f16(vld1_f16(kj + d + 4)));
                            }
                            dot = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
                        }
                        float vq = dot + (mp ? (float) mp[j] : 0.0f);
                        s[jj] = vq;
                        if (vq > mx) mx = vq;
                    }
                    if (!std::isfinite(mx)) { memset(oi, 0, (size_t) D * sizeof(float)); continue; }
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
                        s[jj] = e; sum += e;
                    }
                    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    for (int d0 = 0; d0 < D; d0 += 16) {
                        float16x8_t b0 = vdupq_n_f16(0), b1 = vdupq_n_f16(0);
                        for (int kjj = 0; kjj < j_len; ++kjj) {
                            if (s[kjj] == 0.0f) continue;
                            const float16_t p = (float16_t)(s[kjj] * inv_s);
                            const float16_t * vj = (const float16_t *)(v_head + (size_t)(j_lo + kjj) * nbv1) + d0;
                            b0 = vfmaq_n_f16(b0, vld1q_f16(vj), p);
                            b1 = vfmaq_n_f16(b1, vld1q_f16(vj + 8), p);
                        }
                        vst1q_f32(oi + d0 +  0, vcvt_f32_f16(vget_low_f16(b0)));
                        vst1q_f32(oi + d0 +  4, vcvt_f32_f16(vget_high_f16(b0)));
                        vst1q_f32(oi + d0 +  8, vcvt_f32_f16(vget_low_f16(b1)));
                        vst1q_f32(oi + d0 + 12, vcvt_f32_f16(vget_high_f16(b1)));
                    }
#else
                    for (int d0 = 0; d0 < D; d0 += 8) {
                        float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
                        for (int kjj = 0; kjj < j_len; ++kjj) {
                            if (s[kjj] == 0.0f) continue;
                            const float32x4_t vp = vdupq_n_f32(s[kjj] * inv_s);
                            const float16_t * vj = (const float16_t *)(v_head + (size_t)(j_lo + kjj) * nbv1) + d0;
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
    });
}

struct NormSpec { const float * x; size_t x_stride; const float * w; float eps; };

static void apply_rope_row_neon(const float * src, float * dst, int n_heads, int head_dim, int n_dims, int mode,
                                const float * cos_t, const float * sin_t) {
    const int half = n_dims / 2;
    for (int h = 0; h < n_heads; ++h) {
        const float * sp = src + (size_t) h * head_dim;
        float * dp = dst + (size_t) h * head_dim;
        if (mode == GGML_ROPE_TYPE_NEOX) {
            int i = 0;
            for (; i + 4 <= half; i += 4) {
                float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
                float32x4_t x0 = vld1q_f32(sp + i),   x1 = vld1q_f32(sp + half + i);
                vst1q_f32(dp + i,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
                vst1q_f32(dp + half + i, vfmaq_f32(vmulq_f32(x1, c), x0, s));
            }
            for (; i < half; ++i) {
                float x0 = sp[i], x1 = sp[half + i], c = cos_t[i], s = sin_t[i];
                dp[i]        = x0 * c - x1 * s;
                dp[half + i] = x0 * s + x1 * c;
            }
        } else {
            int i = 0;
            for (; i + 4 <= half; i += 4) {
                float32x4_t c = vld1q_f32(cos_t + i), s = vld1q_f32(sin_t + i);
                float32x4x2_t x = vld2q_f32(sp + 2 * i);
                float32x4x2_t y;
                y.val[0] = vfmsq_f32(vmulq_f32(x.val[0], c), x.val[1], s);
                y.val[1] = vfmaq_f32(vmulq_f32(x.val[1], c), x.val[0], s);
                vst2q_f32(dp + 2 * i, y);
            }
            for (; i < half; ++i) {
                float x0 = sp[2 * i], x1 = sp[2 * i + 1], c = cos_t[i], s = sin_t[i];
                dp[2 * i]     = x0 * c - x1 * s;
                dp[2 * i + 1] = x0 * s + x1 * c;
            }
        }
        if (dst != src && n_dims < head_dim) {
            memcpy(dp + n_dims, sp + n_dims, (size_t)(head_dim - n_dims) * sizeof(float));
        }
    }
}

static void fill_rope_cos_sin(const ggml_tensor * rope, int32_t pos_val, float * cos_t, float * sin_t) {
    const int n_dims = ggml_get_op_params_i32(rope, 1);
    float freq_base = 10000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    memcpy(&freq_base,   (const int32_t *) rope->op_params + 5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params + 6, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params + 8, sizeof(float));
    const float * ff = (rope->src[2] && rope->src[2]->data) ? (const float *) rope->src[2]->data : nullptr;
    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_dims);
    float theta = (float) pos_val * freq_scale;
    const int half = n_dims / 2;
    for (int i = 0; i < half; ++i) {
        float ang = ff ? (theta / ff[i]) : theta;
        cos_t[i] = std::cos(ang) * attn_factor;
        sin_t[i] = std::sin(ang) * attn_factor;
        theta *= theta_scale;
    }
}

static void execute_rope_standalone(RknpuState & st, const ggml_tensor * op, int nthr) {
    const int head_dim = (int) op->ne[0], n_heads = (int) op->ne[1], M = (int) op->ne[2];
    const int n_dims = ggml_get_op_params_i32(op, 1), mode = ggml_get_op_params_i32(op, 2);
    const int half = n_dims / 2;
    const int32_t * pos = (const int32_t *) op->src[1]->data;
    int32_t max_p = -1;
    for (int r = 0; r < M; ++r) if (pos[r] > max_p) max_p = pos[r];
    if (max_p >= 0 && max_p < 131072) st.ensure_rope_table(op, max_p);
    const float * src = (const float *) op->src[0]->data;
    float * dst = (float *) op->data;
    const size_t s_tok = op->src[0]->nb[2] / sizeof(float), d_tok = op->nb[2] / sizeof(float);
    const int nw = (M > 1 && (size_t) M * n_heads * head_dim >= 16384) ? std::min(nthr, M) : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int r0 = M * tid / n_w, r1 = M * (tid + 1) / n_w;
        std::vector<float> cos_t, sin_t;
        for (int r = r0; r < r1; ++r) {
            const float * cp, * sp;
            if (pos[r] >= 0 && (size_t)(pos[r] + 1) * half <= st.rope_cos.size()) {
                cp = st.rope_cos.data() + (size_t) pos[r] * half;
                sp = st.rope_sin.data() + (size_t) pos[r] * half;
            } else {
                cos_t.resize(half); sin_t.resize(half);
                fill_rope_cos_sin(op, pos[r], cos_t.data(), sin_t.data());
                cp = cos_t.data(); sp = sin_t.data();
            }
            apply_rope_row_neon(src + (size_t) r * s_tok, dst + (size_t) r * d_tok,
                                n_heads, head_dim, n_dims, mode, cp, sp);
        }
    });
}

static void execute_rms_norm_standalone(const ggml_tensor * op, const ggml_tensor * mul_w, ggml_tensor * dst_t, int nthr) {
    const int K = (int) op->ne[0], M = (int) ggml_nrows(op);
    float eps = 0.0f; memcpy(&eps, op->op_params, sizeof(float));
    const float * src = (const float *) op->src[0]->data;
    const float * w   = mul_w ? (const float *) mul_w->data : nullptr;
    float * dst       = (float *) dst_t->data;
    const int nw = (M > 1 && (size_t) M * K >= 16384) ? std::min(nthr, M) : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int r0 = M * tid / n_w, r1 = M * (tid + 1) / n_w;
        for (int r = r0; r < r1; ++r) {
            const float * xr = src + (size_t) r * K;
            float * dr = dst + (size_t) r * K;
            float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 8 <= K; i += 8) {
                float32x4_t x0 = vld1q_f32(xr + i), x1 = vld1q_f32(xr + i + 4);
                vsum0 = vfmaq_f32(vsum0, x0, x0);   vsum1 = vfmaq_f32(vsum1, x1, x1);
            }
            float sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
            for (; i < K; ++i) sum += xr[i] * xr[i];
            const float inv_r = 1.0f / std::sqrt(sum / (float) K + eps);
            const float32x4_t vir = vdupq_n_f32(inv_r);
            i = 0;
            if (w) {
                for (; i + 4 <= K; i += 4) vst1q_f32(dr + i, vmulq_f32(vmulq_f32(vld1q_f32(xr + i), vir), vld1q_f32(w + i)));
                for (; i < K; ++i) dr[i] = (xr[i] * inv_r) * w[i];
            } else {
                for (; i + 4 <= K; i += 4) vst1q_f32(dr + i, vmulq_f32(vld1q_f32(xr + i), vir));
                for (; i < K; ++i) dr[i] = xr[i] * inv_r;
            }
        }
    });
}

template <bool HasBias, bool HasRes>
static inline void dequant_sdk4_col(const int32_t * const * srcs, int nk, const float sa_k[16][4],
                                    const float * ws, const float * bias, float * const drow[4],
                                    const float * const rrow[4], int loc, int c) {
    const float32x4_t vw = vld1q_f32(ws);
    float32x4_t vb = vdupq_n_f32(0.0f);
    if constexpr (HasBias) vb = vld1q_f32(bias);
    float32x4_t a0, a1, a2, a3;
    if (nk == 1) {
        const int32_t * s0 = srcs[0];
        a0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  0)), vdupq_n_f32(sa_k[0][0]));
        a1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  4)), vdupq_n_f32(sa_k[0][1]));
        a2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  8)), vdupq_n_f32(sa_k[0][2]));
        a3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 12)), vdupq_n_f32(sa_k[0][3]));
    } else if (nk == 3) {
        const int32_t * s0 = srcs[0], * s1 = srcs[1], * s2 = srcs[2];
        a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  0)), vdupq_n_f32(sa_k[0][0])),
                                 vcvtq_f32_s32(vld1q_s32(s1 +  0)), vdupq_n_f32(sa_k[1][0])),
                       vcvtq_f32_s32(vld1q_s32(s2 +  0)), vdupq_n_f32(sa_k[2][0]));
        a1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  4)), vdupq_n_f32(sa_k[0][1])),
                                 vcvtq_f32_s32(vld1q_s32(s1 +  4)), vdupq_n_f32(sa_k[1][1])),
                       vcvtq_f32_s32(vld1q_s32(s2 +  4)), vdupq_n_f32(sa_k[2][1]));
        a2 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 +  8)), vdupq_n_f32(sa_k[0][2])),
                                 vcvtq_f32_s32(vld1q_s32(s1 +  8)), vdupq_n_f32(sa_k[1][2])),
                       vcvtq_f32_s32(vld1q_s32(s2 +  8)), vdupq_n_f32(sa_k[2][2]));
        a3 = vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(s0 + 12)), vdupq_n_f32(sa_k[0][3])),
                                 vcvtq_f32_s32(vld1q_s32(s1 + 12)), vdupq_n_f32(sa_k[1][3])),
                       vcvtq_f32_s32(vld1q_s32(s2 + 12)), vdupq_n_f32(sa_k[2][3]));
    } else {
        a0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] +  0)), vdupq_n_f32(sa_k[0][0]));
        a1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] +  4)), vdupq_n_f32(sa_k[0][1]));
        a2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] +  8)), vdupq_n_f32(sa_k[0][2]));
        a3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(srcs[0] + 12)), vdupq_n_f32(sa_k[0][3]));
        for (int k = 1; k < nk; ++k) {
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vld1q_s32(srcs[k] +  0)), vdupq_n_f32(sa_k[k][0]));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vld1q_s32(srcs[k] +  4)), vdupq_n_f32(sa_k[k][1]));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vld1q_s32(srcs[k] +  8)), vdupq_n_f32(sa_k[k][2]));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vld1q_s32(srcs[k] + 12)), vdupq_n_f32(sa_k[k][3]));
        }
    }
    a0 = vmulq_f32(a0, vw); a1 = vmulq_f32(a1, vw); a2 = vmulq_f32(a2, vw); a3 = vmulq_f32(a3, vw);
    if constexpr (HasBias) { a0 = vaddq_f32(a0, vb); a1 = vaddq_f32(a1, vb); a2 = vaddq_f32(a2, vb); a3 = vaddq_f32(a3, vb); }
    if constexpr (HasRes) {
        a0 = vaddq_f32(a0, vld1q_f32(rrow[0] + loc + c)); a1 = vaddq_f32(a1, vld1q_f32(rrow[1] + loc + c));
        a2 = vaddq_f32(a2, vld1q_f32(rrow[2] + loc + c)); a3 = vaddq_f32(a3, vld1q_f32(rrow[3] + loc + c));
    }
    vst1q_f32(drow[0] + loc + c, a0); vst1q_f32(drow[1] + loc + c, a1);
    vst1q_f32(drow[2] + loc + c, a2); vst1q_f32(drow[3] + loc + c, a3);
}

static inline void dequant_sdk4_span(const int32_t * c_base, const std::vector<std::vector<PartSlice>> & slices,
                                     int ri, int nk, size_t pi, int mr, int rb, int poff, int len,
                                     const float sa_k[16][4], const float * ws, const float * bias,
                                     float * const drow[4], const float * const rrow[4], int loc) {
    const bool has_bias = (bias != nullptr), has_res = (rrow[0] != nullptr);
    const int32_t * kptrs[16];
    int c = 0;
    // Handle any non-4-aligned leading columns cleanly (rare, e.g. odd N in test-backend-ops).
    for (; c < len && ((poff + c) & 3) != 0; ++c) {
        const int col_s = poff + c;
        const size_t off_el = ((size_t)(col_s >> 2) * mr + rb) * 4 + (col_s & 3);
        for (int l = 0; l < 4; ++l) {
            float acc = 0.0f;
            for (int ki = 0; ki < nk; ++ki) {
                const auto & psk = slices[(size_t) ri * nk + ki][pi];
                acc += (float) c_base[psk.c_off + off_el + (size_t) l * 4] * sa_k[ki][l];
            }
            float v = acc * ws[c];
            if (has_bias) v += bias[loc + c];
            if (has_res)  v += rrow[l][loc + c];
            drow[l][loc + c] = v;
        }
    }
    for (; c + 4 <= len; c += 4) {
        const size_t blk_off = ((size_t)((poff + c) >> 2) * mr + rb) * 4;
        for (int ki = 0; ki < nk; ++ki) {
            const auto & psk = slices[(size_t) ri * nk + ki][pi];
            kptrs[ki] = c_base + psk.c_off + blk_off;
        }
        if (has_bias) {
            if (has_res) dequant_sdk4_col<true,  true >(kptrs, nk, sa_k, ws + c, bias + loc + c, drow, rrow, loc, c);
            else         dequant_sdk4_col<true,  false>(kptrs, nk, sa_k, ws + c, bias + loc + c, drow, rrow, loc, c);
        } else {
            if (has_res) dequant_sdk4_col<false, true >(kptrs, nk, sa_k, ws + c, nullptr,        drow, rrow, loc, c);
            else         dequant_sdk4_col<false, false>(kptrs, nk, sa_k, ws + c, nullptr,        drow, rrow, loc, c);
        }
    }
    for (; c < len; ++c) {
        const int col_s = poff + c;
        const size_t off_el = ((size_t)(col_s >> 2) * mr + rb) * 4 + (col_s & 3);
        for (int l = 0; l < 4; ++l) {
            float acc = 0.0f;
            for (int ki = 0; ki < nk; ++ki) {
                const auto & psk = slices[(size_t) ri * nk + ki][pi];
                acc += (float) c_base[psk.c_off + off_el + (size_t) l * 4] * sa_k[ki][l];
            }
            float v = acc * ws[c];
            if (has_bias) v += bias[loc + c];
            if (has_res)  v += rrow[l][loc + c];
            drow[l][loc + c] = v;
        }
    }
}

static void quantize_input(const float * x_all, size_t stride, int r_base, int mc, int K,
                           const std::vector<KTile> & ktiles, const std::vector<size_t> & a_off,
                           int8_t * a_base, float * scales_a, int nthr, const NormSpec * norm = nullptr,
                           bool sdk = false, int max_m = 128) {
    if (sdk) {
        const int n_blk = mc / 4;
        const int nw = (n_blk > 1 && (size_t) mc * K >= 16384) ? std::min(nthr, n_blk) : 1;
        // 4-row-batched 16-ch blocked SDK layout (k_pad/16, mr, 16): writes 64 contiguous bytes
        // (1 full cache line) per 16-col block and cleans immediately while L1D-hot.
        rknpu_pool().run(nw, [&](int tid, int n_w) {
            const int b0 = n_blk * tid / n_w, b1 = n_blk * (tid + 1) / n_w;
            for (int blk = b0; blk < b1; ++blk) {
                const int r_abs = blk * 4;
                const int ri = r_abs / max_m, r0 = ri * max_m;
                const int mr = std::min(max_m, mc - r0), rb = r_abs - r0;
                const float * xr[4];
                float eff[4];
                for (int l = 0; l < 4; ++l) {
                    if (norm) {
                        xr[l] = norm->x + (size_t)(r_base + r_abs + l) * norm->x_stride;
                        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
                        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
                        const float32x4_t zero = vdupq_n_f32(0.0f);
                        int i = 0;
                        for (; i + 8 <= K; i += 8) {
                            float32x4_t x0 = vld1q_f32(xr[l] + i),     x1 = vld1q_f32(xr[l] + i + 4);
                            float32x4_t w0 = vld1q_f32(norm->w + i),   w1 = vld1q_f32(norm->w + i + 4);
                            vsum0 = vfmaq_f32(vsum0, x0, x0);          vsum1 = vfmaq_f32(vsum1, x1, x1);
                            float32x4_t a0 = vabsq_f32(vmulq_f32(x0, w0)), a1 = vabsq_f32(vmulq_f32(x1, w1));
                            a0 = vbslq_f32(vmvnq_u32(vceqq_f32(a0, a0)), zero, a0);
                            a1 = vbslq_f32(vmvnq_u32(vceqq_f32(a1, a1)), zero, a1);
                            vmax0 = vmaxq_f32(vmax0, a0);              vmax1 = vmaxq_f32(vmax1, a1);
                        }
                        float sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
                        float lxw = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
                        for (; i < K; ++i) {
                            float x = xr[l][i]; sum += x * x;
                            float a = std::fabs(x * norm->w[i]); if (a > lxw) lxw = a;
                        }
                        float inv_r = 1.0f / std::sqrt(sum / (float) K + norm->eps);
                        float sc = std::max((lxw * inv_r) / 127.0f, 1e-8f);
                        scales_a[r_abs + l] = sc;
                        eff[l] = inv_r / sc;
                    } else {
                        xr[l] = x_all + (size_t)(r_base + r_abs + l) * stride;
                        float sc = std::max(row_amax_neon(xr[l], K) / 127.0f, 1e-8f);
                        scales_a[r_abs + l] = sc;
                        eff[l] = 1.0f / sc;
                    }
                }
                const float32x4_t ve0 = vdupq_n_f32(eff[0]), ve1 = vdupq_n_f32(eff[1]);
                const float32x4_t ve2 = vdupq_n_f32(eff[2]), ve3 = vdupq_n_f32(eff[3]);
                for (size_t ki = 0; ki < ktiles.size(); ++ki) {
                    const auto & kt = ktiles[ki];
                    int8_t * a_tile = a_base + a_off[ki] + (size_t) r0 * kt.k_pad;
                    const float * wk = norm ? (norm->w + kt.k_off) : nullptr;
                    for (int c = 0; c < kt.k_pad; c += 16) {
                        int8_t * dst64 = a_tile + ((size_t)(c >> 4) * mr + rb) * 16;
                        if (c + 16 <= kt.k_len) {
                            if (wk) {
                                const float32x4_t w0 = vld1q_f32(wk + c +  0), w1 = vld1q_f32(wk + c +  4);
                                const float32x4_t w2 = vld1q_f32(wk + c +  8), w3 = vld1q_f32(wk + c + 12);
                                const float32x4_t vs[4] = { ve0, ve1, ve2, ve3 };
                                for (int l = 0; l < 4; ++l) {
                                    const float * xk = xr[l] + kt.k_off + c;
                                    vst1q_s8(dst64 + l * 16, pack_s32x16_to_s8x16(
                                        vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk +  0), w0), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk +  4), w1), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk +  8), w2), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vld1q_f32(xk + 12), w3), vs[l]))));
                                }
                            } else {
                                const float32x4_t vs[4] = { ve0, ve1, ve2, ve3 };
                                for (int l = 0; l < 4; ++l) {
                                    const float * xk = xr[l] + kt.k_off + c;
                                    vst1q_s8(dst64 + l * 16, pack_s32x16_to_s8x16(
                                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk +  0), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk +  4), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk +  8), vs[l])),
                                        vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xk + 12), vs[l]))));
                                }
                            }
                        } else if (c < kt.k_len) {
                            const int rem = kt.k_len - c;
                            for (int l = 0; l < 4; ++l) {
                                const float * xk = xr[l] + kt.k_off + c;
                                int8_t * d16 = dst64 + l * 16;
                                for (int j = 0; j < rem; ++j) {
                                    float v = wk ? (xk[j] * wk[c + j]) : xk[j];
                                    d16[j] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyintf(v * eff[l])));
                                }
                                memset(d16 + rem, 0, (size_t)(16 - rem));
                            }
                        } else {
                            memset(dst64, 0, 64);
                        }
                        __asm__ volatile("dc cvac, %0" :: "r"(dst64) : "memory");
                    }
                }
            }
        });
        return;
    }
    const int nw = (mc > 1 && (size_t) mc * K >= 16384) ? std::min(nthr, mc) : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int r0 = mc * tid / n_w, r1 = mc * (tid + 1) / n_w;
        for (int r = r0; r < r1; ++r) {
            if (norm) {
                const float * xr = norm->x + (size_t)(r_base + r) * norm->x_stride;
                scales_a[r] = qz_row_norm_neon(xr, norm->w, norm->eps, K, ktiles, a_off, a_base, r);
            } else {
                const float * xr = x_all + (size_t)(r_base + r) * stride;
                float sc = std::max(row_amax_neon(xr, K) / 127.0f, 1e-8f), inv = 1.0f / sc;
                scales_a[r] = sc;
                for (size_t ki = 0; ki < ktiles.size(); ++ki) {
                    qz_slice_neon(xr + ktiles[ki].k_off, ktiles[ki].k_len, ktiles[ki].k_pad, inv,
                                  a_base + a_off[ki] + (size_t) r * ktiles[ki].k_pad);
                }
            }
            // Clean this thread's freshly written L1-hot activation rows directly to DRAM.
            for (size_t ki = 0; ki < ktiles.size(); ++ki) {
                cache_range_nodsb<false>(a_base + a_off[ki] + (size_t) r * ktiles[ki].k_pad, (size_t) ktiles[ki].k_pad);
            }
        }
    });
}

static void dequant_item(RknpuState & st, const int32_t * c_base, const ItemLayout & il, const float * ws, const float * bias,
                         const float * res_all, size_t res_stride, const float * scales_a, bool per_ktile_scale,
                         float * dst_all, size_t dst_stride, int r_base, int mc, int nthr,
                         const ggml_tensor * rope = nullptr, bool sdk = false, float out_scale = 1.0f) {
    const int r_n_dims = rope ? ggml_get_op_params_i32(rope, 1) : 0;
    const int r_mode   = rope ? ggml_get_op_params_i32(rope, 2) : 0;
    const int r_hdim   = rope ? (int) rope->ne[0] : 0;
    const int r_nheads = rope ? (int) rope->ne[1] : 0;
    const int r_half   = r_n_dims / 2;
    const int32_t * r_pos = rope ? (const int32_t *) rope->src[1]->data : nullptr;
    if (rope) {
        int32_t max_p = -1;
        for (int r = 0; r < mc; ++r) if (r_pos[r_base + r] > max_p) max_p = r_pos[r_base + r];
        if (max_p >= 0 && max_p < 131072) st.ensure_rope_table(rope, max_p);
    }

    if (sdk) {
        const int n_blk = mc / 4;
        const int nw = (n_blk > 1 && (size_t) mc * il.N >= 16384) ? std::min(nthr, n_blk) : 1;
        rknpu_pool().run(nw, [&](int tid, int n_w) {
            const int b0 = n_blk * tid / n_w, b1 = n_blk * (tid + 1) / n_w;
            std::vector<float> cos_t, sin_t;
            for (int blk = b0; blk < b1; ++blk) {
                const int r_abs = blk * 4;
                const int ri = r_abs / il.max_m, r0 = ri * il.max_m;
                const int mr = std::min(il.max_m, mc - r0), rb = r_abs - r0;
                const auto & sl0 = il.slices[(size_t) ri * il.n_ktiles];
                float sa_k[16][4];
                for (int ki = 0; ki < il.n_ktiles; ++ki)
                    for (int l = 0; l < 4; ++l)
                        sa_k[ki][l] = (per_ktile_scale ? scales_a[ki * mc + r_abs + l] : scales_a[r_abs + l]) * out_scale;
                float * drow[4];
                const float * rrow[4];
                for (int l = 0; l < 4; ++l) {
                    drow[l] = dst_all + (size_t)(r_base + r_abs + l) * dst_stride;
                    rrow[l] = res_all ? (res_all + (size_t)(r_base + r_abs + l) * res_stride) : nullptr;
                }
                for (size_t pi = 0; pi < sl0.size(); ++pi) {
                    const auto & ps0 = sl0[pi];
                    int cols = std::min(ps0.width, il.N - ps0.col_off);
                    if (cols <= 0) continue;
                    dequant_sdk4_span(c_base, il.slices, ri, il.n_ktiles, pi, mr, rb, 0, cols,
                                      sa_k, ws + ps0.col_off, bias, drow, rrow, ps0.col_off);
                }
                if (rope) {
                    for (int l = 0; l < 4; ++l) {
                        int32_t pv = r_pos[r_base + r_abs + l];
                        const float * cp, * sp;
                        if (pv >= 0 && (size_t)(pv + 1) * r_half <= st.rope_cos.size()) {
                            cp = st.rope_cos.data() + (size_t) pv * r_half;
                            sp = st.rope_sin.data() + (size_t) pv * r_half;
                        } else {
                            cos_t.resize(r_half); sin_t.resize(r_half);
                            fill_rope_cos_sin(rope, pv, cos_t.data(), sin_t.data());
                            cp = cos_t.data(); sp = sin_t.data();
                        }
                        apply_rope_row_neon(drow[l], drow[l], r_nheads, r_hdim, r_n_dims, r_mode, cp, sp);
                    }
                }
            }
        });
        return;
    }

    // Parallel decode column-split for wide single-row matmuls (e.g. lm_head N=151936).
    if (mc == 1 && !rope && il.N >= 32768 && nthr > 1) {
        const auto & sl0 = il.slices[0];
        const int n_sl = (int) sl0.size();
        const int nw = std::min(nthr, std::max(1, n_sl));
        float sa_k[16];
        for (int ki = 0; ki < il.n_ktiles; ++ki) sa_k[ki] = (per_ktile_scale ? scales_a[ki] : scales_a[0]) * out_scale;
        float * drow = dst_all + (size_t) r_base * dst_stride;
        const float * rrow = res_all ? (res_all + (size_t) r_base * res_stride) : nullptr;
        rknpu_pool().run(nw, [&](int tid, int n_w) {
            const int p0 = n_sl * tid / n_w, p1 = n_sl * (tid + 1) / n_w;
            const int32_t * kptrs[16];
            for (int pi = p0; pi < p1; ++pi) {
                const auto & ps0 = sl0[pi];
                int cols = std::min(ps0.width, il.N - ps0.col_off);
                if (cols <= 0) continue;
                for (int ki = 0; ki < il.n_ktiles; ++ki) kptrs[ki] = c_base + il.slices[(size_t) ki][pi].c_off;
                dequant_neon(kptrs, il.n_ktiles, sa_k, ws + ps0.col_off,
                             bias ? bias + ps0.col_off : nullptr,
                             rrow ? rrow + ps0.col_off : nullptr,
                             drow + ps0.col_off, cols);
            }
        });
        return;
    }

    const int nw = (mc > 1 && (size_t) mc * il.N >= 16384) ? std::min(nthr, mc) : 1;
    rknpu_pool().run(nw, [&](int tid, int n_w) {
        const int r0 = mc * tid / n_w, r1 = mc * (tid + 1) / n_w;
        std::vector<float> cos_t, sin_t;
        for (int r_abs = r0; r_abs < r1; ++r_abs) {
            const int ri = r_abs / il.max_m, r = r_abs % il.max_m;
            const auto & sl0 = il.slices[(size_t) ri * il.n_ktiles];
            float sa_k[16];
            for (int ki = 0; ki < il.n_ktiles; ++ki) sa_k[ki] = (per_ktile_scale ? scales_a[ki * mc + r_abs] : scales_a[r_abs]) * out_scale;
            float * drow = dst_all + (size_t)(r_base + r_abs) * dst_stride;
            const float * rrow = res_all ? (res_all + (size_t)(r_base + r_abs) * res_stride) : nullptr;
            const int32_t * kptrs[16];
            for (size_t pi = 0; pi < sl0.size(); ++pi) {
                const auto & ps0 = sl0[pi];
                int cols = std::min(ps0.width, il.N - ps0.col_off);
                if (cols <= 0) continue;
                for (int ki = 0; ki < il.n_ktiles; ++ki) {
                    const auto & psk = il.slices[(size_t) ri * il.n_ktiles + ki][pi];
                    kptrs[ki] = c_base + psk.c_off + (size_t) r * psk.width;
                }
                dequant_neon(kptrs, il.n_ktiles, sa_k, ws + ps0.col_off,
                             bias ? bias + ps0.col_off : nullptr,
                             rrow ? rrow + ps0.col_off : nullptr,
                             drow + ps0.col_off, cols);
            }
            if (rope) {
                int32_t pv = r_pos[r_base + r_abs];
                const float * cp, * sp;
                if (pv >= 0 && (size_t)(pv + 1) * r_half <= st.rope_cos.size()) {
                    cp = st.rope_cos.data() + (size_t) pv * r_half;
                    sp = st.rope_sin.data() + (size_t) pv * r_half;
                } else {
                    cos_t.resize(r_half); sin_t.resize(r_half);
                    fill_rope_cos_sin(rope, pv, cos_t.data(), sin_t.data());
                    cp = cos_t.data(); sp = sin_t.data();
                }
                apply_rope_row_neon(drow, drow, r_nheads, r_hdim, r_n_dims, r_mode, cp, sp);
            }
        }
    });
}

// Fused FFN: merged gate+up (1 weight, 3 tasks decode / 6 tasks prefill) -> L1-resident per-K-tile
// 16-col NEON SwiGLU + quantize directly into down's A scratch -> down submit (+ optional norm/scale/residual).
static bool execute_fused_ffn(RknpuState & st, const ggml_tensor * x, const PackedWeight * pw_gu,
                              int N_ff, const PackedWeight * pw_d, ggml_tensor * dst_out,
                              const NormSpec * norm, const ggml_tensor * res, float out_scale = 1.0f) {
    const int M = (int) x->ne[1], K_in = (int) x->ne[0];
    const int dom = pw_gu->domain, nthr = rknpu_nthreads();
    const int mc_step = (pw_gu->ktiles[0].k_pad <= 2048) ? 128 : 64;
    const std::vector<const PackedWeight *> gw = { pw_gu }, dw = { pw_d };

    std::vector<float> sc_in, sc_mid;
    for (int r_base = 0; r_base < M; r_base += mc_step) {
        const int mc = std::min(mc_step, M - r_base);
        ChainedPlan * p_gu = st.get_plan(mc, dom, gw);
        ChainedPlan * p_dn = st.get_plan(mc, dom, dw);
        p_gu = st.get_plan(mc, dom, gw); // re-fetch if p_dn grew scratch
        if (!p_gu || !p_dn || p_gu->items[0].n_ktiles != 1 || p_gu->items[0].n_rtiles != 1) return false;

        const int n_kt = (int) pw_d->ktiles.size();
        sc_in.resize(mc); sc_mid.resize((size_t) n_kt * mc);
        int8_t * a_base = (int8_t *) st.scratch_a[dom].ptr;
        const int32_t * c_base = (const int32_t *) st.scratch_c[dom].ptr;

        quantize_input((const float *) x->data, x->nb[1] / sizeof(float), r_base, mc, K_in,
                       pw_gu->ktiles, p_gu->a_off, a_base, sc_in.data(), nthr, norm, p_gu->sdk, p_gu->items[0].max_m);
        if (!st.run_plan(*p_gu, nthr, /*need_clean=*/false)) return false;

        const auto & sl = p_gu->items[0].slices[0];
        const float * wg = pw_gu->scales.data(), * wu = pw_gu->scales.data() + N_ff;

        // Intersect gate ([0, N_ff)) and up ([N_ff, 2*N_ff)) PartSlices per K-tile into contiguous spans.
        struct FfnSpan { int col_off, len; size_t g_base, u_base; int g_stride, u_stride; size_t g_sdk_base, u_sdk_base; };
        std::vector<std::vector<FfnSpan>> kt_spans(n_kt);
        auto find_slice = [&](int col) -> const PartSlice & {
            for (const auto & ps : sl) if (col >= ps.col_off && col < ps.col_off + ps.width) return ps;
            return sl.back();
        };
        for (int ki = 0; ki < n_kt; ++ki) {
            const auto & kt = pw_d->ktiles[ki];
            for (int c = kt.k_off; c < kt.k_off + kt.k_len; ) {
                const PartSlice & pg = find_slice(c), & pu = find_slice(N_ff + c);
                int c_end = std::min(kt.k_off + kt.k_len, std::min(pg.col_off + pg.width, pu.col_off + pu.width - N_ff));
                kt_spans[ki].push_back({ c, c_end - c,
                    pg.c_off + (size_t)(c - pg.col_off), pu.c_off + (size_t)(N_ff + c - pu.col_off),
                    pg.width, pu.width,
                    pg.c_off + (size_t)((c - pg.col_off) >> 2) * mc * 4,
                    pu.c_off + (size_t)((N_ff + c - pu.col_off) >> 2) * mc * 4 });
                c = c_end;
            }
        }

        if (p_gu->sdk) {
            const int dn_max_m = p_dn->items[0].max_m;
            const int n_blk = mc / 4;
            const int nw = (n_blk > 1 && (size_t) mc * N_ff >= 16384) ? std::min(nthr, n_blk) : 1;
            rknpu_pool().run(nw, [&](int tid, int n_w) {
                const int b0 = n_blk * tid / n_w, b1 = n_blk * (tid + 1) / n_w;
                alignas(16) float act4[4][K_TILE];
                for (int blk = b0; blk < b1; ++blk) {
                    const int r0 = blk * 4;
                    const int ri_dn = r0 / dn_max_m, r0_dn = ri_dn * dn_max_m;
                    const int mr_dn = std::min(dn_max_m, mc - r0_dn), rb_dn = r0 - r0_dn;
                    const float32x4_t vsa0 = vdupq_n_f32(sc_in[r0 + 0]), vsa1 = vdupq_n_f32(sc_in[r0 + 1]);
                    const float32x4_t vsa2 = vdupq_n_f32(sc_in[r0 + 2]), vsa3 = vdupq_n_f32(sc_in[r0 + 3]);
                    for (int ki = 0; ki < n_kt; ++ki) {
                        const auto & kt = pw_d->ktiles[ki];
                        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
                        float32x4_t vm2 = vdupq_n_f32(0.0f), vm3 = vdupq_n_f32(0.0f);
                        for (const auto & sp : kt_spans[ki]) {
                            const int32_t * pg = c_base + sp.g_sdk_base + (size_t) r0 * 4;
                            const int32_t * pu = c_base + sp.u_sdk_base + (size_t) r0 * 4;
                            const float * pwg = wg + sp.col_off, * pwu = wu + sp.col_off;
                            const int c_off = sp.col_off - kt.k_off;
                            const size_t step = (size_t) mc * 4;
                            for (int j = 0; j < sp.len; j += 4, pg += step, pu += step) {
                                __builtin_prefetch(pg + step * 4, 0, 0);
                                __builtin_prefetch(pu + step * 4, 0, 0);
                                const float32x4_t vw_g = vld1q_f32(pwg + j), vw_u = vld1q_f32(pwu + j);
                                float32x4_t g0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg +  0)), vmulq_f32(vsa0, vw_g));
                                float32x4_t u0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu +  0)), vw_u);
                                float32x4_t g1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg +  4)), vmulq_f32(vsa1, vw_g));
                                float32x4_t u1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu +  4)), vw_u);
                                float32x4_t g2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg +  8)), vmulq_f32(vsa2, vw_g));
                                float32x4_t u2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu +  8)), vw_u);
                                float32x4_t g3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pg + 12)), vmulq_f32(vsa3, vw_g));
                                float32x4_t u3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(pu + 12)), vw_u);
                                float32x4_t s0, s1, s2, s3;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                                silu_mul_f32x8(g0, u0, g1, u1, s0, s1);
                                silu_mul_f32x8(g2, u2, g3, u3, s2, s3);
#else
                                s0 = silu_mul_f32x4(g0, u0); s1 = silu_mul_f32x4(g1, u1);
                                s2 = silu_mul_f32x4(g2, u2); s3 = silu_mul_f32x4(g3, u3);
#endif
                                vst1q_f32(act4[0] + c_off + j, s0); vst1q_f32(act4[1] + c_off + j, s1);
                                vst1q_f32(act4[2] + c_off + j, s2); vst1q_f32(act4[3] + c_off + j, s3);
                                vm0 = vmaxq_f32(vm0, vabsq_f32(s0)); vm1 = vmaxq_f32(vm1, vabsq_f32(s1));
                                vm2 = vmaxq_f32(vm2, vabsq_f32(s2)); vm3 = vmaxq_f32(vm3, vabsq_f32(s3));
                            }
                        }
                        const float mv[4] = { vmaxvq_f32(vm0), vmaxvq_f32(vm1), vmaxvq_f32(vm2), vmaxvq_f32(vm3) };
                        float inv_q[4];
                        for (int l = 0; l < 4; ++l) {
                            float sc = std::max((mv[l] * sc_in[r0 + l]) / 127.0f, 1e-8f);
                            sc_mid[(size_t) ki * mc + r0 + l] = sc;
                            inv_q[l] = sc_in[r0 + l] / sc;
                        }
                        if (p_dn->sdk) {
                            int8_t * a_tile = a_base + p_dn->a_off[ki] + (size_t) r0_dn * kt.k_pad;
                            const float32x4_t vi[4] = { vdupq_n_f32(inv_q[0]), vdupq_n_f32(inv_q[1]), vdupq_n_f32(inv_q[2]), vdupq_n_f32(inv_q[3]) };
                            for (int c = 0; c < kt.k_pad; c += 16) {
                                int8_t * dst64 = a_tile + ((size_t)(c >> 4) * mr_dn + rb_dn) * 16;
                                if (c + 16 <= kt.k_len) {
                                    for (int l = 0; l < 4; ++l) {
                                        const float * ar = act4[l] + c;
                                        vst1q_s8(dst64 + l * 16, pack_s32x16_to_s8x16(
                                            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar +  0), vi[l])),
                                            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar +  4), vi[l])),
                                            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar +  8), vi[l])),
                                            vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar + 12), vi[l]))));
                                    }
                                } else if (c < kt.k_len) {
                                    const int rem = kt.k_len - c;
                                    for (int l = 0; l < 4; ++l) {
                                        int8_t * d16 = dst64 + l * 16;
                                        for (int jj = 0; jj < rem; ++jj)
                                            d16[jj] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyintf(act4[l][c + jj] * inv_q[l])));
                                        memset(d16 + rem, 0, (size_t)(16 - rem));
                                    }
                                } else {
                                    memset(dst64, 0, 64);
                                }
                                __asm__ volatile("dc cvac, %0" :: "r"(dst64) : "memory");
                            }
                        } else {
                            for (int l = 0; l < 4; ++l) {
                                int8_t * a_row = a_base + p_dn->a_off[ki] + (size_t)(r0 + l) * kt.k_pad;
                                qz_slice_neon(act4[l], kt.k_len, kt.k_pad, inv_q[l], a_row);
                                cache_range_nodsb<false>(a_row, (size_t) kt.k_pad);
                            }
                        }
                    }
                }
            });
        } else {
            auto run_one_kt = [&](int r, int ki, float * act) {
                const float32x4_t vsa = vdupq_n_f32(sc_in[r]);
                const auto & kt = pw_d->ktiles[ki];
                float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
                float amax = 0.0f;
                for (const auto & sp : kt_spans[ki]) {
                    const int32_t * sg = c_base + sp.g_base + (size_t) r * sp.g_stride;
                    const int32_t * su = c_base + sp.u_base + (size_t) r * sp.u_stride;
                    const float * pwg = wg + sp.col_off, * pwu = wu + sp.col_off;
                    float * dst_a = act + (sp.col_off - kt.k_off);
                    int j = 0;
                    // Factor positive sc_in[r] out of `u` (applied once to sc_mid below -> saves 4 vmuls/16).
                    for (; j + 16 <= sp.len; j += 16) {
                        __builtin_prefetch(sg + j + 64, 0, 0);
                        __builtin_prefetch(su + j + 64, 0, 0);
                        float32x4_t g0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sg + j +  0)), vmulq_f32(vsa, vld1q_f32(pwg + j +  0)));
                        float32x4_t u0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(su + j +  0)), vld1q_f32(pwu + j +  0));
                        float32x4_t g1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sg + j +  4)), vmulq_f32(vsa, vld1q_f32(pwg + j +  4)));
                        float32x4_t u1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(su + j +  4)), vld1q_f32(pwu + j +  4));
                        float32x4_t g2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sg + j +  8)), vmulq_f32(vsa, vld1q_f32(pwg + j +  8)));
                        float32x4_t u2 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(su + j +  8)), vld1q_f32(pwu + j +  8));
                        float32x4_t g3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sg + j + 12)), vmulq_f32(vsa, vld1q_f32(pwg + j + 12)));
                        float32x4_t u3 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(su + j + 12)), vld1q_f32(pwu + j + 12));
                        float32x4_t s0, s1, s2, s3;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        silu_mul_f32x8(g0, u0, g1, u1, s0, s1);
                        silu_mul_f32x8(g2, u2, g3, u3, s2, s3);
#else
                        s0 = silu_mul_f32x4(g0, u0); s1 = silu_mul_f32x4(g1, u1);
                        s2 = silu_mul_f32x4(g2, u2); s3 = silu_mul_f32x4(g3, u3);
#endif
                        vst1q_f32(dst_a + j +  0, s0); vst1q_f32(dst_a + j +  4, s1);
                        vst1q_f32(dst_a + j +  8, s2); vst1q_f32(dst_a + j + 12, s3);
                        vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vabsq_f32(s0), vabsq_f32(s1)));
                        vmax1 = vmaxq_f32(vmax1, vmaxq_f32(vabsq_f32(s2), vabsq_f32(s3)));
                    }
                    for (; j + 4 <= sp.len; j += 4) {
                        float32x4_t g = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sg + j)), vmulq_f32(vsa, vld1q_f32(pwg + j)));
                        float32x4_t u = vmulq_f32(vcvtq_f32_s32(vld1q_s32(su + j)), vld1q_f32(pwu + j));
                        float32x4_t s = silu_mul_f32x4(g, u);
                        vst1q_f32(dst_a + j, s);
                        vmax0 = vmaxq_f32(vmax0, vabsq_f32(s));
                    }
                    for (; j < sp.len; ++j) {
                        float g = (float) sg[j] * sc_in[r] * pwg[j], u = (float) su[j] * pwu[j];
                        float s = (g / (1.0f + std::exp(-g))) * u;
                        dst_a[j] = s;
                        amax = std::max(amax, std::fabs(s));
                    }
                }
                float max_val = std::max(amax, vmaxvq_f32(vmaxq_f32(vmax0, vmax1)));
                float sc = std::max((max_val * sc_in[r]) / 127.0f, 1e-8f);
                sc_mid[(size_t) ki * mc + r] = sc;
                int8_t * a_row = a_base + p_dn->a_off[ki] + (size_t) r * kt.k_pad;
                qz_slice_neon(act, kt.k_len, kt.k_pad, sc_in[r] / sc, a_row);
                cache_range_nodsb<false>(a_row, (size_t) kt.k_pad);
            };
            if (false && mc == 1 && n_kt > 1 && nthr > 1) {
                // Parallel decode SwiGLU across K-tiles (e.g. 3 K-tiles on 3 big cores!).
                rknpu_pool().run(std::min(nthr, n_kt), [&](int tid, int n_w) {
                    alignas(16) float act[K_TILE];
                    for (int ki = tid; ki < n_kt; ki += n_w) run_one_kt(0, ki, act);
                });
            } else {
                const int nw = (mc > 1 && (size_t) mc * N_ff >= 16384) ? std::min(nthr, mc) : 1;
                rknpu_pool().run(nw, [&](int tid, int n_w) {
                    const int r0 = mc * tid / n_w, r1 = mc * (tid + 1) / n_w;
                    alignas(16) float act[K_TILE];
                    for (int r = r0; r < r1; ++r)
                        for (int ki = 0; ki < n_kt; ++ki) run_one_kt(r, ki, act);
                });
            }
        }

        if (!st.run_plan(*p_dn, nthr, /*need_clean=*/false)) return false;
        dequant_item(st, c_base, p_dn->items[0], pw_d->scales.data(), nullptr,
                     res ? (const float *) res->data : nullptr, res ? res->nb[1] / sizeof(float) : 0,
                     sc_mid.data(), true, (float *) dst_out->data, dst_out->nb[1] / sizeof(float), r_base, mc, nthr, nullptr, p_dn->sdk, out_scale);
    }
    return true;
}

static inline void store_f16_row_neon(const float * src, float16_t * dst, int n) {
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        vst1_f16(dst + c + 0, vcvt_f16_f32(vld1q_f32(src + c + 0)));
        vst1_f16(dst + c + 4, vcvt_f16_f32(vld1q_f32(src + c + 4)));
    }
    for (; c + 4 <= n; c += 4) vst1_f16(dst + c, vcvt_f16_f32(vld1q_f32(src + c)));
    for (; c < n; ++c) dst[c] = (float16_t) src[c];
}

struct GroupItem {
    const ggml_tensor * mm, * bias, * res, * rope, * kv_set;
    ggml_tensor * dst;
    int N;
    float out_scale = 1.0f;
};

static bool execute_group(RknpuState & st, const ggml_tensor * src1, const std::vector<GroupItem> & items,
                          const NormSpec * norm) {
    const int M = (int) src1->ne[1], K = (int) src1->ne[0], nthr = rknpu_nthreads();
    int total_n = 0;
    for (const auto & it : items) total_n += it.N;
    const bool merge = (items.size() >= 2 && (M == 1 ? total_n <= 24384 : total_n <= 12288) && total_n >= 96);

    std::vector<const PackedWeight *> gw;
    int dom = 0;
    if (merge) {
        std::vector<const ggml_tensor *> srcs;
        srcs.reserve(items.size());
        for (const auto & it : items) srcs.push_back(it.mm->src[0]);
        const PackedWeight * mpw = st.get_merged_weight(srcs, 0);
        if (!mpw) return false;
        gw.push_back(mpw);
        dom = mpw->domain;
    } else {
        gw.reserve(items.size());
        for (const auto & it : items) {
            const PackedWeight * pw = st.get_weight(it.mm->src[0]);
            if (!pw) return false;
            if (!gw.empty() && pw->domain != dom) return false;
            dom = pw->domain;
            gw.push_back(pw);
        }
    }

    std::vector<float> scales_a;
    for (int r_base = 0; r_base < M; r_base += 128) {
        const int mc = std::min(128, M - r_base);
        ChainedPlan * plan = st.get_plan(mc, dom, gw);
        if (!plan) return false;

        scales_a.resize(mc);
        quantize_input((const float *) src1->data, src1->nb[1] / sizeof(float), r_base, mc, K,
                       gw[0]->ktiles, plan->a_off, (int8_t *) st.scratch_a[dom].ptr, scales_a.data(), nthr, norm,
                       plan->sdk, plan->items[0].max_m);
        if (!st.run_plan(*plan, nthr, /*need_clean=*/false)) return false;

        const int32_t * c_base = (const int32_t *) st.scratch_c[dom].ptr;
        if (merge) {
            const ItemLayout & il = plan->items[0];
            const float * ws = gw[0]->scales.data();
            for (const auto & it : items) if (it.rope) {
                const int32_t * pos = (const int32_t *) it.rope->src[1]->data;
                int32_t max_p = -1;
                for (int r = 0; r < mc; ++r) if (pos[r_base + r] > max_p) max_p = pos[r_base + r];
                if (max_p >= 0 && max_p < 131072) st.ensure_rope_table(it.rope, max_p);
            }
            std::vector<int> item_off(items.size() + 1, 0);
            for (size_t gi = 0; gi < items.size(); ++gi) item_off[gi + 1] = item_off[gi] + items[gi].N;
            auto write_kv = [&](const ggml_tensor * kv, int row_idx, const float * src_row, int n) {
                const ggml_tensor * idx_t = kv->src[1];
                const char * ip = (const char *) idx_t->data + (size_t) row_idx * idx_t->nb[0];
                const int64_t i1 = (idx_t->type == GGML_TYPE_I64) ? *(const int64_t *) ip : (int64_t) *(const int32_t *) ip;
                float16_t * dh = (float16_t *)((char *) kv->data + i1 * kv->nb[1]);
                store_f16_row_neon(src_row, dh, n);
            };
            if (plan->sdk) {
                const int n_blk = mc / 4;
                const int nw = (n_blk > 1 && (size_t) mc * il.N >= 16384) ? std::min(nthr, n_blk) : 1;
                rknpu_pool().run(nw, [&](int tid, int n_w) {
                    const int b0 = n_blk * tid / n_w, b1 = n_blk * (tid + 1) / n_w;
                    std::vector<float> cos_t, sin_t;
                    alignas(16) float kv_tmp[4][1024];
                    for (int blk = b0; blk < b1; ++blk) {
                        const int r_abs = blk * 4;
                        const int ri = r_abs / il.max_m, r0 = ri * il.max_m;
                        const int mr = std::min(il.max_m, mc - r0), rb = r_abs - r0;
                        const auto & sl0 = il.slices[(size_t) ri * il.n_ktiles];
                        for (size_t gi = 0; gi < items.size(); ++gi) {
                            const auto & it = items[gi];
                            const int col_a = item_off[gi], col_b = item_off[gi + 1];
                            float sa_k[16][4];
                            for (int ki = 0; ki < il.n_ktiles; ++ki)
                                for (int l = 0; l < 4; ++l) sa_k[ki][l] = scales_a[r_abs + l] * it.out_scale;
                            const bool use_tmp = (it.kv_set != nullptr && it.N <= 1024);
                            float * drow[4];
                            const float * rrow[4];
                            for (int l = 0; l < 4; ++l) {
                                drow[l] = use_tmp ? kv_tmp[l]
                                        : (it.rope ? ((float *) it.rope->data + (size_t)(r_base + r_abs + l) * (it.rope->nb[2] / sizeof(float)))
                                                   : ((float *) it.dst->data  + (size_t)(r_base + r_abs + l) * (it.dst->nb[1]  / sizeof(float))));
                                rrow[l] = it.res  ? ((const float *) it.res->data + (size_t)(r_base + r_abs + l) * (it.res->nb[1] / sizeof(float))) : nullptr;
                            }
                            const float * bptr = it.bias ? (const float *) it.bias->data : nullptr;
                            for (size_t pi = 0; pi < sl0.size(); ++pi) {
                                const auto & ps0 = sl0[pi];
                                int lo = std::max(col_a, ps0.col_off), hi = std::min(col_b, ps0.col_off + ps0.width);
                                if (hi <= lo) continue;
                                dequant_sdk4_span(c_base, il.slices, ri, il.n_ktiles, pi, mr, rb, lo - ps0.col_off, hi - lo,
                                                  sa_k, ws + lo, bptr, drow, rrow, lo - col_a);
                            }
                            if (it.rope) {
                                const int nd = ggml_get_op_params_i32(it.rope, 1), mode = ggml_get_op_params_i32(it.rope, 2), half = nd / 2;
                                const int32_t * pos = (const int32_t *) it.rope->src[1]->data;
                                for (int l = 0; l < 4; ++l) {
                                    int32_t pv = pos[r_base + r_abs + l];
                                    const float * cp, * sp;
                                    if (pv >= 0 && (size_t)(pv + 1) * half <= st.rope_cos.size()) {
                                        cp = st.rope_cos.data() + (size_t) pv * half;
                                        sp = st.rope_sin.data() + (size_t) pv * half;
                                    } else {
                                        cos_t.resize(half); sin_t.resize(half);
                                        fill_rope_cos_sin(it.rope, pv, cos_t.data(), sin_t.data());
                                        cp = cos_t.data(); sp = sin_t.data();
                                    }
                                    apply_rope_row_neon(drow[l], drow[l], (int) it.rope->ne[1], (int) it.rope->ne[0], nd, mode, cp, sp);
                                }
                            }
                            if (it.kv_set) {
                                for (int l = 0; l < 4; ++l) write_kv(it.kv_set, r_base + r_abs + l, drow[l], it.N);
                            }
                        }
                    }
                });
            } else {
                const int nw = (mc > 1 && (size_t) mc * il.N >= 16384) ? std::min(nthr, mc) : 1;
                rknpu_pool().run(nw, [&](int tid, int n_w) {
                    const int r_lo = mc * tid / n_w, r_hi = mc * (tid + 1) / n_w;
                    std::vector<float> cos_t, sin_t;
                    alignas(16) float kv_tmp[1024];
                    for (int r_abs = r_lo; r_abs < r_hi; ++r_abs) {
                        const int ri = r_abs / il.max_m, r = r_abs % il.max_m;
                        const auto & sl0 = il.slices[(size_t) ri * il.n_ktiles];
                        const int32_t * kptrs[16];
                        for (size_t gi = 0; gi < items.size(); ++gi) {
                            const auto & it = items[gi];
                            const int col_a = item_off[gi], col_b = item_off[gi + 1];
                            float sa_k[16];
                            for (int ki = 0; ki < il.n_ktiles; ++ki) sa_k[ki] = scales_a[r_abs] * it.out_scale;
                            const bool use_tmp = (it.kv_set != nullptr && it.N <= 1024);
                            float * drow = use_tmp ? kv_tmp
                                         : (it.rope ? ((float *) it.rope->data + (size_t)(r_base + r_abs) * (it.rope->nb[2] / sizeof(float)))
                                                    : ((float *) it.dst->data  + (size_t)(r_base + r_abs) * (it.dst->nb[1]  / sizeof(float))));
                            const float * rrow = it.res ? ((const float *) it.res->data + (size_t)(r_base + r_abs) * (it.res->nb[1] / sizeof(float))) : nullptr;
                            const float * bptr = it.bias ? (const float *) it.bias->data : nullptr;
                            for (size_t pi = 0; pi < sl0.size(); ++pi) {
                                const auto & ps0 = sl0[pi];
                                int lo = std::max(col_a, ps0.col_off), hi = std::min(col_b, ps0.col_off + ps0.width);
                                if (hi <= lo) continue;
                                int loc = lo - col_a, poff = lo - ps0.col_off;
                                for (int ki = 0; ki < il.n_ktiles; ++ki) {
                                    const auto & psk = il.slices[(size_t) ri * il.n_ktiles + ki][pi];
                                    kptrs[ki] = c_base + psk.c_off + (size_t) r * psk.width + poff;
                                }
                                dequant_neon(kptrs, il.n_ktiles, sa_k, ws + lo,
                                             bptr ? bptr + loc : nullptr,
                                             rrow ? rrow + loc : nullptr,
                                             drow + loc, hi - lo);
                            }
                            if (it.rope) {
                                const int nd = ggml_get_op_params_i32(it.rope, 1), mode = ggml_get_op_params_i32(it.rope, 2), half = nd / 2;
                                const int32_t * pos = (const int32_t *) it.rope->src[1]->data;
                                int32_t pv = pos[r_base + r_abs];
                                const float * cp, * sp;
                                if (pv >= 0 && (size_t)(pv + 1) * half <= st.rope_cos.size()) {
                                    cp = st.rope_cos.data() + (size_t) pv * half;
                                    sp = st.rope_sin.data() + (size_t) pv * half;
                                } else {
                                    cos_t.resize(half); sin_t.resize(half);
                                    fill_rope_cos_sin(it.rope, pv, cos_t.data(), sin_t.data());
                                    cp = cos_t.data(); sp = sin_t.data();
                                }
                                apply_rope_row_neon(drow, drow, (int) it.rope->ne[1], (int) it.rope->ne[0], nd, mode, cp, sp);
                            }
                            if (it.kv_set) write_kv(it.kv_set, r_base + r_abs, drow, it.N);
                        }
                    }
                });
            }
        } else {
            for (size_t gi = 0; gi < items.size(); ++gi) {
                const auto & it = items[gi];
                float * dst_ptr = (float *) (it.rope ? it.rope->data : it.dst->data);
                size_t dst_stride = it.rope ? (it.rope->nb[2] / sizeof(float)) : (it.dst->nb[1] / sizeof(float));
                dequant_item(st, c_base, plan->items[gi], gw[gi]->scales.data(),
                             it.bias ? (const float *) it.bias->data : nullptr,
                             it.res ? (const float *) it.res->data : nullptr,
                             it.res ? (it.res->nb[1] / sizeof(float)) : 0,
                             scales_a.data(), false, dst_ptr, dst_stride, r_base, mc, nthr, it.rope, plan->sdk, it.out_scale);
                if (it.kv_set) {
                    const ggml_tensor * kv = it.kv_set, * idx_t = kv->src[1];
                    for (int r = 0; r < mc; ++r) {
                        const char * ip = (const char *) idx_t->data + (size_t)(r_base + r) * idx_t->nb[0];
                        const int64_t i1 = (idx_t->type == GGML_TYPE_I64) ? *(const int64_t *) ip : (int64_t) *(const int32_t *) ip;
                        store_f16_row_neon(dst_ptr + (size_t)(r_base + r) * dst_stride,
                                           (float16_t *)((char *) kv->data + i1 * kv->nb[1]), it.N);
                    }
                }
            }
        }
    }
    return true;
}

static enum ggml_status ggml_backend_rknpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cg) {
    auto & st = *((std::shared_ptr<RknpuState> *) backend->context)->get();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.poisoned) return GGML_STATUS_FAILED;

    const int nthr = rknpu_nthreads();
    st.build_last_use(cg);
    auto skip_views = [&](int j) {
        while (j < cg->n_nodes && (ggml_op_is_empty(cg->nodes[j]->op) || (cg->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) ++j;
        return j;
    };

    std::vector<GroupItem> group;
    for (int i = 0; i < cg->n_nodes; ) {
        i = skip_views(i);
        if (i >= cg->n_nodes) break;
        ggml_tensor * node = cg->nodes[i];

        // Optional leading RMS_NORM + MUL(norm_w) that feeds straight into the following FFN or MUL_MAT group.
        NormSpec norm_spec = {};
        const NormSpec * active_norm = nullptr;
        const ggml_tensor * norm_rms = nullptr;
        ggml_tensor * norm_mul = nullptr;
        int cur = i;
        if (node->op == GGML_OP_RMS_NORM) {
            int j_mul = skip_views(i + 1);
            if (j_mul < cg->n_nodes && cg->nodes[j_mul]->op == GGML_OP_MUL &&
                cg->nodes[j_mul]->src[0] == node && is_supported_norm_mul(cg->nodes[j_mul])) {
                int j_next = skip_views(j_mul + 1);
                if (j_next < cg->n_nodes && cg->nodes[j_next]->op == GGML_OP_MUL_MAT &&
                    cg->nodes[j_next]->src[1] == cg->nodes[j_mul]) {
                    float eps = 0.0f; memcpy(&eps, node->op_params, sizeof(float));
                    norm_spec = { (const float *) node->src[0]->data, node->src[0]->nb[1] / sizeof(float),
                                  (const float *) cg->nodes[j_mul]->src[1]->data, eps };
                    norm_rms = node; norm_mul = cg->nodes[j_mul];
                    active_norm = &norm_spec;
                    cur = j_next;
                }
            }
        }

        // Pattern 1: Fused FFN = [optional RMSNorm+Mul] -> gate + up -> SwiGLU -> down -> [optional residual ADD]
        if (cur < cg->n_nodes && cg->nodes[cur]->op == GGML_OP_MUL_MAT) {
            int j_up = skip_views(cur + 1), j_glu = skip_views(j_up + 1), j_dn = skip_views(j_glu + 1);
            if (j_dn < cg->n_nodes &&
                cg->nodes[j_up]->op == GGML_OP_MUL_MAT && cg->nodes[j_glu]->op == GGML_OP_GLU &&
                cg->nodes[j_dn]->op == GGML_OP_MUL_MAT &&
                cg->nodes[j_glu]->src[0] == cg->nodes[cur] && cg->nodes[j_glu]->src[1] == cg->nodes[j_up] &&
                cg->nodes[j_dn]->src[1] == cg->nodes[j_glu] &&
                cg->nodes[cur]->src[1]->data == cg->nodes[j_up]->src[1]->data &&
                cg->nodes[cur]->ne[0] == cg->nodes[j_up]->ne[0] &&
                st.unused_after(j_glu + 1, cg->nodes[cur]) && st.unused_after(j_glu + 1, cg->nodes[j_up]) &&
                st.unused_after(j_dn + 1, cg->nodes[j_glu]) &&
                (!active_norm || (st.unused_after(j_dn + 1, norm_rms) && st.unused_after(j_dn + 1, norm_mul)))) {
                const int N_ff = (int) cg->nodes[cur]->ne[0];
                const PackedWeight * pw_gu = st.get_merged_weight({ cg->nodes[cur]->src[0], cg->nodes[j_up]->src[0] }, N_ff);
                const PackedWeight * pw_d  = st.get_weight(cg->nodes[j_dn]->src[0]);
                if (pw_gu && pw_d && pw_gu->domain == pw_d->domain &&
                    pw_gu->ktiles.size() == 1 && N_ff >= 96 && (N_ff % 32) == 0 && pw_d->N_pad >= 96) {
                    ggml_tensor * dst_out = cg->nodes[j_dn];
                    const ggml_tensor * res = nullptr;
                    float out_scale = 1.0f;
                    int next_i = j_dn + 1;
                    int j_sc = skip_views(next_i);
                    if (j_sc < cg->n_nodes && is_supported_scale(cg->nodes[j_sc]) &&
                        cg->nodes[j_sc]->src[0] == dst_out && st.unused_after(j_sc + 1, dst_out)) {
                        float sc_v = 1.0f, b_v = 0.0f;
                        memcpy(&sc_v, (const float *) cg->nodes[j_sc]->op_params + 0, sizeof(float));
                        memcpy(&b_v,  (const float *) cg->nodes[j_sc]->op_params + 1, sizeof(float));
                        if (b_v == 0.0f) { out_scale = sc_v; dst_out = cg->nodes[j_sc]; next_i = j_sc + 1; }
                    }
                    int j_res = skip_views(next_i);
                    if (j_res < cg->n_nodes && is_supported_res_add(cg->nodes[j_res]) &&
                        (cg->nodes[j_res]->src[0] == dst_out || cg->nodes[j_res]->src[1] == dst_out) &&
                        st.unused_after(j_res + 1, dst_out)) {
                        res = (cg->nodes[j_res]->src[0] == dst_out) ? cg->nodes[j_res]->src[1] : cg->nodes[j_res]->src[0];
                        dst_out = cg->nodes[j_res];
                        next_i = j_res + 1;
                    }
                    if (!execute_fused_ffn(st, cg->nodes[cur]->src[1], pw_gu, N_ff, pw_d, dst_out, active_norm, res, out_scale))
                        return GGML_STATUS_FAILED;
                    i = next_i;
                    continue;
                }
            }
        }

        // Pattern 2: [optional RMSNorm+Mul] -> 1+ MUL_MATs sharing src1, each with optional bias/scale/residual/RoPE/SET_ROWS.
        if (cur < cg->n_nodes && cg->nodes[cur]->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * sx = cg->nodes[cur]->src[1];
            const int M = (int) sx->ne[1], K = (int) sx->ne[0];
            group.clear();
            int scan = cur;
            while (scan < cg->n_nodes) {
                scan = skip_views(scan);
                if (scan >= cg->n_nodes || cg->nodes[scan]->op != GGML_OP_MUL_MAT) break;
                ggml_tensor * mm = cg->nodes[scan];
                if (mm->src[1]->data != sx->data || (int) mm->src[1]->ne[0] != K || (int) mm->src[1]->ne[1] != M) break;

                const ggml_tensor * bias = nullptr, * res = nullptr, * rope = nullptr;
                ggml_tensor * dst = mm;
                float out_scale = 1.0f;
                int nxt = scan + 1;
                int j_sc = skip_views(nxt);
                if (j_sc < cg->n_nodes && is_supported_scale(cg->nodes[j_sc]) &&
                    cg->nodes[j_sc]->src[0] == dst && st.unused_after(j_sc + 1, dst)) {
                    float sc_v = 1.0f, b_v = 0.0f;
                    memcpy(&sc_v, (const float *) cg->nodes[j_sc]->op_params + 0, sizeof(float));
                    memcpy(&b_v,  (const float *) cg->nodes[j_sc]->op_params + 1, sizeof(float));
                    if (b_v == 0.0f) { out_scale = sc_v; dst = cg->nodes[j_sc]; nxt = j_sc + 1; }
                }
                int j_add = skip_views(nxt);
                if (j_add < cg->n_nodes && cg->nodes[j_add]->op == GGML_OP_ADD) {
                    if (out_scale == 1.0f && is_supported_bias(cg->nodes[j_add]) && cg->nodes[j_add]->src[0] == mm &&
                        st.unused_after(j_add + 1, mm)) {
                        bias = cg->nodes[j_add]->src[1]; dst = cg->nodes[j_add]; nxt = j_add + 1;
                    } else if (is_supported_res_add(cg->nodes[j_add]) &&
                               (cg->nodes[j_add]->src[0] == dst || cg->nodes[j_add]->src[1] == dst) &&
                               st.unused_after(j_add + 1, dst)) {
                        res = (cg->nodes[j_add]->src[0] == dst) ? cg->nodes[j_add]->src[1] : cg->nodes[j_add]->src[0];
                        dst = cg->nodes[j_add]; nxt = j_add + 1;
                    }
                }
                int j_rope = skip_views(nxt);
                if (!res && out_scale == 1.0f && j_rope < cg->n_nodes && is_supported_rope(cg->nodes[j_rope]) &&
                    strip_views(cg->nodes[j_rope]->src[0]) == dst &&
                    st.unused_after(j_rope + 1, dst)) {
                    rope = cg->nodes[j_rope];
                    nxt = j_rope + 1;
                }
                group.push_back({ mm, bias, res, rope, nullptr, dst, (int) mm->ne[0], out_scale });
                scan = nxt;
            }
            // Fuse trailing FP16 KV-cache SET_ROWS directly into matching QKV group items (3-way fusion).
            for (;;) {
                int j_sr = skip_views(scan);
                if (j_sr >= cg->n_nodes || cg->nodes[j_sr]->op != GGML_OP_SET_ROWS) break;
                const ggml_tensor * sr = cg->nodes[j_sr];
                if (sr->type != GGML_TYPE_F16 || sr->src[0]->ne[2] != 1 || sr->src[0]->ne[3] != 1 ||
                    sr->src[1]->ne[1] != 1 || sr->src[1]->ne[2] != 1 || sr->src[0]->ne[1] != M) break;
                const ggml_tensor * base = strip_views(sr->src[0]);
                bool matched = false;
                for (auto & it : group) {
                    const ggml_tensor * prod = it.rope ? it.rope : it.dst;
                    if (!it.kv_set && prod == base && sr->src[0]->ne[0] == it.N &&
                        st.unused_after(j_sr + 1, prod)) {
                        it.kv_set = sr;
                        matched = true;
                        break;
                    }
                }
                if (!matched) break;
                scan = j_sr + 1;
            }
            const bool may_escape_split = (scan >= cg->n_nodes && ((group.size() == 1 && group[0].mm->ne[0] < 16384) ||
                                           (norm_mul && (norm_mul->flags & GGML_TENSOR_FLAG_OUTPUT))));
            if (active_norm && (may_escape_split || !st.unused_after(scan, norm_rms) || !st.unused_after(scan, norm_mul))) {
                // Norm output is still needed later (or may be read by a subsequent graph split): materialize it.
                execute_rms_norm_standalone(norm_rms, norm_mul->src[1], norm_mul, nthr);
                active_norm = nullptr;
            }
            if (!execute_group(st, sx, group, active_norm)) return GGML_STATUS_FAILED;
            i = scan;
            continue;
        }

        // Standalone fallbacks (used by test-backend-ops or unfused edges).
        if (node->op == GGML_OP_RMS_NORM) {
            int j_mul = skip_views(i + 1);
            if (j_mul < cg->n_nodes && cg->nodes[j_mul]->op == GGML_OP_MUL &&
                cg->nodes[j_mul]->src[0] == node && is_supported_norm_mul(cg->nodes[j_mul]) &&
                st.unused_after(j_mul + 1, node)) {
                execute_rms_norm_standalone(node, cg->nodes[j_mul]->src[1], cg->nodes[j_mul], nthr);
                i = j_mul + 1; continue;
            }
            execute_rms_norm_standalone(node, nullptr, node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_MUL) {
            const float * a = (const float *) node->src[0]->data, * b = (const float *) node->src[1]->data;
            float * d = (float *) node->data;
            const int64_t nr = ggml_nrows(node), nc = node->ne[0];
            for (int64_t r = 0; r < nr; ++r) {
                int64_t c = 0;
                for (; c + 4 <= nc; c += 4) vst1q_f32(d + r * nc + c, vmulq_f32(vld1q_f32(a + r * nc + c), vld1q_f32(b + c)));
                for (; c < nc; ++c) d[r * nc + c] = a[r * nc + c] * b[c];
            }
            ++i; continue;
        }
        if (node->op == GGML_OP_SET_ROWS) {
            execute_set_rows(node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_SCALE) {
            execute_scale_standalone(node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            execute_gdn(node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            execute_flash_attn(node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_ROPE) {
            execute_rope_standalone(st, node, nthr);
            ++i; continue;
        }
        if (node->op == GGML_OP_ADD) {
            const float * a = (const float *) node->src[0]->data, * b = (const float *) node->src[1]->data;
            float * d = (float *) node->data;
            const bool is_1d = (ggml_nrows(node->src[1]) == 1 && ggml_nrows(node) > 1);
            const int64_t nr = ggml_nrows(node), nc = node->ne[0];
            for (int64_t r = 0; r < nr; ++r) {
                const float * br = is_1d ? b : (b + r * nc);
                int64_t c = 0;
                for (; c + 4 <= nc; c += 4) vst1q_f32(d + r * nc + c, vaddq_f32(vld1q_f32(a + r * nc + c), vld1q_f32(br + c)));
                for (; c < nc; ++c) d[r * nc + c] = a[r * nc + c] + br[c];
            }
            ++i; continue;
        }
        if (node->op == GGML_OP_GLU) {
            const float * g = (const float *) node->src[0]->data, * u = (const float *) node->src[1]->data;
            float * d = (float *) node->data;
            for (int64_t idx = 0, n = ggml_nelements(node); idx < n; ++idx) d[idx] = (g[idx] / (1.0f + std::exp(-g[idx]))) * u[idx];
            ++i; continue;
        }
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

// --- ggml Device / Buffer / Registry Glue ---

static void rknpu_get_mem(ggml_backend_dev_t, size_t * free_m, size_t * total_m) {
    long pg = sysconf(_SC_PAGESIZE), ph = sysconf(_SC_PHYS_PAGES), av = sysconf(_SC_AVPHYS_PAGES);
    *total_m = (ph > 0 && pg > 0) ? (size_t) ph * (size_t) pg : (4ULL << 30);
    *free_m  = (av > 0 && pg > 0) ? (size_t) av * (size_t) pg : *total_m / 2;
}

static void rknpu_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * p) {
    p->name = "RKNPU"; p->description = "Rockchip RK3588 NPU (direct DRM)";
    p->type = GGML_BACKEND_DEVICE_TYPE_IGPU; p->device_id = nullptr; p->caps = {};
    rknpu_get_mem(dev, &p->memory_free, &p->memory_total);
}

static bool rknpu_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op == GGML_OP_NONE || is_supported_mm(op) || is_supported_scale(op) || is_supported_bias(op) ||
           is_supported_res_add(op) || is_supported_swiglu(op) ||
           is_supported_rms_norm(op) || is_supported_norm_mul(op) || is_supported_rope(op) ||
           is_supported_set_rows(op) || is_supported_flash_attn(op) || is_supported_gdn(op);
}

static ggml_backend_t rknpu_init_backend(ggml_backend_dev_t dev, const char *) {
    auto sp = acquire_state();
    if (!sp) return nullptr;
    (void) rknpu_pool(); // pin big-core affinity before llama spawns its CPU threadpool
    static const ggml_backend_i iface = {
        [](ggml_backend_t) { return "RKNPU"; },
        [](ggml_backend_t b) { delete (std::shared_ptr<RknpuState> *) b->context; delete b; },
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr,
        ggml_backend_rknpu_graph_compute,
        nullptr, nullptr, nullptr,
    };
    return new ggml_backend{ {0}, iface, dev, new std::shared_ptr<RknpuState>(std::move(sp)) };
}

static ggml_backend_buffer_t rknpu_alloc_buf(ggml_backend_buffer_type_t buft, size_t size) {
    void * base = nullptr;
    if (posix_memalign(&base, 64, std::max<size_t>(64, align_up<size_t>(size, 64))) != 0 || !base) return nullptr;
    static const ggml_backend_buffer_i bi = {
        [](ggml_backend_buffer_t b) {
            if (auto sp = g_state.lock()) sp->evict_range(b->context, b->size);
            free(b->context);
        },
        [](ggml_backend_buffer_t b) { return b->context; },
        nullptr,
        [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t o, size_t s) { memset((uint8_t *) t->data + o, v, s); },
        [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t o, size_t s) {
            if (auto sp = g_state.lock()) sp->evict_range(t->data, ggml_nbytes(t));
            memcpy((uint8_t *) t->data + o, d, s);
        },
        [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t o, size_t s) { memcpy(d, (const uint8_t *) t->data + o, s); },
        nullptr, nullptr, nullptr,
        [](ggml_backend_buffer_t b, uint8_t v) { memset(b->context, v, b->size); },
        nullptr, nullptr, nullptr, nullptr,
    };
    return ggml_backend_buffer_init(buft, bi, base, size);
}

static ggml_backend_dev_t rknpu_get_dev(ggml_backend_reg_t reg, size_t idx) {
    if (idx != 0) return nullptr;
    static const ggml_backend_buffer_type_i bti = {
        [](ggml_backend_buffer_type_t) { return "RKNPU"; }, rknpu_alloc_buf, nullptr,
        [](ggml_backend_buffer_type_t) -> size_t { return 64; }, nullptr, nullptr, nullptr,
        [](ggml_backend_buffer_type_t) { return true; },
    };
    static ggml_backend_buffer_type buft = { bti, nullptr, nullptr };
    static const ggml_backend_device_i di = {
        [](ggml_backend_dev_t) { return "RKNPU"; },
        [](ggml_backend_dev_t) { return "Rockchip RK3588 NPU (direct DRM)"; },
        rknpu_get_mem,
        [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; },
        rknpu_get_props, rknpu_init_backend,
        [](ggml_backend_dev_t) { return &buft; },
        [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); },
        nullptr, rknpu_supports_op,
        [](ggml_backend_dev_t, ggml_backend_buffer_type_t bt) { return bt == &buft || ggml_backend_buft_is_host(bt); },
        nullptr, nullptr, nullptr, nullptr,
    };
    static ggml_backend_device dev = { di, reg, nullptr };
    if (!buft.device) buft.device = &dev;
    return &dev;
}

} // namespace

GGML_API ggml_backend_reg_t ggml_backend_rknpu2_reg(void) {
    static const ggml_backend_reg_i ri = {
        [](ggml_backend_reg_t) { return "RKNPU"; },
        [](ggml_backend_reg_t) -> size_t {
            std::string p = find_drm_path();
            return (!p.empty() && access(p.c_str(), R_OK | W_OK) == 0) ? 1 : 0;
        },
        rknpu_get_dev, nullptr,
    };
    static ggml_backend_reg reg = { GGML_BACKEND_API_VERSION, ri, nullptr };
    return &reg;
}

#ifdef GGML_BACKEND_DL
GGML_BACKEND_DL_IMPL(ggml_backend_rknpu2_reg)
#endif
