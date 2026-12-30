#include "freeane-split.h"

#include "bench.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__) && defined(__aarch64__)

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

using set_override_t   = void (*)(int);
using clear_override_t = void (*)(void);
using device_token_t   = const char * (*)(ggml_backend_dev_t);
using split_threads_t  = int (*)(void);

struct freeane_split_procs {
    set_override_t   set_override   = nullptr;
    clear_override_t clear_override = nullptr;
    device_token_t   device_token   = nullptr;
    split_threads_t  split_threads  = nullptr;

    bool ok() const { return set_override && clear_override && device_token && split_threads; }
};

static freeane_split_procs resolve_procs(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    freeane_split_procs p;
    p.set_override = (set_override_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_freeane_tuning_set_split_override");
    p.clear_override = (clear_override_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_freeane_tuning_clear_split_override");
    p.device_token = (device_token_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_freeane_tuning_device_token");
    p.split_threads = (split_threads_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_freeane_tuning_split_threads");
    return p;
}

// A candidate host_rows must clear the ANE baseline (or, for a hybrid split, the CPU-only
// baseline too) by this much before the table records it. Otherwise an untuned shape stays
// on the whole-projection ANE path.
constexpr double TUNE_MARGIN = 0.04;
constexpr int    TUNE_TARGET_CANDIDATES = 96;

struct split_shape {
    int n;
    int k;
};

static const split_shape k_default_shapes[] = {
    // SmolLM2-135M on M1: fused and unfused graph variants.
    {   192,   576 },
    {   384,   576 },
    {   576,   576 },
    {   960,   576 },
    {  1536,   576 },
    {  3072,   576 },
    {   576,  1536 },
    { 49152,   576 },
    // Generic hidden sizes and projection widths.
    {   768,   768 },
    {  2304,   768 },
    {  6144,   768 },
    {   768,  3072 },
    { 32000,   768 },
    {   896,   896 },
    {  1152,   896 },
    {  9728,   896 },
    {   896,  4864 },
    {  1024,  1024 },
    {  3072,  1024 },
    {  6144,  1024 },
    {  1024,  3072 },
    {  1536,  1536 },
    {  4608,  1536 },
    { 17920,  1536 },
    {  1536,  8960 },
    {  2048,  2048 },
    {  6144,  2048 },
    { 16384,  2048 },
    {  2048,  8192 },
    {  4096,  4096 },
    {  4096, 11008 },
};

static bool parse_shapes(const char * filter, std::vector<split_shape> & shapes) {
    if (!filter || !*filter) {
        shapes.assign(std::begin(k_default_shapes), std::end(k_default_shapes));
        return true;
    }

    const char * p = filter;
    while (*p) {
        const char * end = std::strchr(p, ',');
        if (!end) {
            end = p + std::strlen(p);
        }
        int n = 0, k = 0;
        const std::string item(p, end);
        if (std::sscanf(item.c_str(), "%dx%d", &n, &k) != 2 || n <= 0 || k <= 0) {
            fprintf(stderr, "error: bad --shapes item '%s' (expected NxK, e.g. 3072x576)\n", item.c_str());
            return false;
        }
        shapes.push_back({ n, k });
        p = end;
        while (*p == ',') {
            ++p;
        }
    }
    if (shapes.empty()) {
        fprintf(stderr, "error: --shapes selected no shapes\n");
        return false;
    }
    return true;
}

static int runtime_tile_n(int k) {
    const int padded_k = (std::min(k, 4096) + 31) & ~31;
    const int tile = std::max(32, std::min(16384, int((size_t(32) << 20) / size_t(padded_k)) & ~31));
    return tile;
}

static std::vector<int> build_candidates(int n, int k) {
    std::vector<int> rows;
    rows.push_back(0);
    rows.push_back(n);

    auto add = [&](long long r) {
        if (r <= 0) {
            return;
        }
        if (r >= n) {
            rows.push_back(n);
            return;
        }
        const int aligned = int(r) & ~31;
        if (aligned > 0 && aligned < n) {
            rows.push_back(aligned);
        }
    };

    int step = 32;
    while (n / step > TUNE_TARGET_CANDIDATES) {
        step *= 2;
    }
    for (int r = step; r < n; r += step) {
        add(r);
    }

    // Keep the runtime tile boundaries plus the old fixed 16,384-row reference points in the
    // grid, so a shape with K > 2048 still measures the actual tile limit.
    const int tile = runtime_tile_n(k);
    for (int t = 1; t <= 4; ++t) {
        add((long long) n - (long long) t * tile);
        add((long long) t * tile);
        add((long long) n - (long long) t * 16384);
        add((long long) t * 16384);
    }

    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

static unsigned shape_seed(int n, int k, unsigned base) {
    return base * 1000003u ^ (unsigned) n * 9176u ^ (unsigned) k * 2654435761u;
}

struct mapped_weight {
    void *      ptr   = MAP_FAILED;
    size_t      bytes = 0;
    std::string path;

    ~mapped_weight() {
        if (ptr != MAP_FAILED && bytes) {
            munmap(ptr, bytes);
        }
        if (!path.empty()) {
            unlink(path.c_str());
        }
    }
};

static bool map_weights(const split_shape & shape, unsigned seed, mapped_weight & out) {
    const size_t count = size_t(shape.n) * shape.k;
    const size_t bytes = count * sizeof(uint16_t);

    const char * tmpdir = getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) {
        tmpdir = "/tmp/opencode";
    }
    std::string pattern = std::string(tmpdir) + "/freeane-split-XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');

    const int fd = mkstemp(name.data());
    if (fd < 0) {
        fprintf(stderr, "error: mkstemp(%s) failed\n", pattern.c_str());
        return false;
    }
    out.path = name.data();

    if (ftruncate(fd, off_t(bytes)) != 0) {
        fprintf(stderr, "error: ftruncate(%s) failed\n", out.path.c_str());
        close(fd);
        return false;
    }

    void * ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "error: mmap(%s) failed\n", out.path.c_str());
        return false;
    }
    out.ptr = ptr;
    out.bytes = bytes;

    std::mt19937 rng(shape_seed(shape.n, shape.k, seed));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    constexpr size_t chunk = 4096;
    std::vector<float> f32(chunk);
    std::vector<ggml_fp16_t> f16(chunk);

    auto * dst = static_cast<uint16_t *>(ptr);
    for (size_t off = 0; off < count;) {
        const size_t len = std::min(chunk, count - off);
        for (size_t i = 0; i < len; ++i) {
            f32[i] = dist(rng);
        }
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), (int64_t) len);
        std::memcpy(dst + off, f16.data(), len * sizeof(uint16_t));
        off += len;
    }

    if (mprotect(ptr, bytes, PROT_READ) != 0) {
        fprintf(stderr, "error: mprotect(%s) failed\n", out.path.c_str());
        return false;
    }
    return true;
}

struct freeane_cell {
    mapped_weight            mapped;      // destroyed last
    ggml_backend_buffer_ptr  weight_buf;  // destroyed before the mapping
    perf_cell                cell;        // cell.buf then cell.ctx are destroyed first
};

static size_t align_up(size_t x, size_t align) {
    return (x + align - 1) / align * align;
}

static bool build_cell(ggml_backend_t backend, ggml_backend_dev_t dev, const split_shape & shape,
                       unsigned seed, freeane_cell & out) {
    if (!map_weights(shape, seed, out.mapped)) {
        return false;
    }

    ggml_init_params params = {
        /* .mem_size  = */ ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(1024, false),
        /* .mem_base  = */ nullptr,
        /* .no_alloc  = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    out.cell.ctx.reset(ctx);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, shape.k, shape.n);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.k, 1);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "w");
    ggml_set_name(x, "x");
    ggml_set_name(y, "y");

    if (ggml_nbytes(w) != out.mapped.bytes) {
        fprintf(stderr, "error: weight size mismatch\n");
        return false;
    }

    ggml_backend_buffer_t wbuf = ggml_backend_dev_buffer_from_host_ptr(dev, out.mapped.ptr, out.mapped.bytes, 0);
    if (!wbuf) {
        fprintf(stderr, "error: failed to borrow weight mapping into FreeANE\n");
        return false;
    }
    out.weight_buf.reset(wbuf);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(wbuf, w, out.mapped.ptr) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "error: failed to allocate weight tensor\n");
        return false;
    }
    // The buffer captured the mapping and its read-only status; the path can go now.
    unlink(out.mapped.path.c_str());
    out.mapped.path.clear();

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    const size_t x_size = align_up(ggml_backend_buft_get_alloc_size(buft, x), align);
    const size_t y_size = align_up(ggml_backend_buft_get_alloc_size(buft, y), align);
    ggml_backend_buffer_t abuf = ggml_backend_buft_alloc_buffer(buft, x_size + y_size);
    if (!abuf) {
        fprintf(stderr, "error: failed to allocate activation buffer\n");
        return false;
    }
    out.cell.buf.reset(abuf);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(abuf));
    if (ggml_backend_tensor_alloc(abuf, x, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(abuf, y, base + x_size) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "error: failed to allocate activation tensors\n");
        return false;
    }

    std::mt19937 rng(shape_seed(shape.n, shape.k, seed) ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> input(size_t(shape.k));
    for (float & v : input) {
        v = dist(rng);
    }
    std::vector<float> output(size_t(shape.n), 0.0f);
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(y, output.data(), 0, output.size() * sizeof(float));

    out.cell.gf = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(out.cell.gf, y);
    // Tiny projections take only tens of microseconds, where whole-microsecond timing and
    // scheduler jitter are large fractions of a sample. Repeat the node enough to make the
    // timed region roughly a millisecond and divide the result back to one projection.
    const uint64_t macs = uint64_t(shape.n) * uint64_t(shape.k);
    const uint64_t target_macs = 8ULL * 1024 * 1024;
    out.cell.n_runs = int(std::clamp<uint64_t>(target_macs / std::max<uint64_t>(macs, 1), 1, 32));
    for (int i = 1; i < out.cell.n_runs; ++i) {
        ggml_graph_add_node(out.cell.gf, y);
    }
    return true;
}

} // namespace

bool tuner_freeane_split_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts) {
    const freeane_split_procs procs = resolve_procs(dev);
    if (!procs.ok()) {
        fprintf(stderr, "error: freeane split tuning procs unavailable\n");
        return false;
    }

    std::vector<split_shape> shapes;
    if (!parse_shapes(opts.shape_filter, shapes)) {
        return false;
    }

    const int threads = procs.split_threads();
    const char * token = procs.device_token(dev);
    const cooldown_opts cool = {
        opts.cooldown, opts.cool_drift, opts.cool_eps, opts.cool_max_wait, opts.cool_max_retry,
    };

    fprintf(stderr, "device token: %s\n", token);
    fprintf(stderr, "threads=%d seed=%u reps=%d cooldown=%s (drift=%.2f eps=%.2f max_wait=%ds max_retry=%d)\n",
            threads, opts.seed, opts.reps, cool.enabled ? "on" : "off", cool.drift, cool.eps, cool.max_wait,
            cool.max_retry);
    fprintf(stderr, "selection: chosen path must beat the baseline by at least %.0f%%; "
                    "hybrids must beat both ANE-only and CPU-only\n",
            100.0 * TUNE_MARGIN);

    FILE * csv = nullptr;
    struct csv_closer {
        FILE * f;
        ~csv_closer() { if (f) std::fclose(f); }
    } csv_guard { csv };
    if (opts.csv_path && *opts.csv_path) {
        csv = std::fopen(opts.csv_path, "w");
        csv_guard.f = csv;
        if (!csv) {
            fprintf(stderr, "error: cannot open --csv %s\n", opts.csv_path);
            return false;
        }
        fprintf(csv, "device,threads,n,k,host_rows,median_us,spread_pct,selected,note\n");
    }

    int n_untrusted = 0;

    for (const split_shape & shape : shapes) {
        const int n = shape.n;
        const int k = shape.k;

        freeane_cell fc;
        if (!build_cell(backend, dev, shape, opts.seed, fc)) {
            return false;
        }

        const std::vector<int> cands = build_candidates(n, k);

        std::vector<int> order(cands.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = int(i);
        }
        std::shuffle(order.begin(), order.end(), std::mt19937(shape_seed(n, k, opts.seed) ^ 0x51ed270bu));

        char label[128];
        snprintf(label, sizeof(label), "N=%d K=%d", n, k);

        const cell_result r = measure_cell(
            backend, fc.cell, opts.reps, order,
            [&](int i) { procs.set_override(cands[i]); },
            [&]() { procs.clear_override(); },
            0, cool, label);

        if (!r.trusted) {
            n_untrusted++;
            fprintf(stderr, "# DROP untrusted cell N=%d K=%d\n", n, k);
            if (csv) {
                for (size_t i = 0; i < cands.size(); ++i) {
                    fprintf(csv, "\"%s\",%d,%d,%d,%d,%.2f,%.1f,0,untrusted\n",
                            token, threads, n, k, cands[i], r.t[i], 100.0 * r.spread[i]);
                }
            }
            continue;
        }

        int idx0 = -1, idxn = -1, best = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i] == 0) {
                idx0 = int(i);
            }
            if (cands[i] == n) {
                idxn = int(i);
            }
            if (r.t[i] > 0.0 && (best < 0 || r.t[i] < r.t[best])) {
                best = int(i);
            }
        }
        if (idx0 < 0 || idxn < 0 || best < 0) {
            fprintf(stderr, "error: incomplete timings for N=%d K=%d\n", n, k);
            return false;
        }

        const double ane_t = r.t[idx0];
        const double cpu_t = r.t[idxn];
        int chosen = idx0;
        const double margin = 1.0 - TUNE_MARGIN;
        const bool cpu_clearly_better = cpu_t < ane_t * margin;

        if (best == idx0) {
            chosen = idx0;
        } else if (best == idxn) {
            chosen = cpu_clearly_better ? idxn : idx0;
        } else if (r.t[best] < ane_t * margin && r.t[best] < cpu_t * margin) {
            chosen = best;
        } else {
            chosen = cpu_clearly_better ? idxn : idx0;
        }

        fprintf(stderr, "\n### N=%d K=%d candidates=%zu\n", n, k, cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            fprintf(stderr, "# N=%d K=%d host_rows=%d us=%.2f spread=%.1f%%%s\n",
                    n, k, cands[i], r.t[i], 100.0 * r.spread[i], int(i) == chosen ? " selected" : "");
            if (csv) {
                const char * note = cands[i] == 0 ? "ane" : cands[i] == n ? "cpu" : "hybrid";
                fprintf(csv, "\"%s\",%d,%d,%d,%d,%.2f,%.1f,%d,%s\n",
                        token, threads, n, k, cands[i], r.t[i], 100.0 * r.spread[i], int(i) == chosen ? 1 : 0, note);
            }
        }

        fprintf(stderr, "# TIMES N=%d K=%d ANE=%.2f us CPU=%.2f us best=%s %.2f us\n",
                n, k, ane_t, cpu_t, chosen == idx0 ? "ANE" : chosen == idxn ? "CPU" : "hybrid",
                r.t[chosen]);

        if (chosen == idx0) {
            fprintf(stderr, "# => keep ANE-only N=%d K=%d\n", n, k);
            continue;
        }

        fprintf(stderr, "# => host_rows=%d/%d (%.1f%% host) N=%d K=%d speedup=%.2fx vs ANE\n",
                cands[chosen], n, 100.0 * double(cands[chosen]) / double(n), n, k, ane_t / r.t[chosen]);
        printf("    { \"%s\", %d, %d, %d, %d }, // %.1f us; ANE %.1f us, CPU %.1f us\n",
                token, threads, n, k, cands[chosen], r.t[chosen], ane_t, cpu_t);
        fflush(stdout);
    }

    procs.clear_override();

    if (n_untrusted > 0) {
        fprintf(stderr, "\n%d cells excluded as untrusted (see DROP lines above)\n", n_untrusted);
    }
    return true;
}

#else

bool tuner_freeane_split_run(ggml_backend_t, ggml_backend_dev_t, const tuner_opts &) {
    fprintf(stderr, "error: the FreeANE split tuner requires Linux aarch64\n");
    return false;
}

#endif
