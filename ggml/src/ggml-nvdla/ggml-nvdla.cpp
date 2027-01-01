#include "ggml-nvdla.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <freenvdla.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

struct ggml_nvdla_weight_key {
    const void * ptr;
    const void * buffer; /* owning ggml buffer; distinguishes reused addresses */
    uint64_t     fingerprint; /* FNV-1a over the weight bytes: catches in-place
                             * modifications that pointer/buffer identity cannot. */
    int          N;
    int          K;
    bool operator==(const ggml_nvdla_weight_key & o) const {
        return ptr == o.ptr && buffer == o.buffer &&
               fingerprint == o.fingerprint && N == o.N && K == o.K;
    }
};

struct ggml_nvdla_weight_key_hash {
    size_t operator()(const ggml_nvdla_weight_key & k) const {
        size_t h = std::hash<const void *>{}(k.ptr);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<const void *>{}(k.buffer) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.fingerprint) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

static uint64_t ggml_nvdla_fingerprint(const void * data, size_t bytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981037713456155ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct ggml_backend_nvdla_context {
    freenvdla_ctx_t * ctx = nullptr;
    std::mutex        cache_mtx;
    std::mutex        use_mtx; /* Held across cache lookup + matmul: a cache
                               * clear must not invalidate a packed-weight
                               * pointer while freenvdla_matmul_f16 reads it. */
    std::unordered_map<ggml_nvdla_weight_key, std::vector<uint8_t>, ggml_nvdla_weight_key_hash> packed_weight_cache;
    size_t           packed_cache_bytes = 0;
    size_t           packed_cache_budget = 64ull * 1024ull * 1024ull; /* FREENVDLA_PACKED_CACHE_MIB */

    ~ggml_backend_nvdla_context() {
        if (ctx) {
            freenvdla_shutdown(ctx);
            ctx = nullptr;
        }
    }
};

/* ---------- Buffer & Buffer Type (Host-accessible DMA/VP Memory) ---------- */

static const char * ggml_backend_nvdla_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "NVDLA";
}

static size_t ggml_backend_nvdla_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 64; /* NVDLA DBBIF 32B/64B alignment */
}

static void ggml_backend_nvdla_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    free(buffer->context);
}

static void * ggml_backend_nvdla_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void ggml_backend_nvdla_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                 ggml_tensor * tensor,
                                                 const void * data,
                                                 size_t offset,
                                                 size_t size) {
    GGML_UNUSED(buffer);
    std::memcpy((char *)tensor->data + offset, data, size);
}

static void ggml_backend_nvdla_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                 const ggml_tensor * tensor,
                                                 void * data,
                                                 size_t offset,
                                                 size_t size) {
    GGML_UNUSED(buffer);
    std::memcpy(data, (const char *)tensor->data + offset, size);
}

static void ggml_backend_nvdla_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer->context, value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_nvdla_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_nvdla_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_nvdla_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ ggml_backend_nvdla_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_nvdla_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_nvdla_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_nvdla_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = nullptr;
    size_t aligned = (size + 63u) & ~((size_t)63u);
    if (posix_memalign(&data, 64, aligned ? aligned : 64) != 0 || !data) {
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, ggml_backend_nvdla_buffer_interface, data, size);
}

static bool ggml_backend_nvdla_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_nvdla_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_nvdla_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_nvdla_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_nvdla_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_nvdla_buffer_type_is_host,
};

static ggml_backend_buffer_type_t ggml_backend_nvdla_buffer_type(void) {
    static ggml_backend_buffer_type buft = {
        /* .iface   = */ ggml_backend_nvdla_buffer_type_interface,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    return &buft;
}

/* ---------- Op Execution (GGML_OP_MUL_MAT) ---------- */

static const void * get_or_pack_weights_f16(ggml_backend_nvdla_context * nctx,
                                            const ggml_tensor * src0) {
    const int K = (int)src0->ne[0];
    const int N = (int)src0->ne[1];
    /* Fingerprint the current bytes so in-place weight edits (same pointer
     * and buffer) cannot hit a stale packed entry. */
    const uint64_t fp = ggml_nvdla_fingerprint(src0->data,
                                              (size_t)N * (size_t)K * sizeof(uint16_t));
    const ggml_nvdla_weight_key key{ src0->data, src0->buffer, fp, N, K };
    std::lock_guard<std::mutex> lock(nctx->cache_mtx);
    auto it = nctx->packed_weight_cache.find(key);
    if (it != nctx->packed_weight_cache.end()) {
        return it->second.data();
    }
    size_t bytes = freenvdla_packed_weight_bytes_f16(nctx->ctx, N, K);
    std::vector<uint8_t> packed(bytes);
    if (freenvdla_pack_weights_f16(nctx->ctx, (const uint16_t *)src0->data, N, K, packed.data()) != 0) {
        return nullptr;
    }
    /* Byte-budgeted cache: evict oldest entries incrementally instead of
     * clearing everything, so a single oversized entry still fits. */
    if (const char * env = std::getenv("FREENVDLA_PACKED_CACHE_MIB")) {
        int mib = std::atoi(env);
        if (mib > 0) nctx->packed_cache_budget = (size_t)mib * 1024ull * 1024ull;
    }
    while (nctx->packed_cache_bytes + bytes > nctx->packed_cache_budget &&
           !nctx->packed_weight_cache.empty()) {
        auto victim = nctx->packed_weight_cache.begin();
        nctx->packed_cache_bytes -= victim->second.size();
        nctx->packed_weight_cache.erase(victim);
    }
    auto res = nctx->packed_weight_cache.emplace(key, std::move(packed));
    nctx->packed_cache_bytes += res.first->second.size();
    return res.first->second.data();
}

static enum ggml_status ggml_nvdla_mul_mat(ggml_backend_nvdla_context * nctx, ggml_tensor * dst) {
    std::lock_guard<std::mutex> use_lock(nctx->use_mtx);
    const ggml_tensor * src0 = dst->src[0]; /* weights: [K, N, 1, 1] */
    const ggml_tensor * src1 = dst->src[1]; /* acts:    [K, M, 1, 1] */

    const int K = (int)src0->ne[0];
    const int N = (int)src0->ne[1];
    const int M = (int)src1->ne[1];

    /* Only cache pre-packed weights for immutable model weight buffers */
    const bool cacheable = src0->buffer &&
                           ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    const void * B_packed = cacheable ? get_or_pack_weights_f16(nctx, src0) : nullptr;
    const uint16_t * B_raw = cacheable ? nullptr : (const uint16_t *)src0->data;
    if (cacheable && !B_packed) return GGML_STATUS_FAILED;

    /* Convert FP32 activations to FP16 if needed */
    std::vector<uint16_t> act_f16;
    const uint16_t * A_ptr = nullptr;
    if (src1->type == GGML_TYPE_F16) {
        A_ptr = (const uint16_t *)src1->data;
    } else if (src1->type == GGML_TYPE_F32) {
        act_f16.resize((size_t)M * (size_t)K);
        const float * src1_f32 = (const float *)src1->data;
        for (size_t i = 0; i < act_f16.size(); ++i) {
            act_f16[i] = freenvdla_f32_to_f16(src1_f32[i]);
        }
        A_ptr = act_f16.data();
    } else {
        return GGML_STATUS_FAILED;
    }

    int rc = freenvdla_matmul_f16(nctx->ctx, A_ptr, B_packed, B_raw, (float *)dst->data, M, N, K);
    return (rc == 0) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

/* ---------- Backend Interface ---------- */

static const char * ggml_backend_nvdla_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "NVDLA";
}

static void ggml_backend_nvdla_free(ggml_backend_t backend) {
    auto * nctx = (ggml_backend_nvdla_context *)backend->context;
    delete nctx;
    delete backend;
}

static enum ggml_status ggml_backend_nvdla_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * nctx = (ggml_backend_nvdla_context *)backend->context;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            enum ggml_status st = ggml_nvdla_mul_mat(nctx, node);
            if (st != GGML_STATUS_SUCCESS) return st;
        } else {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i ggml_backend_nvdla_interface = {
    /* .get_name                = */ ggml_backend_nvdla_get_name,
    /* .free                    = */ ggml_backend_nvdla_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_nvdla_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

/* ---------- Device & Registry Interface ---------- */

static const char * ggml_backend_nvdla_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "NVDLA";
}

static const char * ggml_backend_nvdla_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "FreeNVDLA (NVDLA 1.0 nv_full CSB / CMOD / VP)";
}

static void ggml_backend_nvdla_device_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    GGML_UNUSED(dev);
    /* VP extmem window is 0x40000000 bytes (1 GiB); exact free space needs
     * a runtime INFO query, which this device-level callback cannot do. */
    *free_mem  = 1024ull * 1024ull * 1024ull;
    *total_mem = 1024ull * 1024ull * 1024ull;
}

static enum ggml_backend_dev_type ggml_backend_nvdla_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_nvdla_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_nvdla_device_get_name(dev);
    props->description = ggml_backend_nvdla_device_get_description(dev);
    props->type        = ggml_backend_nvdla_device_get_type(dev);
    props->device_id   = nullptr;
    ggml_backend_nvdla_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ true,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
    };
}

static ggml_backend_t ggml_backend_nvdla_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_nvdla_init();
}

static ggml_backend_buffer_type_t ggml_backend_nvdla_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_nvdla_buffer_type();
}

static bool ggml_backend_nvdla_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    if (ggml_get_src_scale(op, 0)) return false;

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT:
            break;
        default:
            return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (!src0 || !src1) return false;

    /* Contiguous 2D F16 weights x (F32|F16) activations -> F32 */
    if (src0->type != GGML_TYPE_F16) return false;
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
    if (op->type   != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[0] != src0->ne[0] ||
        src1->ne[1] <= 0 || src1->ne[1] > 8192 ||
        src0->ne[0] > INT_MAX || src0->ne[1] > INT_MAX ||
        src1->ne[0] > INT_MAX || src1->ne[1] > INT_MAX) return false;

    const char * env_m = std::getenv("FREENVDLA_MIN_M");
    int min_m = env_m ? std::atoi(env_m) : 1;
    if (src1->ne[1] < min_m) return false;
    /* The runtime is the source of truth for tile/bank/register limits.
     * supports_op must not accept shapes freenvdla_matmul_f16 would reject.
     * Precision note: F32 activations are rounded to F16, tile outputs are
     * F16, and partial K tiles are accumulated in F32 on the host. */
    return freenvdla_can_matmul_f16(nullptr, (int)src1->ne[1], (int)src0->ne[1], (int)src0->ne[0]);
}

static bool ggml_backend_nvdla_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return buft->iface.get_name == ggml_backend_nvdla_buffer_type_get_name ||
           ggml_backend_buft_is_host(buft);
}

static bool ggml_backend_nvdla_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT && ggml_backend_nvdla_device_supports_op(dev, op);
}

static const ggml_backend_device_i ggml_backend_nvdla_device_interface = {
    /* .get_name             = */ ggml_backend_nvdla_device_get_name,
    /* .get_description      = */ ggml_backend_nvdla_device_get_description,
    /* .get_memory           = */ ggml_backend_nvdla_device_get_memory,
    /* .get_type             = */ ggml_backend_nvdla_device_get_type,
    /* .get_props            = */ ggml_backend_nvdla_device_get_props,
    /* .init_backend         = */ ggml_backend_nvdla_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_nvdla_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_nvdla_device_supports_op,
    /* .supports_buft        = */ ggml_backend_nvdla_device_supports_buft,
    /* .offload_op           = */ ggml_backend_nvdla_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_nvdla_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "NVDLA";
}

static size_t ggml_backend_nvdla_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_nvdla_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device dev = {
        /* .iface   = */ ggml_backend_nvdla_device_interface,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &dev;
}

static const ggml_backend_reg_i ggml_backend_nvdla_reg_interface = {
    /* .get_name         = */ ggml_backend_nvdla_reg_get_name,
    /* .get_device_count = */ ggml_backend_nvdla_reg_get_device_count,
    /* .get_device       = */ ggml_backend_nvdla_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

ggml_backend_reg_t ggml_backend_nvdla_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_nvdla_reg_interface,
        /* .context     = */ nullptr,
    };
    return &reg;
}

static ggml_guid_t ggml_backend_nvdla_guid(void) {
    static ggml_guid guid = { 0x6e, 0x76, 0x64, 0x6c, 0x61, 0x2d, 0x76, 0x70,
                              0x66, 0x72, 0x65, 0x65, 0x6e, 0x76, 0x64, 0x6c };
    return &guid;
}

ggml_backend_t ggml_backend_nvdla_init(void) {
    freenvdla_config_t cfg;
    freenvdla_default_config(&cfg);
    freenvdla_ctx_t * fctx = freenvdla_init(&cfg);
    if (!fctx) {
        fprintf(stderr, "ggml-nvdla: freenvdla_init failed\n");
        return nullptr;
    }

    auto * nctx = new ggml_backend_nvdla_context();
    nctx->ctx = fctx;
    /* FREENVDLA_MIN_M is read directly in supports_op on each call. */

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_nvdla_guid(),
        /* .iface   = */ ggml_backend_nvdla_interface,
        /* .device  = */ ggml_backend_nvdla_reg_get_device(ggml_backend_nvdla_reg(), 0),
        /* .context = */ nctx,
    };
    return backend;
}

bool ggml_backend_is_nvdla(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_nvdla_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_nvdla_reg)
