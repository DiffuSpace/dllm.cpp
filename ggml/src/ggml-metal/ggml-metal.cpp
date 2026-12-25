#include "ggml-metal.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-device.h"
#include "ggml-metal-context.h"
#include "ggml-metal-ops.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>

#define GGML_METAL_NAME "MTL"
#define GGML_METAL_MAX_DEVICES 16

// number of Metal devices
// note: can be overridden with GGML_METAL_DEVICES env to simulate virtual devices
static int g_devices = 1;

////////////////////////////////////////////////////////////////////////////////
// backend interface
////////////////////////////////////////////////////////////////////////////////

// shared buffer

static void ggml_backend_metal_buffer_shared_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_free(ctx);
}

static void * ggml_backend_metal_buffer_shared_get_base(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    return ggml_metal_buffer_get_base(ctx);
}

static void ggml_backend_metal_buffer_shared_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void ggml_backend_metal_buffer_shared_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_shared_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static bool ggml_backend_metal_buffer_shared_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    if (!ggml_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return ggml_metal_buffer_cpy_tensor(ctx, src, dst);
}

static void ggml_backend_metal_buffer_shared_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_clear(ctx, value);
}

static ggml_backend_buffer_i ggml_backend_metal_buffer_shared_i = {
    /* .free_buffer   = */ ggml_backend_metal_buffer_shared_free_buffer,
    /* .get_base      = */ ggml_backend_metal_buffer_shared_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_metal_buffer_shared_memset_tensor,
    /* .set_tensor    = */ ggml_backend_metal_buffer_shared_set_tensor,
    /* .get_tensor    = */ ggml_backend_metal_buffer_shared_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_metal_buffer_shared_cpy_tensor,
    /* .clear         = */ ggml_backend_metal_buffer_shared_clear,
    /* .reset         = */ NULL,
};

// private buffer

static void ggml_backend_metal_buffer_private_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_free(ctx);
}

static void * ggml_backend_metal_buffer_private_get_base(ggml_backend_buffer_t buffer) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    return ggml_metal_buffer_get_base(ctx);
}

static void ggml_backend_metal_buffer_private_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_memset_tensor(ctx, tensor, value, offset, size);
}

static void ggml_backend_metal_buffer_private_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_set_tensor(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_buffer_private_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_get_tensor(ctx, tensor, data, offset, size);
}

static bool ggml_backend_metal_buffer_private_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    if (!ggml_backend_buffer_is_metal(src->buffer)) {
        return false;
    }

    return ggml_metal_buffer_cpy_tensor(ctx, src, dst);
}

static void ggml_backend_metal_buffer_private_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t)buffer->context;

    GGML_ASSERT(!ggml_metal_buffer_is_shared(ctx));

    ggml_metal_buffer_clear(ctx, value);
}

static ggml_backend_buffer_i ggml_backend_metal_buffer_private_i = {
    /* .free_buffer   = */ ggml_backend_metal_buffer_private_free_buffer,
    /* .get_base      = */ ggml_backend_metal_buffer_private_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_metal_buffer_private_memset_tensor,
    /* .set_tensor    = */ ggml_backend_metal_buffer_private_set_tensor,
    /* .get_tensor    = */ ggml_backend_metal_buffer_private_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ ggml_backend_metal_buffer_private_cpy_tensor,
    /* .clear         = */ ggml_backend_metal_buffer_private_clear,
    /* .reset         = */ NULL,
};

bool ggml_backend_buffer_is_metal(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_metal_buffer_shared_free_buffer ||
           buffer->iface.free_buffer == ggml_backend_metal_buffer_private_free_buffer;
}

bool ggml_backend_metal_buffer_park(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_metal(buffer)) {
        return false;
    }
    return ggml_metal_buffer_park((ggml_metal_buffer_t) buffer->context);
}

bool ggml_backend_metal_buffer_unpark(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_metal(buffer)) {
        return false;
    }
    return ggml_metal_buffer_unpark((ggml_metal_buffer_t) buffer->context);
}

//
// buffer types
//

struct ggml_backend_metal_buffer_type {
    int device;
    std::string name;
};

struct ggml_backend_metal_buffer_type_deleter {
    void operator()(ggml_backend_metal_buffer_type * ctx) const {
        delete ctx;
    }
};

typedef std::unique_ptr<ggml_backend_metal_buffer_type, ggml_backend_metal_buffer_type_deleter> ggml_backend_metal_buffer_type_ptr;

// common method for allocating shread or private Metal buffers
static ggml_backend_buffer_t ggml_backend_metal_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size, bool shared) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;
    ggml_metal_buffer_t res = ggml_metal_buffer_init(ctx_dev, size, shared);

    ggml_backend_buffer_i buf_i = ggml_metal_buffer_is_shared(res)
        ? ggml_backend_metal_buffer_shared_i
        : ggml_backend_metal_buffer_private_i;

    return ggml_backend_buffer_init(buft, buf_i, res, size);
}

static size_t ggml_backend_metal_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t res = ggml_nbytes(tensor);

    // some operations require additional memory for fleeting data:
    switch (tensor->op) {
        case GGML_OP_MUL_MAT_ID:
            {
                res += ggml_metal_op_mul_mat_id_extra_tpe(tensor);
                res += ggml_metal_op_mul_mat_id_extra_ids(tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                res += ggml_metal_op_flash_attn_ext_extra_pad(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_blk(tensor);
                res += ggml_metal_op_flash_attn_ext_extra_tmp((ggml_metal_device_t) buft->device->context, tensor);
            } break;
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
            {
                res *= 2;
            } break;
        case GGML_OP_TOP_K:
            {
                res = 2*sizeof(int32_t)*ggml_nelements(tensor->src[0]);
            } break;
        default:
            break;
    }

    return res;

    GGML_UNUSED(buft);
}

// default (shared) buffer type

static const char * ggml_backend_metal_buffer_type_shared_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_shared_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t ggml_backend_metal_buffer_type_shared_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_shared_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_shared_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_shared_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static bool ggml_backend_metal_buffer_type_shared_is_host_addressable(ggml_backend_buffer_type_t buft) {
    // shared buffers use MTLResourceStorageModeShared backed by host memory, so tensor->data is a real CPU pointer
    return true;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_shared(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx =
                new ggml_backend_metal_buffer_type {
                    /* .device = */ i,
                    /* .name   = */ GGML_METAL_NAME + std::to_string(i),
                };
            ctxs.emplace_back(raw_ctx);

            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name         = */ ggml_backend_metal_buffer_type_shared_get_name,
                    /* .alloc_buffer     = */ ggml_backend_metal_buffer_type_shared_alloc_buffer,
                    /* .get_alignment    = */ ggml_backend_metal_buffer_type_shared_get_alignment,
                    /* .get_max_size     = */ ggml_backend_metal_buffer_type_shared_get_max_size,
                    /* .get_alloc_size   = */ ggml_backend_metal_buffer_type_shared_get_alloc_size,
                    /* .is_host          = */ ggml_backend_metal_buffer_type_shared_is_host,
                    /* .is_host_addressable = */ ggml_backend_metal_buffer_type_shared_is_host_addressable,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// default (private) buffer type

static const char * ggml_backend_metal_buffer_type_private_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_private_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, false);
}

static size_t ggml_backend_metal_buffer_type_private_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_private_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_private_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_private_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_private(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx = new ggml_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ GGML_METAL_NAME + std::to_string(i) + "_Private"
            };
            ctxs.emplace_back(raw_ctx);

            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name         = */ ggml_backend_metal_buffer_type_private_get_name,
                    /* .alloc_buffer     = */ ggml_backend_metal_buffer_type_private_alloc_buffer,
                    /* .get_alignment    = */ ggml_backend_metal_buffer_type_private_get_alignment,
                    /* .get_max_size     = */ ggml_backend_metal_buffer_type_private_get_max_size,
                    /* .get_alloc_size   = */ ggml_backend_metal_buffer_type_private_get_alloc_size,
                    /* .is_host          = */ ggml_backend_metal_buffer_type_private_is_host,
                    /* .is_host_addressable = */ NULL, // private buffers expose a virtual address, not CPU-writable memory
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// mapped buffer type

static const char * ggml_backend_metal_buffer_type_mapped_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_metal_buffer_type * ctx = (ggml_backend_metal_buffer_type *)buft->context;

    return ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_metal_buffer_type_mapped_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // for mapped buffers, prefer shared memory
    return ggml_backend_metal_buffer_type_alloc_buffer(buft, size, true);
}

static size_t ggml_backend_metal_buffer_type_mapped_get_alignment(ggml_backend_buffer_type_t buft) {
    return 32;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_metal_buffer_type_mapped_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)buft->device->context;

    return ggml_metal_device_get_props(ctx_dev)->max_buffer_size;
}

static size_t ggml_backend_metal_buffer_type_mapped_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_metal_buffer_type_get_alloc_size(buft, tensor);
}

static bool ggml_backend_metal_buffer_type_mapped_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static bool ggml_backend_metal_buffer_type_mapped_is_host_addressable(ggml_backend_buffer_type_t buft) {
    // mapped buffers wrap a host pointer, so tensor->data points into host memory
    return true;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_metal_buffer_type_mapped(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type> bufts;
    static std::vector<ggml_backend_metal_buffer_type_ptr> ctxs;

    static bool initialized = false;
    if (!initialized) {
        bufts.reserve(g_devices);
        ctxs.reserve(g_devices);

        for (int i = 0; i < g_devices; ++i) {
            ggml_backend_metal_buffer_type * raw_ctx = new ggml_backend_metal_buffer_type{
                /* .device = */ i,
                /* .name   = */ GGML_METAL_NAME + std::to_string(i) + "_Mapped"
            };
            ctxs.emplace_back(raw_ctx);

            // note: not obvious, but this buffer type still needs to implement .alloc_buffer:
            //       https://github.com/ggml-org/llama.cpp/pull/15832#discussion_r2333177099
            ggml_backend_buffer_type buft = {
                /* .iface = */ {
                    /* .get_name         = */ ggml_backend_metal_buffer_type_mapped_get_name,
                    /* .alloc_buffer     = */ ggml_backend_metal_buffer_type_mapped_alloc_buffer,
                    /* .get_alignment    = */ ggml_backend_metal_buffer_type_mapped_get_alignment,
                    /* .get_max_size     = */ ggml_backend_metal_buffer_type_mapped_get_max_size,
                    /* .get_alloc_size   = */ ggml_backend_metal_buffer_type_mapped_get_alloc_size,
                    /* .is_host          = */ ggml_backend_metal_buffer_type_mapped_is_host,
                    /* .is_host_addressable = */ ggml_backend_metal_buffer_type_mapped_is_host_addressable,
                },
                /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_metal_reg(), i),
                /* .context = */ raw_ctx,
            };

            bufts.emplace_back(buft);
        }

        initialized = true;
    }

    return &bufts[device];
}

// backend

static const char * ggml_backend_metal_name(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    return ggml_metal_get_name(ctx);
}

static void ggml_backend_metal_free(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    // wait for any ongoing async operations to finish
    ggml_metal_synchronize(ctx);

    ggml_metal_free(ctx);

    free(backend);
}

static void ggml_backend_metal_synchronize(ggml_backend_t backend) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_synchronize(ctx);
}

static void ggml_backend_metal_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_set_tensor_async(ctx, tensor, data, offset, size);
}

static void ggml_backend_metal_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_get_tensor_async(ctx, tensor, data, offset, size);
}

static bool ggml_backend_metal_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_metal(backend_src) || !ggml_backend_is_metal(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_metal(src->buffer) || !ggml_backend_buffer_is_metal(dst->buffer)) {
        return false;
    }

    ggml_metal_t ctx_src = (ggml_metal_t)backend_src->context;
    ggml_metal_t ctx_dst = (ggml_metal_t)backend_dst->context;

    //ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    //ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    //ggml_metal_buffer_t buf_ctx_src = (ggml_metal_buffer_t)buf_src->context;
    //ggml_metal_buffer_t buf_ctx_dst = (ggml_metal_buffer_t)buf_dst->context;

    return ggml_metal_cpy_tensor_async(ctx_src, ctx_dst, src, dst);
}

static enum ggml_status ggml_backend_metal_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    return ggml_metal_graph_compute(ctx, cgraph);
}

static void ggml_backend_metal_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;
    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    ggml_metal_event_record(ctx, ev);
}

static void ggml_backend_metal_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;
    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    ggml_metal_event_wait(ctx, ev);
}

static void ggml_backend_metal_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_graph_optimize(ctx, cgraph);
}

static void ggml_backend_metal_set_n_cb(ggml_backend_t backend, int n_cb) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_set_n_cb(ctx, n_cb);
}

static ggml_backend_i ggml_backend_metal_i = {
    /* .get_name                = */ ggml_backend_metal_name,
    /* .free                    = */ ggml_backend_metal_free,
    /* .set_tensor_async        = */ ggml_backend_metal_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_metal_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_metal_cpy_tensor_async, // only needed for multi-GPU setups
    /* .synchronize             = */ ggml_backend_metal_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_metal_graph_compute,
    /* .event_record            = */ ggml_backend_metal_event_record,
    /* .event_wait              = */ ggml_backend_metal_event_wait,
    /* .graph_optimize          = */ ggml_backend_metal_graph_optimize,
};

static ggml_guid_t ggml_backend_metal_guid(void) {
    static ggml_guid guid = { 0x81, 0xa1, 0x8b, 0x1e, 0x71, 0xec, 0x79, 0xed, 0x2b, 0x85, 0xdc, 0x8a, 0x61, 0x98, 0x30, 0xe6 };
    return &guid;
}

ggml_backend_t ggml_backend_metal_init(void) {
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_metal_reg(), 0);
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_t ctx = ggml_metal_init(ctx_dev);
    if (ctx == NULL) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t) malloc(sizeof(ggml_backend));

    *backend = {
        /* .guid      = */ ggml_backend_metal_guid(),
        /* .interface = */ ggml_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    ggml_backend_metal_set_n_cb(backend, 1);

    return backend;
}

bool ggml_backend_is_metal(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_metal_guid());
}

void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_set_abort_callback(ctx, abort_callback, user_data);
}

bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    return ggml_metal_supports_family(ctx, family);
}

void ggml_backend_metal_capture_next_compute(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_metal(backend));

    ggml_metal_t ctx = (ggml_metal_t)backend->context;

    ggml_metal_capture_next_compute(ctx);
}

// backend device

static const char * ggml_backend_metal_device_get_name(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return props_dev->name;
}

static const char * ggml_backend_metal_device_get_description(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return ggml_metal_device_get_props(ctx_dev)->desc;
}

static void ggml_backend_metal_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_device_get_memory(ctx_dev, free, total);
}

static enum ggml_backend_dev_type ggml_backend_metal_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_metal_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_metal_device_get_name(dev);
    props->description = ggml_backend_metal_device_get_description(dev);
    props->type        = ggml_backend_metal_device_get_type(dev);

    ggml_backend_metal_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                = */ true,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ true,
    };
}

static ggml_backend_t ggml_backend_metal_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_t ctx = ggml_metal_init(ctx_dev);
    if (ctx == NULL) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t) malloc(sizeof(ggml_backend));

    *backend = {
        /* .guid      = */ ggml_backend_metal_guid(),
        /* .interface = */ ggml_backend_metal_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };

    ggml_backend_metal_set_n_cb(backend, 1);

    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_metal_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return props_dev->use_shared_buffers ? ggml_backend_metal_buffer_type_shared(props_dev->device) : ggml_backend_metal_buffer_type_private(props_dev->device);
}

static ggml_backend_buffer_t ggml_backend_metal_device_buffer_mapped(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_buffer_t res = ggml_metal_buffer_map(ctx_dev, ptr, size, max_tensor_size);

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx_dev);

    return ggml_backend_buffer_init(ggml_backend_metal_buffer_type_mapped(props_dev->device), ggml_backend_metal_buffer_shared_i, res, size);
}

static bool ggml_backend_metal_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return ggml_metal_device_supports_op(ctx_dev, op);
}

static bool ggml_backend_metal_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return
        buft->device == dev && (
        buft->iface.get_name == ggml_backend_metal_buffer_type_shared_get_name ||
        buft->iface.get_name == ggml_backend_metal_buffer_type_private_get_name ||
        buft->iface.get_name == ggml_backend_metal_buffer_type_mapped_get_name);

    GGML_UNUSED(dev);
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_metal_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    return (op->op == GGML_OP_MUL_MAT ||
            op->op == GGML_OP_MUL_MAT_ID) &&
            get_op_batch_size(op) >= ggml_metal_device_get_props(ctx_dev)->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_metal_device_event_new(ggml_backend_dev_t dev) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t event = ggml_metal_device_event_init(ctx_dev);
    GGML_ASSERT(event);

    ggml_backend_event_t ev = new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };

    return ev;
}

static void ggml_backend_metal_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t ev = (ggml_metal_event_t)event->context;

    ggml_metal_device_event_free(ctx_dev, ev);

    delete event;
}

static void ggml_backend_metal_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_metal_device_t ctx_dev = (ggml_metal_device_t)dev->context;

    ggml_metal_event_t evt = (ggml_metal_event_t)event->context;

    ggml_metal_device_event_synchronize(ctx_dev, evt);
}

static ggml_backend_device_i ggml_backend_metal_device_i = {
    /* .get_name             = */ ggml_backend_metal_device_get_name,
    /* .get_description      = */ ggml_backend_metal_device_get_description,
    /* .get_memory           = */ ggml_backend_metal_device_get_memory,
    /* .get_type             = */ ggml_backend_metal_device_get_type,
    /* .get_props            = */ ggml_backend_metal_device_get_props,
    /* .init_backend         = */ ggml_backend_metal_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_metal_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_metal_device_buffer_mapped,
    /* .supports_op          = */ ggml_backend_metal_device_supports_op,
    /* .supports_buft        = */ ggml_backend_metal_device_supports_buft,
    /* .offload_op           = */ ggml_backend_metal_device_offload_op,
    /* .event_new            = */ ggml_backend_metal_device_event_new,
    /* .event_free           = */ ggml_backend_metal_device_event_free,
    /* .event_synchronize    = */ ggml_backend_metal_device_event_synchronize,
};

// backend registry

struct ggml_backend_metal_reg {
    std::vector<ggml_backend_dev_t> devices;
};

typedef struct ggml_backend_metal_reg * ggml_backend_metal_reg_t;

static ggml_backend_metal_reg_t ggml_backend_metal_reg_init(void) {
    ggml_backend_metal_reg_t ctx = new struct ggml_backend_metal_reg;

    return ctx;
}

static void ggml_backend_metal_reg_free(ggml_backend_metal_reg_t ctx) {
    delete ctx;
}

struct ggml_backend_metal_reg_deleter {
    void operator()(ggml_backend_metal_reg_t ctx) {
        ggml_backend_metal_reg_free(ctx);
    }
};

typedef std::unique_ptr<struct ggml_backend_metal_reg, ggml_backend_metal_reg_deleter> ggml_backend_metal_reg_ptr;

static const char * ggml_backend_metal_reg_get_name(ggml_backend_reg_t reg) {
    return GGML_METAL_NAME;

    GGML_UNUSED(reg);
}

static size_t ggml_backend_metal_reg_device_count(ggml_backend_reg_t reg) {
    ggml_backend_metal_reg_t ctx = (ggml_backend_metal_reg_t)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_metal_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_metal_reg_t ctx = (ggml_backend_metal_reg_t)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature g_ggml_backend_metal_features[] = {
#if defined(GGML_METAL_EMBED_LIBRARY)
    { "EMBED_LIBRARY", "1" },
#endif
    { NULL, NULL },
};

static ggml_backend_feature * ggml_backend_metal_get_features(ggml_backend_reg_t reg) {
    return g_ggml_backend_metal_features;

    GGML_UNUSED(reg);
}

static ggml_backend_buffer_type_t ggml_backend_metal_reg_buffer_type_alloc_only(size_t device) {
    // Wrap the "mapped" buffer type (newBufferWithBytesNoCopy over host memory).
    //
    // Its alloc_buffer is identical to the default shared one, so a tensor placed
    // here gets normal MTLResourceStorageModeShared memory. What matters is that it
    // is NOT the device default: in llama_model::load_tensors the mmap path wraps
    // the *default* buft's tensors into the file mapping (the `is_default_buft`
    // check). Tensors whose content does NOT come from the file - e.g. MoE expert
    // slots filled by preadv - must avoid that, so they go here instead.
    if (device >= (size_t) g_devices) {
        return nullptr;
    }

    return ggml_backend_metal_buffer_type_mapped((int) device);
}

// CPU fallback for the optional width-16 multi-output operator.
static void multi_panel_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    ggml_tensor * x = dst->src[0];
    float         weights[2048];
    for (int part = 0; part < 4; part++) {
        auto *    w     = dst->src[part + 1];
        const int width = part == 0 ? 256 : part == 3 ? 1 : 1024;
        const int base  = part == 0 ? 0 : part == 3 ? 1280 * 16 : 256 * 16;
        for (int r = ith; r < w->ne[1]; r += nth) {
            const char * raw = (const char *) w->data + r * w->nb[1];
            if (w->type == GGML_TYPE_F32) {
                memcpy(weights, raw, sizeof(weights));
            } else {
                ggml_get_type_traits(w->type)->to_float(raw, weights, 2048);
            }
            for (auto & v : weights) {
                v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
            }
            for (int t = 0; t < 16; t++) {
                float  sum = 0;
                auto * in  = (const float *) ((const char *) x->data + t * x->nb[1]);
                for (int j = 0; j < 2048; j++) {
                    sum += weights[j] * in[j];
                }
                ((float *) dst->data)[base + t * width + (part == 2 ? 512 : 0) + r] = sum;
            }
        }
    }
}

static void input_panels_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * x = dst->src[0];
    float weights[2048];
    size_t offset = 0;
    for (int part = 1; part <= 4 && dst->src[part]; ++part) {
        const auto * w = dst->src[part];
        for (int r = ith; r < w->ne[1]; r += nth) {
            const char * raw = (const char *)w->data + r * w->nb[1];
            ggml_get_type_traits(w->type)->to_float(raw, weights, 2048);
            for (auto & v : weights) {
                v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
            }
            for (int t = 0; t < 16; ++t) {
                auto * in = (const float *)((const char *)x->data + t * x->nb[1]);
                float sum = 0;
                for (int j = 0; j < 2048; ++j) {
                    sum += weights[j] * in[j];
                }
                ((float *)dst->data)[offset + t * w->ne[1] + r] = sum;
            }
        }
        offset += 16 * w->ne[1];
    }
}

bool ggml_metal_is_input_panels(const ggml_tensor * op) {
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return op->op == GGML_OP_CUSTOM && params.fun == input_panels_cpu;
}

bool ggml_metal_clover_packed_kv(ggml_metal_device_t dev) {
    return ggml_metal_clover_active() &&
           ggml_metal_supports_wide_inputs(dev) && ggml_metal_device_supports_kernel(dev, "clover_pack_kv", 32) &&
           ggml_metal_device_supports_kernel(dev, "clover_packed_attn16", 64) &&
           ggml_metal_device_supports_kernel(dev, "clover_packed_attn8", 64);
}

static ggml_tensor * clover_input_panels(ggml_context * ctx, ggml_tensor * x, ggml_tensor * main_w, ggml_tensor * aux,
                                         ggml_tensor * small0, ggml_tensor * small1) {
    if (!ggml_is_matrix(x) || x->ne[0] != 2048 || x->ne[1] != 16 || x->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || ggml_is_transposed(x) || x->nb[1] % 4 || x->nb[1] / 4 > INT32_MAX || !main_w ||
        !main_w->buffer || !ggml_backend_buffer_is_metal(main_w->buffer)) {
        return nullptr;
    }
    auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(main_w->buffer));
    if (!device) {
        return nullptr;
    }
    auto metal = (ggml_metal_device_t)device->context;
    if (!ggml_metal_device_get_props(metal)->has_tensor ||
        !ggml_metal_device_supports_kernel(metal, "clover_slab_inputs", 32)) {
        return nullptr;
    }
    ggml_tensor * args[] = {x, main_w, aux, small0, small1};
    const bool attention = small0 && !small1;
    const int rows[] = {8192, attention ? 512 : 4096, attention ? 512 : 32, 32};
    const int count = small1 ? 4 : small0 ? 3 : 2;
    int width = 0;
    for (int i = 0; i < count; ++i) {
        auto * w = args[i + 1];
        const auto layout = i == 0                                            ? GGML_METAL_WEIGHT_Q4_GROUPED
                            : i == 1 && !attention                            ? GGML_METAL_WEIGHT_Q4_LINEAR
                            : attention && ggml_metal_clover_packed_kv(metal) ? GGML_METAL_WEIGHT_KV
                                                                              : GGML_METAL_WEIGHT_F16_PANEL;
        if (!w || !w->buffer || w->type != GGML_TYPE_Q4_0 || w->ne[0] != 2048 || w->ne[1] != rows[i] ||
            ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) != device ||
            !ggml_metal_weight_tiles(w, layout, true).metal) {
            return nullptr;
        }
        width += rows[i];
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, width, 16, 1, 1, args, count + 1, input_panels_cpu, 1, nullptr);
}

bool ggml_metal_is_router_shared_projections(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == multi_panel_cpu;
}

static ggml_tensor * clover_multi_panel(ggml_context * ctx,
                                        ggml_tensor *  x,
                                        ggml_tensor *  router,
                                        ggml_tensor *  gate,
                                        ggml_tensor *  up,
                                        ggml_tensor *  scalar) {
    ggml_tensor * args[] = { x, router, gate, up, scalar };
    if (!router || !router->buffer) {
        return nullptr;
    }
    auto device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(router->buffer));
    if (!device || !ggml_backend_buffer_is_metal(router->buffer)) {
        return nullptr;
    }
    auto metal = (ggml_metal_device_t) device->context;
    if (!ggml_metal_device_get_props(metal)->has_tensor ||
        !ggml_metal_device_supports_kernel(metal, "kernel_clover_multi_panel", 32)) {
        return nullptr;
    }
    const bool input_shape = ggml_is_matrix(x) && x->ne[0] == 2048 && x->ne[1] == 16;
    const bool f32_rows = x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && !ggml_is_transposed(x);
    const bool stride_fits = x->nb[1] % sizeof(float) == 0 && x->nb[1] / sizeof(float) <= INT32_MAX;
    if (!input_shape || !f32_rows || !stride_fits) {
        return nullptr;
    }
    const bool planes = ggml_metal_clover_active();
    if (planes && (!ggml_metal_device_supports_kernel(metal, "clover_shared_planes", 64) ||
                   !ggml_metal_device_supports_kernel(metal, "clover_pack_planes", 32) ||
                   !ggml_metal_device_supports_kernel(metal, "clover_pack_router", 32))) {
        return nullptr;
    }
    const int rows[] = { 256, 512, 512, 1 };
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_F32 };
    for (int i = 0; i < 4; ++i) {
        auto * w = args[i + 1];
        if (!w || !w->buffer || w->type != types[i]) {
            return nullptr;
        }
        if (!ggml_is_matrix(w) || w->ne[0] != 2048 || w->ne[1] != rows[i]) {
            return nullptr;
        }
        if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) != device ||
            !ggml_metal_weight_tiles(w,
                                     ggml_metal_router_layout(i, planes),
                                     true)
                     .metal) {
            return nullptr;
        }
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1281, 16, 1, 1, args, 5, multi_panel_cpu, 1, nullptr);
}

float clover_coreset_threshold(const ggml_tensor * node) {
    float value;
    static_assert(sizeof(ggml_custom_op_params) + sizeof(float) <= GGML_MAX_OP_PARAMS);
    memcpy(&value, reinterpret_cast<const char *>(node->op_params) + sizeof(ggml_custom_op_params), sizeof(value));
    return value;
}

static void coreset_cpu(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return;
    }
    const auto *logits = dst->src[0], *probs = dst->src[1], *ids = dst->src[2];
    float       mass[256] = {};
    int         order[256];
    for (int t = 0; t < 16; ++t) {
        const auto * selected = (const int *) ((const char *) ids->data + t * ids->nb[1]);
        const auto * row      = (const float *) ((const char *) probs->data + t * probs->nb[1]);
        for (int j = 0; j < 8; ++j) {
            mass[selected[j]] += row[selected[j]];
        }
    }
    float total = 0;
    for (int i = 0; i < 256; ++i) {
        total += mass[i];
        order[i] = i;
    }
    for (int k = 2; k <= 256; k *= 2) {
        for (int j = k / 2; j; j /= 2) {
            for (int i = 0; i < 256; ++i) {
                const int other = i ^ j;
                if (i < other &&
                    ((i & k) ? mass[order[i]] > mass[order[other]] : mass[order[i]] < mass[order[other]])) {
                    int v        = order[i];
                    order[i]     = order[other];
                    order[other] = v;
                }
            }
        }
    }
    float cumulative = 0, cutoff = clover_coreset_threshold(dst);
    for (int i = 0; i < 256; ++i) {
        const int   e = order[i];
        const float v = mass[e] / std::max(total, 1e-9f);
        cumulative += v;
        for (int t = 0; t < 16; ++t) {
            const auto * row                   = (const float *) ((const char *) logits->data + t * logits->nb[1]);
            ((float *) dst->data)[256 * t + e] = (cumulative - v < cutoff) ? row[e] : -INFINITY;
        }
    }
}

bool ggml_metal_is_expert_coreset(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == coreset_cpu;
}

[[noreturn]] static void routes_metal_only(ggml_tensor *, int, int, void *);

static bool clover_combine_softmax(ggml_backend_dev_t device, const ggml_tensor * probs, int stage) {
    if (!ggml_metal_clover_active() || probs->op != GGML_OP_SOFT_MAX || probs->src[1] || probs->src[2]) {
        return false;
    }
    const ggml_tensor * x = probs->src[0];
    float params[2];
    memcpy(params, probs->op_params, sizeof(params));
    return params[0] == 1.0f && params[1] == 0.0f && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
           x->view_offs % 16 == 0 && ggml_are_same_shape(x, probs) &&
           ggml_metal_device_supports_kernel((ggml_metal_device_t)device->context,
                                             stage == 1 ? "clover_seed_routes" : "clover_final_routes", 256);
}

static ggml_tensor * clover_coreset(ggml_backend_dev_t device,
                                    ggml_context *     ctx,
                                    ggml_tensor *      logits,
                                    ggml_tensor *      probs,
                                    ggml_tensor *      ids,
                                    float              threshold) {
    const bool probabilities = logits->type == GGML_TYPE_F32 && probs->type == GGML_TYPE_F32 &&
                               ggml_are_same_shape(logits, probs);
    const bool block = ggml_is_matrix(logits) && logits->ne[0] == 256 && logits->ne[1] == 16;
    const bool top8 = ids->type == GGML_TYPE_I32 && ggml_is_matrix(ids) && ids->ne[0] == 8 && ids->ne[1] == 16;
    if (!probabilities || !block || !top8) {
        return nullptr;
    }
    for (auto * tensor : { logits, probs, ids }) {
        if (tensor->nb[0] != 4 || tensor->nb[1] % 4 != 0) {
            return nullptr;
        }
    }
    if (!ggml_metal_device_supports_kernel((ggml_metal_device_t) device->context, "clover_coreset_shuffle", 256)) {
        return nullptr;
    }
    if (probs->src[0] == logits && clover_combine_softmax(device, probs, 1)) {
        // The initial top eight are sorted by raw logits. The coreset
        // consumes their original softmax probabilities at the selected IDs.
        ggml_tensor * in[] = {logits};
        auto * seed = ggml_custom_4d(ctx, GGML_TYPE_F32, 264, 16, 1, 1, in, 1, routes_metal_only, 1, nullptr);
        const int32_t stage = 1;
        memcpy((char *)seed->op_params + sizeof(ggml_custom_op_params), &stage, sizeof(stage));
        probs = ggml_view_2d(ctx, seed, 256, 16, 256 * sizeof(float), 0);
        ids = ggml_view_2d(ctx, seed, 8, 16, 8 * sizeof(int32_t), 256 * 16 * sizeof(float));
        ids->type = GGML_TYPE_I32;
    }
    ggml_tensor * args[] = { logits, probs, ids };
    auto *        dst    = ggml_custom_4d(ctx, GGML_TYPE_F32, 256, 16, 1, 1, args, 3, coreset_cpu, 1, nullptr);
    memcpy(reinterpret_cast<char *>(dst->op_params) + sizeof(ggml_custom_op_params), &threshold, sizeof(threshold));
    return dst;
}

// Direct paths for the 16-token, 16 Q/K head, 32 V head masked draft.
// The 32 history queries are scaled after normalizing Q, just as in the graph.
[[noreturn]] static void draft_layout_metal_only(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Clover masked layout requires Metal");
}

bool ggml_metal_is_draft_layout(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == draft_layout_metal_only;
}

static ggml_tensor * clover_draft_layout(ggml_backend_dev_t device, ggml_context * ctx, ggml_tensor * raw,
                                         ggml_tensor * state, ggml_tensor * scale, ggml_tensor * bias, ggml_tensor * c,
                                         float log_ratio) {
    auto dev = (ggml_metal_device_t)device->context;
    if (raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(raw) || raw->ne[0] != 8192 || raw->ne[1] != 16 ||
        raw->ne[2] != 1 || raw->ne[3] != 1 || state->type != GGML_TYPE_F32 || state->ne[0] != 128 ||
        state->ne[1] != 128 || state->ne[2] != 32 || state->ne[3] != 1 ||
        !ggml_metal_device_supports_kernel(dev, "clover_draft_prepare", 32) ||
        !ggml_metal_device_supports_kernel(dev, "clover_draft_mix", 32)) {
        return nullptr;
    }
    for (auto * v : {scale, bias, c}) {
        if (!v || v->type != GGML_TYPE_F32 || ggml_nelements(v) != 32 || !ggml_is_contiguous(v)) {
            return nullptr;
        }
    }
    auto * conv = raw->src[0];
    const bool fused = raw->op == GGML_OP_UNARY &&
                       ggml_get_unary_op(raw) == GGML_UNARY_OP_SILU && conv &&
                       ggml_metal_is_ssm_conv_bidirectional(conv) &&
                       ggml_metal_device_supports_kernel(dev, "clover_conv_draft", 64) &&
                       ggml_metal_device_supports_kernel(dev, "clover_mix_values", 32);
    // Reserve 32 extra heads for activated V in token order. Q and K
    // retain the original head-major layout for the two matrix products.
    auto * packed =
            fused ? ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 16, 96, 1, conv->src, 4, draft_layout_metal_only, 1,
                                   nullptr)
                  : ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 16, 64, 1, &raw, 1, draft_layout_metal_only, 1, nullptr);
    auto plane = [&](int first, int heads) {
        return ggml_view_3d(ctx, packed, 128, 16, heads, packed->nb[1], packed->nb[2], first * packed->nb[2]);
    };
    auto * scores = ggml_mul_mat(ctx, plane(16, 16), plane(0, 16));
    auto * history = ggml_mul_mat(ctx, state, plane(32, 32));
    ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
    ggml_mul_mat_set_prec(history, GGML_PREC_F32);
    auto * values = fused ? ggml_view_3d(ctx, packed, 128, 32, 16, 128 * sizeof(float), 4096 * sizeof(float),
                                         64 * packed->nb[2])
                          : raw;
    ggml_tensor * inputs[] = {scores, values, history, scale, bias, c};
    auto * result = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 32, 16, 1, inputs, 6, draft_layout_metal_only, 1, nullptr);
    static_assert(sizeof(ggml_custom_op_params) + sizeof(float) <= GGML_MAX_OP_PARAMS);
    memcpy((char *)result->op_params + sizeof(ggml_custom_op_params), &log_ratio, sizeof(log_ratio));
    return result;
}

static void moe_sum_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const int    used    = dst->src[0]->ne[1];
    const auto * values  = static_cast<const float *>(dst->src[0]->data);
    const auto * weights = static_cast<const float *>(dst->src[1]->data);
    auto *       out     = static_cast<float *>(dst->data);
    for (int t = ith; t < dst->ne[1]; t += nth) {
        for (int c = 0; c < dst->ne[0]; ++c) {
            volatile float sum = weights[t * used] * values[t * used * dst->ne[0] + c];
            for (int i = 1; i < used; ++i) {
                volatile float term = weights[t * used + i] * values[(t * used + i) * dst->ne[0] + c];
                sum                 = sum + term;
            }
            out[t * dst->ne[0] + c] = sum;
        }
    }
}

bool ggml_metal_is_moe_sum(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == moe_sum_cpu;
}

[[noreturn]] static void recurrent_metal_only(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Clover recurrent projections require Metal");
}

bool ggml_metal_is_clover_recurrent(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == recurrent_metal_only;
}

[[noreturn]] static void conv_prepare_metal_only(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Clover fused convolution requires Metal");
}

static ggml_tensor * clover_recurrent(ggml_backend_dev_t device, ggml_context * ctx, ggml_tensor * x, ggml_tensor * a,
                                      ggml_tensor * b, ggml_tensor * dt, ggml_tensor * decay, float eps) {
    auto valid = [](ggml_tensor * t, int n) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };
    const auto dev = (ggml_metal_device_t)device->context;
    const auto * props = ggml_metal_device_get_props(dev);
    if (!props->has_tensor || props->device_id != GGML_METAL_DEVICE_M5_PRO) {
        return nullptr;
    }
    if (dt) {
        if (ggml_metal_is_ssm_conv_histories(x)) {
            const int n = x->src[1]->ne[1];
            const char * name = n == 16 ? "clover_conv_verify" : "clover_conv_normalize";
            if (!valid(x, 8192 * (51 + n)) || !valid(a, 32 * n) || !valid(b, 32 * n) || !valid(dt, 32) ||
                !valid(decay, 32) || !ggml_metal_device_supports_kernel(dev, name, 32)) {
                return nullptr;
            }
            ggml_tensor * args[] = {x->src[0], x->src[1], x->src[2], a, b, dt, decay};
            return ggml_custom_4d(ctx, GGML_TYPE_F32, 8192 * 51 + (8192 + 64) * n, 1, 1, 1, args, 7, conv_prepare_metal_only, 1,
                                  nullptr);
        }
        if (!valid(x, 8192 * 16) || !valid(a, 512) || !valid(b, 512) || !valid(dt, 32) || !valid(decay, 32) ||
            !ggml_metal_device_supports_kernel(dev, "clover_recurrent_prepare", 32)) {
            return nullptr;
        }
        ggml_tensor * args[] = {x, a, b, dt, decay};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, 8192 * 16 + 1024, 1, 1, 1, args, 5, recurrent_metal_only, 1, nullptr);
    }
    const int n = b ? b->ne[2] : 0;
    if (!valid(x, 4096 * n) || !valid(a, 128) || !valid(b, 4096 * n) ||
        !ggml_metal_device_supports_kernel(dev, "clover_recurrent_gate", 32)) {
        return nullptr;
    }
    ggml_tensor * args[] = {x, a, b};
    auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 32, n, 1, args, 3, recurrent_metal_only, 1, nullptr);
    static_assert(sizeof(ggml_custom_op_params) + sizeof(float) <= GGML_MAX_OP_PARAMS);
    memcpy((char *)out->op_params + sizeof(ggml_custom_op_params), &eps, sizeof(float));
    return out;
}

[[noreturn]] static void routes_metal_only(ggml_tensor *, int, int, void *) { GGML_ABORT("Clover fused routing requires Metal"); }

bool ggml_metal_is_clover_routes(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == routes_metal_only;
}

static ggml_tensor * clover_routes(ggml_backend_dev_t device, ggml_context * ctx, ggml_tensor * probs, int routes) {
    if (!ggml_is_matrix(probs) || probs->type != GGML_TYPE_F32 || probs->ne[0] != 256 || probs->ne[1] != 16 ||
        probs->nb[0] != 4 || probs->nb[1] % 4 != 0 || (routes != 6 && routes != 8) ||
        !ggml_metal_device_supports_kernel((ggml_metal_device_t)device->context, "clover_routes", 256)) {
        return nullptr;
    }
    const bool combine = clover_combine_softmax(device, probs, 2);
    auto * dev = (ggml_metal_device_t)device->context;
    ggml_tensor * inputs[] = {combine ? probs->src[0] : probs};
    int32_t stage = combine ? 2 : 0;
    float threshold = 0.0f;
    if (combine && routes == 8 && ggml_metal_is_expert_coreset(inputs[0])) {
        const auto * mask = inputs[0];
        const auto * seed = mask->src[1]->view_src;
        // Require the same combined seed operation for both planes.
        if (seed && seed == mask->src[2]->view_src && ggml_metal_is_clover_routes(seed) &&
            seed->src[0] == mask->src[0] && seed->ne[0] == 264 &&
            ggml_metal_device_supports_kernel(dev, "clover_block_winners", 512)) {
            inputs[0] = mask->src[0];
            threshold = clover_coreset_threshold(mask);
            stage = 3;
        }
    } else if (combine && routes == 6 &&
               ggml_metal_device_supports_kernel(dev, "clover_verify_winners", 32)) {
        stage = 4;
    }
    auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, routes, 16, 2, 1, inputs, 1, routes_metal_only, 1, nullptr);
    static_assert(sizeof(ggml_custom_op_params) + sizeof(stage) + sizeof(threshold) <= GGML_MAX_OP_PARAMS);
    auto * params = (char *)out->op_params + sizeof(ggml_custom_op_params);
    memcpy(params, &stage, sizeof(stage));
    if (stage == 3) {
        memcpy(params + sizeof(stage), &threshold, sizeof(threshold));
    }
    return out;
}

[[noreturn]] static void experts_metal_only(ggml_tensor *, int, int, void *) { GGML_ABORT("Clover experts require Metal"); }

int ggml_metal_expert_width(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return 0;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == experts_metal_only ? *static_cast<const int *>(params.userdata) : 0;
}

int ggml_metal_verify_rows(const ggml_tensor * op) {
    if (!op || ggml_metal_expert_width(op) != 6) {
        return 16;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    const int rows = static_cast<const int *>(params.userdata)[1];
    GGML_ASSERT(rows > 0 && rows <= 16);
    return rows;
}

static bool clover_build_experts(ggml_context * ctx, ggml_tensor * sum, int * live) {
    static int draft[2] = {1, 16};
    const int routes = live ? 6 : 8;
    if ((live && live[0] != 6) || !sum || !ggml_metal_is_moe_sum(sum)) {
        return false;
    }
    struct branch {
        ggml_tensor * ids;
        ggml_tensor * input;
        ggml_tensor * gate;
        ggml_tensor * up;
        ggml_tensor * down;
    } b;
    auto inspect = [](ggml_tensor * sum, int routes, branch & out) {
        auto * down = sum->src[0];
        if (down->op != GGML_OP_MUL_MAT_ID || down->ne[1] != routes || down->src[1]->op != GGML_OP_GLU ||
            ggml_get_glu_op(down->src[1]) != GGML_GLU_OP_SWIGLU) {
            return false;
        }
        auto * gate = down->src[1]->src[0];
        auto * up = down->src[1]->src[1];
        if (!up || up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID || up->src[1] != gate->src[1] ||
            up->src[2] != gate->src[2] || up->src[2] != down->src[2]) {
            return false;
        }
        out = {down->src[2], up->src[1], gate->src[0], up->src[0], down->src[0]};
        for (auto * w : {out.gate, out.up, out.down}) {
            if (w->type != GGML_TYPE_Q4_0 || !ggml_is_contiguous(w) || w->ne[2] != 256 ||
                w->ne[0] != (w == out.down ? 512 : 2048) || w->ne[1] != (w == out.down ? 2048 : 512)) {
                return false;
            }
        }
        return out.input->type == GGML_TYPE_F32 && out.input->ne[1] == 1 && ggml_is_contiguous(out.input) &&
               out.ids->type == GGML_TYPE_I32 && out.ids->nb[0] == 4 && out.ids->nb[1] % 4 == 0;
    };
    if (!inspect(sum, routes, b) || ggml_metal_repacked(b.gate) != ggml_metal_repacked(b.up)) {
        return false;
    }
    auto node = [&](ggml_type type, int rows, int cols, std::initializer_list<ggml_tensor *> sources) {
        ggml_tensor * args[4];
        std::copy(sources.begin(), sources.end(), args);
        return ggml_custom_4d(ctx, type, rows, cols, 1, 1, args, int(sources.size()), experts_metal_only, 1,
                              live ? live : draft);
    };
    // Slots stay in token/route order, preserving the weighted sum.
    const int slots = 16 * routes;
    auto * table = node(GGML_TYPE_I32, live ? 262 : 264 + 4 * 128, 1, {b.ids});
    auto * x = node(GGML_TYPE_F32, 2048 / 16 * 17, 16, {b.input});
    auto * gu = node(GGML_TYPE_F32, 512, slots * 2, {b.gate, x, table, b.up});
    auto * y = node(GGML_TYPE_F32, 544, slots, {gu});
    auto * down = node(GGML_TYPE_F32, 2048, slots, {b.down, y, table});
    sum->src[0] = ggml_view_3d(ctx, down, 2048, routes, 16, down->nb[1], routes * down->nb[1], 0);
    return true;
}

static ggml_tensor * ggml_moe_sum(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * weights) {
    const auto used = experts->ne[1];
    const auto rows = experts->ne[2];
    const bool supported = (rows == 16 && (used == 6 || used == 8)) || (rows >= 128 && used == 8);
    const bool block = supported && experts->ne[0] == 2048 && experts->ne[3] == 1;
    const bool scalar_weights = weights->ne[0] == 1 && weights->ne[1] == used && weights->ne[2] == rows && weights->ne[3] == 1;
    const bool f32 = experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32;
    if (!block || !scalar_weights || !f32 || !ggml_is_contiguous(experts) || !ggml_is_contiguous(weights)) {
        return nullptr;
    }
    ggml_tensor * args[] = { experts, weights };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, experts->ne[0], experts->ne[2], 1, 1, args, 2, moe_sum_cpu, 1, nullptr);
}

static void preview_conv_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    auto * x        = static_cast<const float *>(dst->src[0]->data);
    auto * h        = static_cast<const float *>(dst->src[1]->data);
    auto * left     = static_cast<const float *>(dst->src[2]->data);
    auto * right    = static_cast<const float *>(dst->src[3]->data);
    int    channels = dst->ne[0], tokens = dst->ne[1];
    for (int c = ith; c < channels; c += nth) {
        for (int t = 0; t < tokens; ++t) {
            float value = 0;
            for (int j = 0; j < 4; ++j) {
                int src = t + j - 3;
                value += left[c * 4 + j] * (src < 0 ? h[c * 3 + src + 3] : x[src * channels + c]);
            }
            for (int j = 1; j <= 3 && t + j < tokens; ++j) {
                value += right[c * 3 + j - 1] * x[(t + j) * channels + c];
            }
            static_cast<float *>(dst->data)[t * channels + c] = value;
        }
    }
}

bool ggml_metal_is_ssm_conv_bidirectional(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == preview_conv_cpu;
}

static ggml_tensor * ggml_metal_preview_conv(ggml_context * ctx,
                                             ggml_tensor *  x,
                                             ggml_tensor *  h,
                                             ggml_tensor *  left,
                                             ggml_tensor *  right) {
    ggml_tensor * args[] = { x, h, left, right };
    for (auto * tensor : args) {
        if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
            return nullptr;
        }
    }
    const bool block = ggml_is_matrix(x) && x->ne[1] == 16;
    const bool taps = left->ne[0] == 4 && right->ne[0] == 3 && h->ne[0] == 3;
    const bool channels = left->ne[1] == x->ne[0] && right->ne[1] == x->ne[0] && h->ne[1] == x->ne[0];
    if (!block || !taps || !channels) {
        return nullptr;
    }
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, args, 4, preview_conv_cpu, 1, nullptr);
}

static void verify_conv_cpu(ggml_tensor * dst, int ith, int nth, void *) {
    const float * hist = static_cast<const float *>(dst->src[0]->data);
    const float * x    = static_cast<const float *>(dst->src[1]->data);
    const float * w    = static_cast<const float *>(dst->src[2]->data);
    float *       out  = static_cast<float *>(dst->data);
    const int n = dst->src[1]->ne[1];
    for (int c = ith; c < 8192; c += nth) {
        float z[3] = { hist[3 * c], hist[3 * c + 1], hist[3 * c + 2] };
        for (int t = 0; t <= n; ++t) {
            if (n - t <= 16) {
                memcpy(out + ((n - t) * 8192 + c) * 3, z, sizeof(z));
            }
            if (t == n) {
                break;
            }
            float next  = x[t * 8192 + c];
            float value = (((z[0] * w[4 * c] + z[1] * w[4 * c + 1]) + z[2] * w[4 * c + 2]) + next * w[4 * c + 3]);
            out[(51 + t) * 8192 + c] = value;
            z[0]                     = z[1];
            z[1]                     = z[2];
            z[2]                     = next;
        }
    }
}

bool ggml_metal_is_ssm_conv_histories(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return false;
    }
    ggml_custom_op_params params;
    memcpy(&params, op->op_params, sizeof(params));
    return params.fun == verify_conv_cpu || params.fun == conv_prepare_metal_only;
}

static ggml_tensor * ggml_metal_ssm_conv_histories(ggml_context * ctx,
                                                   ggml_tensor *  cache,
                                                   ggml_tensor *  history,
                                                   ggml_tensor *  x,
                                                   ggml_tensor *  w) {
    ggml_tensor * args[] = { history, x, w };
    for (auto * a : args) {
        if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) {
            return nullptr;
        }
    }
    const bool cache_layout = cache->type == GGML_TYPE_F32 && ggml_is_contiguous(cache) &&
                              cache->ne[0] == 24576 && cache->ne[1] == 17;
    const bool block = ggml_is_matrix(x) && x->ne[0] == 8192 && (x->ne[1] == 16 || x->ne[1] >= 128);
    const bool window = ggml_nelements(history) == 24576 && w->ne[0] == 4 && w->ne[1] == 8192;
    if (!cache_layout || !block || !window) {
        return nullptr;
    }
    if (x->ne[1] >= 128) {
        if (!w->buffer || !ggml_backend_buffer_is_metal(w->buffer)) {
            return nullptr;
        }
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
        if (!dev || !ggml_metal_device_supports_kernel((ggml_metal_device_t) dev->context, "clover_conv_prefill", 128)) {
            return nullptr;
        }
    }
    // Store snapshots first and the convolution output last, both in owned storage.
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 8192, 3 * 17 + x->ne[1], 1, 1, args, 3, verify_conv_cpu, 1, nullptr);
}

static bool ggml_backend_metal_select_penalized_logits(ggml_backend_t backend, const ggml_tensor * logits,
        const ggml_logits_candidates * candidates, const ggml_logits_penalty * penalty, ggml_logits_selection * result) {
    if (!backend || !ggml_backend_is_metal(backend) || !logits) {
        return false;
    }
    const auto * storage = logits->view_src ? logits->view_src : logits;
    if (!storage->buffer || !ggml_backend_metal_device_supports_buft(backend->device,
                ggml_backend_buffer_get_type(storage->buffer))) {
        return false;
    }
    return ggml_metal_select_logits((ggml_metal_t) backend->context, logits, candidates, penalty, result, nullptr, nullptr, nullptr);
}

static bool ggml_backend_metal_select_logits(ggml_backend_t backend, const ggml_tensor * logits,
                                             const ggml_logits_candidates * candidates, ggml_logits_selection * result) {
    return ggml_backend_metal_select_penalized_logits(backend, logits, candidates, nullptr, result);
}

static bool clover_seed_panels(ggml_backend_t backend, const int32_t * ids, int count, int policy) {
    if (!backend || !ggml_backend_is_metal(backend) || (count && !ids) || count < 0 || policy < 0 || policy > 3)
        return false;
    ggml_metal_seed_panels((ggml_metal_t)backend->context, ids, count, policy);
    return true;
}

static bool clover_select_pair(ggml_backend_t backend, const ggml_tensor * output,
                               const ggml_logits_candidates * candidates, ggml_logits_selection * result,
                               ggml_logits_selection * draft) {
    const auto * pair = output ? output->view_src : nullptr;
    if (!backend || !ggml_backend_is_metal(backend) || !pair || pair->op != GGML_OP_MUL_MAT ||
        pair->op_params[1] != GGML_HINT_PAIRED_16 || pair->op_params[2] <= 0 || pair->ne[0] != 248320 ||
        pair->ne[1] != 32 || output->ne[0] != 248320 || output->ne[1] != 16 || output->view_offs != 16 * pair->nb[1] ||
        !pair->buffer ||
        !ggml_backend_metal_device_supports_buft(backend->device, ggml_backend_buffer_get_type(pair->buffer)) ||
        !draft || !candidates || candidates->count != 15) {
        return false;
    }
    return ggml_metal_select_logits((ggml_metal_t)backend->context, pair, candidates, nullptr, result, nullptr,
                                    nullptr, draft);
}

static bool clover_select_margin(ggml_backend_t backend, const ggml_tensor * logits, ggml_logits_selection * result,
                                 float * confidence, float * ratios) {
    if (!backend || !ggml_backend_is_metal(backend) || !logits || logits->ne[1] != 16 || logits->ne[0] < 2 ||
        !confidence || !ratios) {
        return false;
    }
    return ggml_metal_select_logits((ggml_metal_t)backend->context, logits, nullptr, nullptr, result,
                                    confidence, ratios, nullptr);
}

// A resident row can replace the backup only if every layer starts from
// that row and the verifier will not overwrite it with the final state.
static void clover_bind_batch(ggml_tensor * const * ops, size_t n, int * saved, int * origin) {
    *saved = ggml_metal_clover_tail_slot(ops[0]);
    *origin = 16;
    for (size_t i = 0; i < n; ++i) {
        const auto * input = ops[i]->src[5];
        const auto * bank  = ops[i]->src[6];
        const size_t row   = bank->nb[1];
        const size_t index = input->view_offs / row;
        if (input->view_src != bank || input->view_offs % row || index >= 16 ||
            input->data != static_cast<char *>(bank->data) + input->view_offs ||
            (i && int(index) != *origin) || int(index) == *saved) {
            *origin = 16;
            break;
        }
        *origin = int(index);
    }
    for (size_t i = 0; i < n; ++i) {
        ops[i]->op_params[6] = *origin != 16;
    }
}

static void clover_replay_batch(ggml_backend_t backend, ggml_tensor * const * banks, size_t n,
                                int slot, int saved, int * origin) {
    if (slot == saved || (slot == 16 && *origin == 16)) {
        return;
    }
    ggml_metal_replay_states((ggml_metal_t) backend->context, banks, n, slot, *origin);
    if (slot == *origin || slot == 16) {
        *origin = 16;
    }
}

// Scoped to the thread creating the rollback context or running self-speculation.
static thread_local bool clover_private = false;

bool ggml_metal_clover_active() {
    return clover_private;
}

bool ggml_metal_set_clover_active(bool active) {
    const bool previous = clover_private;
    clover_private = active;
    return previous;
}

static bool clover_prepare(ggml_backend_dev_t dev) {
    if (!dev) {
        clover_private = false;
        return true;
    }
    const auto * props = ggml_metal_device_get_props((ggml_metal_device_t) dev->context);
    if (clover_private || !props->has_tensor || props->device_id != GGML_METAL_DEVICE_M5_PRO) {
        return false;
    }
    auto device = (ggml_metal_device_t) dev->context;
    if (!ggml_metal_device_supports_kernel(device, "clover_record_eight", 32) ||
        !ggml_metal_device_supports_kernel(device, "clover_record_borrow", 128)) {
        return false;
    }
    clover_private = true;
    return true;
}

static void * ggml_backend_metal_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "clover_prepare") == 0) {
        return (void *) clover_prepare;
    }
    if (strcmp(name, "clover_prefill_recurrent") == 0) {
        return (void *)clover_recurrent;
    }
    if (clover_private) {
        if (strcmp(name, "clover_prepare_experts") == 0) {
            return (void *)ggml_metal_prepare_experts;
        }
        if (strcmp(name, "ggml_gated_delta_net_replay_batch") == 0) {
            return (void *) clover_replay_batch;
        }
        if (strcmp(name, "ggml_gated_delta_net_bind_batch") == 0) {
            return (void *) clover_bind_batch;
        }
        if (strcmp(name, "clover_input_panels") == 0) {
            return (void *)clover_input_panels;
        }
        if (strcmp(name, "clover_draft_layout") == 0) {
            return (void *)clover_draft_layout;
        }
        if (strcmp(name, "clover_recurrent") == 0) {
            return (void *)clover_recurrent;
        }
        if (strcmp(name, "clover_routes") == 0) {
            return (void *)clover_routes;
        }
        if (strcmp(name, "clover_build_experts") == 0) {
            return (void *)clover_build_experts;
        }
        if (strcmp(name, "clover_seed_panels") == 0) {
            return (void *)clover_seed_panels;
        }
        if (strcmp(name, "clover_select_pair") == 0) {
            return (void *)clover_select_pair;
        }
        if (strcmp(name, "clover_select_margin") == 0) {
            return (void *)clover_select_margin;
        }
    }

    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_metal_get_features;
    }

    if (strcmp(name, "ggml_backend_dev_buffer_type_alloc_only") == 0) {
        return (void *)ggml_backend_metal_reg_buffer_type_alloc_only;
    }

    if (strcmp(name, "clover_multi_panel") == 0) {
        return (void *) clover_multi_panel;
    }

    if (strcmp(name, "clover_coreset") == 0) {
        return (void *) clover_coreset;
    }

    if (strcmp(name, "ggml_moe_sum") == 0) {
        return (void *) ggml_moe_sum;
    }

    if (strcmp(name, "ggml_ssm_conv_bidirectional") == 0) {
        return (void *) ggml_metal_preview_conv;
    }
    if (strcmp(name, "ggml_ssm_conv_histories") == 0) {
        return (void *) ggml_metal_ssm_conv_histories;
    }

    if (strcmp(name, "ggml_select_logits") == 0) {
        return (void *) ggml_backend_metal_select_logits;
    }
    if (strcmp(name, "ggml_select_penalized_logits") == 0) {
        return (void *) ggml_backend_metal_select_penalized_logits;
    }

    if (strcmp(name, "ggml_backend_metal_buffer_park") == 0) {
        return (void *)ggml_backend_metal_buffer_park;
    }

    if (strcmp(name, "ggml_backend_metal_buffer_unpark") == 0) {
        return (void *)ggml_backend_metal_buffer_unpark;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static ggml_backend_reg_i ggml_backend_metal_reg_i = {
    /* .get_name         = */ ggml_backend_metal_reg_get_name,
    /* .get_device_count = */ ggml_backend_metal_reg_device_count,
    /* .get_device       = */ ggml_backend_metal_reg_device_get,
    /* .get_proc_address = */ ggml_backend_metal_get_proc_address,
};

static ggml_backend_dev_t ggml_backend_metal_device_init(ggml_backend_reg_t reg, int device) {
    return new ggml_backend_device {
        /* .iface   = */ ggml_backend_metal_device_i,
        /* .reg     = */ reg,
        /* .context = */ ggml_metal_device_get(device),
    };
}

static void ggml_backend_metal_device_free(ggml_backend_dev_t dev) {
    delete dev;
}

struct ggml_backend_device_deleter {
    void operator()(ggml_backend_dev_t ctx) {
        ggml_backend_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<ggml_backend_device, ggml_backend_device_deleter> ggml_backend_device_ptr;

ggml_backend_reg_t ggml_backend_metal_reg(void) {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);

        const char * env = getenv("GGML_METAL_DEVICES");
        if (env) {
            g_devices = atoi(env);
        }

        static std::vector<ggml_backend_device_ptr> devs;

        if (!initialized) {
            // workaround macOS limitation (kIOGPUCommandBufferCallbackErrorImpactingInteractivity) until proper fix becomes possible
            // ref: https://github.com/ggml-org/llama.cpp/issues/20141#issuecomment-4272947703
            setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", true);

            static ggml_backend_metal_reg_ptr reg_ctx(ggml_backend_metal_reg_init());

            for (int i = 0; i < g_devices; ++i) {
                auto * dev = ggml_backend_metal_device_init(&reg, i);
                devs.emplace_back(dev);

                reg_ctx->devices.push_back(dev);
            }

            reg = {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_metal_reg_i,
                /* .context     = */ reg_ctx.get(),
            };
        }

        initialized = true;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_metal_reg)
