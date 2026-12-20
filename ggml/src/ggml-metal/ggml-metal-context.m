#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"
#import "../ggml-logits-penalty.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    id<MTLBuffer> logits_scratch;
    ggml_metal_event_t ev_cpy; // for async copies

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_fusion;
    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;
    int debug_fusion;

    // how many times a given op was fused
    uint64_t fuse_cnt[GGML_OP_COUNT];

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers
    int n_nodes_0;      // number of nodes submitted by the main thread
    int n_nodes_1;      // remaining number of nodes submitted by the n_cb threads
    int n_nodes_per_cb;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;
    int cascade_offset;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
    // Show all the Metal device instances in the system
    NSArray * devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
        GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
    }
    [devices release]; // since it was created by a *Copy* C method
#endif

    // init context
    ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
    if (queue == nil) {
        GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
        return NULL;
    }

    res->dev = dev;
    res->lib = ggml_metal_device_get_library(dev);
    if (res->lib == NULL) {
        GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
        GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

        res->lib = ggml_metal_library_init(dev);
        if (res->lib == NULL) {
            GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

            free(res);

            return NULL;
        }
    }

    res->ev_cpy = ggml_metal_device_event_init(dev);

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

    res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

    res->use_fusion      = getenv("GGML_METAL_FUSION_DISABLE") == nil;
    res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

    {
        const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
        res->debug_graph = val ? atoi(val) : 0;
    }

    {
        const char * val = getenv("GGML_METAL_FUSION_DEBUG");
        res->debug_fusion = val ? atoi(val) : 0;
    }

    res->use_graph_optimize = true;

    if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
        res->use_graph_optimize = false;
    }

    memset(res->fuse_cnt, 0, sizeof(res->fuse_cnt));

    GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, res->use_fusion         ? "true" : "false");
    GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
    GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

    res->capture_compute = 0;
    res->capture_started = false;
    res->capture_scope = nil;

    {
        const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
        if (val) {
            res->capture_compute = atoi(val);
        }
    }

    res->has_error = false;

    res->gf = nil;
    res->encode_async = nil;
    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        res->cmd_bufs[i].obj = nil;
    }

    res->cmd_bufs_ext = [[NSMutableArray alloc] init];

    res->cmd_buf_last = nil;

    res->pipelines_ext = ggml_metal_pipelines_init();

    return res;
}

void ggml_metal_free(ggml_metal_t ctx) {
    [ctx->logits_scratch release];
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->debug_fusion > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ctx->fuse_cnt[i] == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_op_name((enum ggml_op) i), ctx->fuse_cnt[i]);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

// Reduce 256-logit tiles and merge them on Metal. The host reads one summary per row.
struct logits_tile {
    float maximum;
    int   index;
    float mass, moment, candidate;
};

bool ggml_metal_select_logits(ggml_metal_t                          ctx,
                              const struct ggml_tensor *            logits,
                              const struct ggml_logits_candidates * candidates,
                              const struct ggml_logits_penalty *    penalty,
                              struct ggml_logits_selection *        result) {
    if (!logits || !result || !ggml_metal_device_get_props(ctx->dev)->has_simdgroup_reduction ||
        logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) || logits->ne[0] < 1 ||
        logits->ne[0] > INT32_MAX / GGML_LOGITS_MAX_ROWS || logits->ne[1] < 1 || logits->ne[1] > GGML_LOGITS_MAX_ROWS ||
        logits->ne[2] != 1 || logits->ne[3] != 1) {
        return false;
    }
    const int rows = logits->ne[1], vocab = logits->ne[0], tiles = (vocab + 255) / 256;
    int       count = candidates ? candidates->count : 0;
    if (count < 0 || count > rows || (count && (!(candidates->ratio > 0) || !(candidates->delta > 0)))) {
        return false;
    }
    int args[2 + GGML_LOGITS_MAX_ROWS] = { vocab, count };
    for (int r = 0; r < count; ++r) {
        args[r + 2] = candidates->tokens[r];
        if (args[r + 2] < 0 || args[r + 2] >= vocab) {
            return false;
        }
    }
    @autoreleasepool {
        const char *                           name = "kernel_logits_tiles";
        struct ggml_metal_pipeline_with_params pipeline =
            ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
        if (!pipeline.pipeline || ggml_metal_pipeline_simd_width(pipeline) != 32 ||
            ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 128) {
            return false;
        }
        id<MTLDevice> device       = ggml_metal_device_get_obj(ctx->dev);
        const bool apply_history = penalty && penalty->n_entries;
        const bool apply_bias = penalty && (penalty->n_stops || penalty->think_bias != 0);
        const bool adjust = apply_history || apply_bias;
        struct ggml_metal_pipeline_with_params history_pipeline = {0}, bias_pipeline = {0};
        if (apply_history) {
            const char * kernel = "kernel_logits_penalty";
            history_pipeline = ggml_metal_library_compile_pipeline(ctx->lib, kernel, kernel, NULL);
            if (!history_pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(history_pipeline) < 128) {
                return false;
            }
        }
        if (apply_bias) {
            const char * kernel = "kernel_logits_response_bias";
            bias_pipeline = ggml_metal_library_compile_pipeline(ctx->lib, kernel, kernel, NULL);
            if (!bias_pipeline.pipeline) {
                return false;
            }
        }
        const size_t final_offset = (size_t) rows * tiles * sizeof(struct logits_tile);
        size_t scratch_size = final_offset + rows * sizeof(struct logits_tile);
        size_t adjusted_offset = 0, entries_offset = 0, stops_offset = 0;
        if (adjust) {
            adjusted_offset = (scratch_size + 255) & ~(size_t) 255;
            entries_offset = adjusted_offset + GGML_PAD(ggml_nbytes(logits), 256);
            stops_offset = entries_offset + GGML_PAD(penalty->n_entries * sizeof(struct ggml_logits_penalty_entry), 256);
            scratch_size = stops_offset + MAX(penalty->n_stops, 1) * sizeof(int32_t);
        }
        if (ctx->logits_scratch.length < scratch_size) {
            id<MTLBuffer> scratch = [device newBufferWithLength:scratch_size options:MTLResourceStorageModeShared];
            if (!scratch) {
                return false;
            }
            [ctx->logits_scratch release];
            ctx->logits_scratch = scratch;
        }
        id<MTLBuffer>                          summaries    = ctx->logits_scratch;
        const char *                           finish       = "kernel_logits_finish";
        struct ggml_metal_pipeline_with_params reduce =
            ggml_metal_library_compile_pipeline(ctx->lib, finish, finish, NULL);
        if (!reduce.pipeline || ggml_metal_pipeline_simd_width(reduce) != 32) {
            return false;
        }
        id<MTLCommandQueue>  queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd   = [queue commandBuffer];
        struct ggml_metal_buffer_id source = ggml_metal_get_buffer_id(logits);
        if (adjust) {
            id<MTLBlitCommandEncoder> copy = [cmd blitCommandEncoder];
            [copy copyFromBuffer:source.metal sourceOffset:source.offs
                        toBuffer:summaries destinationOffset:adjusted_offset size:ggml_nbytes(logits)];
            [copy endEncoding];
            source = (struct ggml_metal_buffer_id) { summaries, adjusted_offset };
        }
        ggml_metal_encoder_t enc   = ggml_metal_encoder_init(cmd, false);
        if (apply_history) {
            memcpy((char *) summaries.contents + entries_offset, penalty->entries,
                   penalty->n_entries * sizeof(struct ggml_logits_penalty_entry));
            int penalty_args[] = { vocab, penalty->n_entries };
            float repetition = penalty->repetition;
            ggml_metal_encoder_set_pipeline(enc, history_pipeline);
            ggml_metal_encoder_set_buffer(enc, source, 0);
            ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { summaries, entries_offset }, 1);
            ggml_metal_encoder_set_bytes(enc, penalty_args, sizeof(penalty_args), 2);
            ggml_metal_encoder_set_bytes(enc, &repetition, sizeof(repetition), 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, (penalty->n_entries + 127) / 128, rows, 1, 128, 1, 1);
            ggml_metal_encoder_memory_barrier(enc);
        }
        if (apply_bias) {
            if (penalty->n_stops) {
                memcpy((char *) summaries.contents + stops_offset, penalty->stops, penalty->n_stops * sizeof(int32_t));
            }
            int bias_args[] = { vocab, penalty->n_stops, penalty->think_token, penalty->think_row };
            float biases[GGML_LOGITS_MAX_ROWS + 1];
            memcpy(biases, penalty->length, sizeof(penalty->length));
            biases[GGML_LOGITS_MAX_ROWS] = penalty->think_bias;
            ggml_metal_encoder_set_pipeline(enc, bias_pipeline);
            ggml_metal_encoder_set_buffer(enc, source, 0);
            ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { summaries, stops_offset }, 1);
            ggml_metal_encoder_set_bytes(enc, bias_args, sizeof(bias_args), 2);
            ggml_metal_encoder_set_bytes(enc, biases, sizeof(biases), 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, rows, 1, 1, 1, 1, 1);
            ggml_metal_encoder_memory_barrier(enc);
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_buffer(enc, source, 0);
        ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { summaries, 0 }, 1);
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (tiles + 3) / 4, rows, 1, 128, 1, 1);
        ggml_metal_encoder_memory_barrier(enc);
        ggml_metal_encoder_set_pipeline(enc, reduce);
        ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { summaries, 0 }, 0);
        ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { summaries, final_offset }, 1);
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, rows, 1, 1, 32, 1, 1);
        ggml_metal_encoder_end_encoding(enc);
        ggml_metal_encoder_free(enc);
        [cmd commit];
        [cmd waitUntilCompleted];
        const struct logits_tile * stats =
            (const struct logits_tile *) ((const char *) summaries.contents + final_offset);
        bool ok          = cmd.status == MTLCommandBufferStatusCompleted;
        result->accepted = 0;
        for (int r = 0; ok && r < rows; ++r) {
            if (!isfinite(stats[r].maximum)) {
                ok = false;
                break;
            }
            result->best[r] = stats[r].index;
            if (r >= count || result->accepted != r) {
                continue;
            }
            double mass = stats[r].mass, moment = stats[r].moment;
            double entropy   = log(mass) - moment / mass;
            double log_p     = (double) stats[r].candidate - stats[r].maximum - log(mass);
            double threshold = fmin(log(candidates->ratio), log(candidates->delta) - entropy);
            // Clipping log(p) at log(1e-12) changes entropy by at most vocab * 1e-12/e.
            // Resolve numerically marginal decisions with the reference CPU implementation.
            if (!isfinite(log_p) || !isfinite(threshold) || fabs(log_p - threshold) < 1e-4 + vocab * 1e-12) {
                ok = false;
                break;
            }
            result->accepted += log_p >= threshold;
        }
        return ok;
    }
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        ggml_backend_buffer_t storage = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        ggml_metal_buffer_invalidate_tiles(storage->context);
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];
        ggml_backend_buffer_t storage = dst->view_src ? dst->view_src->buffer : dst->buffer;
        ggml_metal_buffer_invalidate_tiles(storage->context);

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_nodes_0 are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = MIN(n_main, gf->n_nodes);
        ctx->n_nodes_1 = gf->n_nodes - ctx->n_nodes_0;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            ctx->capture_compute = -1;

            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error]) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s'\n", __func__, [[error localizedDescription] UTF8String]);
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // On a single Clover graph, submit the first input projection before
        // encoding the rest of the initial segment. Keep the original
        // boundary for the large command buffer on the encoding queue.
        ctx->cascade_offset = 0;
        if (ggml_metal_clover_active() && n_cb == 1 && !use_capture && !ctx->abort_callback) {
            for (int i = 0; i < ctx->n_nodes_0; ++i) {
                const struct ggml_tensor * op = gf->nodes[i];
                if (op->op == GGML_OP_CUSTOM && ggml_metal_is_input_panels(op)) {
                    ++i;
                    const int end = ctx->n_nodes_0;
                    id<MTLCommandBuffer> first = [queue commandBufferWithUnretainedReferences];
                    if (ctx->cmd_bufs[n_cb].obj) {
                        [ctx->cmd_bufs[n_cb].obj release];
                    }
                    ctx->cmd_bufs[n_cb].obj = [first retain];
                    [ctx->cmd_bufs_ext addObject:first];
                    [first retain];
                    ctx->n_nodes_0 = i;
                    [first enqueue];
                    ctx->encode_async(n_cb);
                    ctx->n_nodes_0 = end;
                    ctx->cascade_offset = i;
                    break;
                }
            }
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    return GGML_STATUS_ABORTED;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            ctx->capture_started = false;
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    // A scheduled width-16 graph reuses these layouts across decode rounds.
    // Invalidation makes subsequent encodes fall back to the original weights.
    if (ggml_metal_device_get_props(ctx->dev)->has_tensor) {
        @autoreleasepool {
            for (int i = 0; i < gf->n_nodes; ++i) {
                const struct ggml_tensor * op = gf->nodes[i];
                if (op->op == GGML_OP_MUL_MAT && op->ne[1] == 16 && ggml_is_matrix(op)) {
                    enum ggml_metal_weight_layout layout = ggml_metal_weight_layout_for(op->src[0]);
                    if (layout != GGML_METAL_WEIGHT_PLAIN) {
                        ggml_metal_weight_tiles(op->src[0], layout, true);
                    }
                }
            }
        }
    }

    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    // Dispatch workers do not inherit the calling thread's model selection.
    const bool clover = ggml_metal_clover_active();
    ctx->encode_async = Block_copy(^(size_t iter) {
        const bool previous = ggml_metal_set_clover_active(clover);
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        const int n_nodes_0 = ctx->n_nodes_0;
        const int n_nodes_1 = ctx->n_nodes_1;

        const int n_nodes_per_cb = ctx->n_nodes_per_cb;

        int idx_start = ctx->cascade_offset;
        int idx_end   = n_nodes_0;

        if (cb_idx < n_cb_l) {
            idx_start = n_nodes_0 + (                                         (cb_idx + 0) * n_nodes_per_cb);
            idx_end   = n_nodes_0 + (MIN((cb_idx == n_cb_l - 1) ? n_nodes_1 : (cb_idx + 1) * n_nodes_per_cb, n_nodes_1));
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            idx_start,
            idx_end,
            ctx->use_fusion,
            ctx->use_concurrency,
            ctx->capture_compute,
            ctx->debug_graph,
            ctx->debug_fusion);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);
        ggml_metal_set_clover_active(previous);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}

// Reconstruct the committed prefix on the same queue as model execution.
void ggml_metal_replay_states(ggml_metal_t ctx, struct ggml_tensor * const * banks, size_t n, int slot, int origin) {
    GGML_ASSERT(slot > 0 && slot <= 16 && origin >= 0 && origin <= 16 && n > 0);
    @autoreleasepool {
        const char * name = "clover_replay_eight";
        struct ggml_metal_pipeline_with_params p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
        GGML_ASSERT(p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p) >= 128);
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        // Each dispatch owns a disjoint recurrent layer bank.
        ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd, true);
        ggml_metal_encoder_set_pipeline(enc, p);
        uint32_t slots[] = {(uint32_t)slot, (uint32_t)origin};
        ggml_metal_encoder_set_bytes(enc, slots, sizeof(slots), 1);
        for (size_t i = 0; i < n; ++i) {
            GGML_ASSERT(banks[i]->ne[0] == 32 * 128 * 128 && banks[i]->ne[1] == 18);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(banks[i]), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, 256, 1, 1, 64, 1, 1);
        }
        ggml_metal_encoder_end_encoding(enc);
        ggml_metal_encoder_free(enc);
        [cmd commit];
        [cmd waitUntilCompleted];
        GGML_ASSERT(cmd.status == MTLCommandBufferStatusCompleted);
    }
}
