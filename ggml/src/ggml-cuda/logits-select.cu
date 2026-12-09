#include "logits-select.cuh"
#include "ggml-backend-impl.h"

#ifdef GGML_CUDA_USE_CUB
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace {
constexpr int threads = 256, tile_size = 1024;

struct selection_work {
    ggml_logits_selection output;
    int pass[GGML_LOGITS_MAX_ROWS];
    int invalid;
};

struct row_stats {
    float  maximum[GGML_LOGITS_MAX_ROWS];
    double z[GGML_LOGITS_MAX_ROWS];
};

struct maximum {
    float value;
    int   index;
};

struct selection_scratch {
    row_stats stats;
    selection_work work;
};

struct better_maximum {
    __device__ maximum operator()(maximum a, maximum b) const {
        return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
    }
};

__device__ maximum block_max(maximum value) {
    using reduce = cub::BlockReduce<maximum, threads>;
    __shared__ reduce::TempStorage storage;
    return reduce(storage).Reduce(value, better_maximum{});
}

__device__ double block_sum(double value) {
    using reduce = cub::BlockReduce<double, threads>;
    __shared__ reduce::TempStorage storage;
    return reduce(storage).Sum(value);
}

__global__ void tile_maxima(const float * logits, int vocab, maximum * tiles, selection_work * result) {
    int     r = blockIdx.y, tile = blockIdx.x, start = tile * tile_size;
    maximum best = { -CUDART_INF_F, INT_MAX };
    for (int i = start + threadIdx.x; i < min(start + tile_size, vocab); i += threads) {
        float x = logits[size_t(r) * vocab + i];
        if (isnan(x)) {
            atomicOr(&result->invalid, 1);
        }
        best = better_maximum{}(best, { x, i });
    }
    best = block_max(best);
    if (threadIdx.x == 0) {
        tiles[r * gridDim.x + tile] = best;
    }
}

__global__ void row_maxima(const float *          logits,
                           int                    vocab,
                           int                    count,
                           const maximum *        tiles,
                           selection_work *       result,
                           row_stats *            stats,
                           ggml_logits_candidates candidates) {
    int     r    = blockIdx.x;
    maximum best = { -CUDART_INF_F, INT_MAX };
    for (int i = threadIdx.x; i < count; i += threads) {
        best = better_maximum{}(best, tiles[r * count + i]);
    }
    best = block_max(best);
    if (threadIdx.x == 0) {
        result->output.best[r] = best.index;
        stats->maximum[r]      = best.value;
        if (!isfinite(best.value)) {
            atomicOr(&result->invalid, 1);
        }
        if (r < candidates.count) {
            const double relative = exp(double(logits[size_t(r) * vocab + candidates.tokens[r]] - best.value));
            // These bounds decide obvious hits and misses without an entropy reduction.
            if (relative > candidates.delta + 1e-12) {
                result->pass[r] = 1;
            } else if (relative < (fmin(candidates.ratio, candidates.delta) - 1e-12) / vocab) {
                result->pass[r] = 0;
            } else {
                result->pass[r] = 2;
            }
        }
    }
}

// Only rows whose probability bounds were inconclusive read the vocabulary again.
template <bool entropy>
__global__ void tile_sums(const float *          logits,
                          int                    vocab,
                          const row_stats *      stats,
                          const selection_work * result,
                          double *               parts) {
    int r = blockIdx.y;
    if (result->pass[r] != 2) {
        return;
    }
    int          start = blockIdx.x * tile_size;
    double       sum   = 0;
    const double z     = entropy ? stats->z[r] : 1.0;
    const double log_z = entropy ? log(z) : 0;
    for (int i = start + threadIdx.x; i < min(start + tile_size, vocab); i += threads) {
        double diff   = double(logits[size_t(r) * vocab + i] - stats->maximum[r]);
        double weight = exp(diff);
        sum += entropy ? -(weight / z) * fmax(diff - log_z, log(1e-12)) : weight;
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        parts[r * gridDim.x + blockIdx.x] = sum;
    }
}

template <bool entropy>
__global__ void finish_sums(const float *          logits,
                            int                    vocab,
                            int                    count,
                            const double *         parts,
                            row_stats *            stats,
                            selection_work *       result,
                            ggml_logits_candidates candidates) {
    int r = blockIdx.x;
    if (result->pass[r] != 2) {
        return;
    }
    double sum = 0;
    for (int i = threadIdx.x; i < count; i += threads) {
        sum += parts[r * count + i];
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        if (!entropy) {
            stats->z[r] = sum;
        } else {
            const double probability =
                exp(double(logits[size_t(r) * vocab + candidates.tokens[r]] - stats->maximum[r])) / stats->z[r];
            const double threshold = fmin(candidates.ratio, candidates.delta * exp(-sum));
            // Parallel double reductions can round differently from the serial CPU sum.
            // Defer a threshold tie or nonfinite result to the existing CPU implementation.
            if (!isfinite(probability) || !isfinite(sum) ||
                fabs(probability - threshold) <= 1e-9 * fmax(probability, threshold)) {
                atomicOr(&result->invalid, 1);
            }
            result->pass[r] = probability >= threshold;
        }
    }
}

__global__ void prefix_length(selection_work * result, int count) {
    int n = 0;
    while (n < count && result->pass[n]) {
        ++n;
    }
    result->output.accepted = n;
}

__global__ void apply_response_penalty(float * logits, int vocab, const ggml_logits_penalty_entry * entries,
                                       int count, float repetition) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const auto entry = entries[i];
        float & score = logits[size_t(blockIdx.y) * vocab + entry.token];
        const float adjusted = score - entry.additive;
        score = adjusted > 0 ? __fdiv_rn(adjusted, repetition) : adjusted * repetition;
    }
}

__global__ void apply_response_bias(float * logits, int vocab, const int32_t * stops,
                                    ggml_logits_penalty penalty) {
    const int row = blockIdx.x;
    float * scores = logits + size_t(row) * vocab;
    if (penalty.length[row] != 0) {
        for (int i = 0; i < penalty.n_stops; ++i) {
            scores[stops[i]] += penalty.length[row];
        }
    }
    if (row == penalty.think_row && penalty.think_bias != 0) {
        scores[penalty.think_token] += penalty.think_bias;
    }
}

}  // namespace

bool ggml_cuda_select_penalized_logits(ggml_backend_t backend, const ggml_tensor * res,
        const ggml_logits_candidates * candidates, const ggml_logits_penalty * penalty, ggml_logits_selection * result) {
    if (res->ne[1] < 1 || res->ne[1] > GGML_LOGITS_MAX_ROWS || res->ne[0] < 1 || res->ne[0] > INT_MAX - tile_size ||
        res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || !ggml_is_matrix(res)) {
        return false;
    }
    const int rows  = res->ne[1];
    const int vocab = res->ne[0];
    const ggml_logits_candidates test = candidates ? *candidates : ggml_logits_candidates{};
    if (test.count < 0 || test.count > rows ||
        (test.count && (!(test.ratio > 0 && test.ratio <= 1) || !(test.delta > 0 && test.delta <= 1)))) {
        return false;
    }
    for (int r = 0; r < test.count; ++r) {
        if (test.tokens[r] < 0 || test.tokens[r] >= vocab) {
            return false;
        }
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    auto stream = ctx->stream();
    const int count = (vocab + tile_size - 1) / tile_size;
    const bool adjust = penalty && (penalty->n_entries || penalty->n_stops || penalty->think_bias != 0);
    const size_t parts_offset = sizeof(selection_scratch);
    const size_t tiles_offset = parts_offset + size_t(test.count) * count * sizeof(double);
    const size_t logits_offset = tiles_offset + size_t(rows) * count * sizeof(maximum);
    const size_t logits_bytes = adjust ? size_t(rows) * vocab * sizeof(float) : 0;
    const size_t entries_offset = logits_offset + logits_bytes;
    const size_t stops_offset = entries_offset + (adjust ? penalty->n_entries * sizeof(ggml_logits_penalty_entry) : 0);
    const size_t required = stops_offset + (adjust ? penalty->n_stops * sizeof(int32_t) : 0);
    // Avoid reallocating when the committed response gains a few token IDs.
    const size_t scratch_bytes = GGML_PAD(required, 64 * 1024);
    auto & buffer = ctx->logits_selection_scratch;
    if (!buffer || ggml_backend_buffer_get_size(buffer) < scratch_bytes) {
        ggml_backend_buffer_free(buffer);
        buffer = ggml_backend_alloc_buffer(backend, scratch_bytes);
        if (!buffer) {
            return false;
        }
    }
    auto * scratch = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    auto * header = reinterpret_cast<selection_scratch *>(scratch);
    auto * gpu = &header->work;
    auto * stats = &header->stats;
    auto * parts = reinterpret_cast<double *>(scratch + parts_offset);
    auto * tiles = reinterpret_cast<maximum *>(scratch + tiles_offset);
    auto * logits = static_cast<const float *>(res->data);
    if (adjust) {
        // Preserve the source for the CPU fallback on an ambiguous verify result.
        auto * adjusted = reinterpret_cast<float *>(scratch + logits_offset);
        auto * entries = reinterpret_cast<ggml_logits_penalty_entry *>(scratch + entries_offset);
        auto * stops = reinterpret_cast<int32_t *>(scratch + stops_offset);
        CUDA_CHECK(cudaMemcpyAsync(adjusted, logits, logits_bytes, cudaMemcpyDeviceToDevice, stream));
        logits = adjusted;
        if (penalty->n_entries) {
            CUDA_CHECK(cudaMemcpyAsync(entries, penalty->entries,
                penalty->n_entries * sizeof(ggml_logits_penalty_entry), cudaMemcpyHostToDevice, stream));
            const int blocks = (penalty->n_entries + threads - 1) / threads;
            apply_response_penalty<<<dim3(blocks, rows), threads, 0, stream>>>(
                adjusted, vocab, entries, penalty->n_entries, penalty->repetition);
        }
        if (penalty->n_stops) {
            CUDA_CHECK(cudaMemcpyAsync(stops, penalty->stops,
                penalty->n_stops * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (penalty->n_stops || penalty->think_bias != 0) {
            apply_response_bias<<<rows, 1, 0, stream>>>(adjusted, vocab, stops, *penalty);
        }
    }
    CUDA_CHECK(cudaMemsetAsync(gpu, 0, sizeof(selection_work), stream));
    tile_maxima<<<dim3(count, rows), threads, 0, stream>>>(logits, vocab, tiles, gpu);
    row_maxima<<<rows, threads, 0, stream>>>(logits, vocab, count, tiles, gpu, stats, test);
    if (test.count) {
        tile_sums<false>
            <<<dim3(count, test.count), threads, 0, stream>>>(logits, vocab, stats, gpu, parts);
        finish_sums<false><<<test.count, threads, 0, stream>>>(logits, vocab, count, parts, stats, gpu, test);
        tile_sums<true>
            <<<dim3(count, test.count), threads, 0, stream>>>(logits, vocab, stats, gpu, parts);
        finish_sums<true><<<test.count, threads, 0, stream>>>(logits, vocab, count, parts, stats, gpu, test);
        prefix_length<<<1, 1, 0, stream>>>(gpu, test.count);
    }
    CUDA_CHECK(cudaGetLastError());
    selection_work host;
    CUDA_CHECK(cudaMemcpyAsync(&host, gpu, sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host.invalid) {
        return false;
    }
    *result = host.output;
    return true;
}

bool ggml_cuda_select_logits(ggml_backend_t backend, const ggml_tensor * logits,
                             const ggml_logits_candidates * candidates, ggml_logits_selection * result) {
    return ggml_cuda_select_penalized_logits(backend, logits, candidates, nullptr, result);
}

#endif
