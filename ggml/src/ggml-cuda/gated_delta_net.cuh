#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_gated_delta_net_replay(ggml_backend_t backend, ggml_tensor * bank, int slot);
void ggml_cuda_op_recurrent_attn_preview(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
