#pragma once

#include "common.cuh"
#include "../ggml-logits-penalty.h"

bool ggml_cuda_select_logits(ggml_backend_t backend, const ggml_tensor * logits,
                             const ggml_logits_candidates * candidates, ggml_logits_selection * result);
bool ggml_cuda_select_penalized_logits(ggml_backend_t backend, const ggml_tensor * logits,
    const ggml_logits_candidates * candidates, const ggml_logits_penalty * penalty, ggml_logits_selection * result);
