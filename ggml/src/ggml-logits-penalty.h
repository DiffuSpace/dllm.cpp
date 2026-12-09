#pragma once

#include "ggml-backend.h"

// Private backend extension. Penalties apply to a scratch copy of the logits.
struct ggml_logits_penalty_entry {
    int32_t token;
    float additive;
};

struct ggml_logits_penalty {
    const struct ggml_logits_penalty_entry * entries;
    int32_t n_entries;
    float repetition;
    const int32_t * stops;
    int32_t n_stops;
    float length[GGML_LOGITS_MAX_ROWS];
    int32_t think_token;
    int32_t think_row;
    float think_bias;
};

typedef bool (*ggml_select_penalized_logits_t)(ggml_backend_t, const struct ggml_tensor *,
    const struct ggml_logits_candidates *, const struct ggml_logits_penalty *, struct ggml_logits_selection *);
