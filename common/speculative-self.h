#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <vector>

inline constexpr double self_spec_acceptance_ratio = 0.9;
inline constexpr double self_spec_acceptance_delta = 0.6;

struct common_params;
struct common_params_spec_self;
class common_self_penalty;

bool common_self_can_use_clover(const common_params & params, const common_params_spec_self & opt);

llama_context * common_self_init_context(llama_model * model, llama_context_params cparams, const common_params & params);

struct self_spec_round {
    // Accepted draft tokens followed by the verifier's next token.
    std::vector<llama_token> tokens;
    bool gpu_draft = false;
    bool gpu_verify = false;
    double draft_s, verify_s, commit_s;
};

bool common_self_decode(llama_context * ctx, const std::vector<llama_token> & tokens, int pos,
                        bool all, ggml_logits_selection * selection = nullptr,
                        const llama_token * proposals = nullptr);

// Sequence zero holds [0, pos). The pending token was emitted by the preceding round.
self_spec_round common_self_spec_step(llama_context * ctx, int pos, llama_token pending, const common_params_spec_self & opt,
                                     const common_self_penalty * penalties = nullptr,
                                     bool predict_length = false, int * draft_limit = nullptr);
