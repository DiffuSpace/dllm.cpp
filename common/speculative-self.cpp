#include "speculative-self.h"
#include "speculative-penalty.h"
#include "common.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

static int best(const float * p, int n) {
    return std::max_element(p, p + n) - p;
}

static bool self_decode(llama_context * ctx, const std::vector<llama_token> & tokens, int pos, bool all,
                        ggml_logits_selection * selection, const llama_token * proposals,
                        const common_self_penalty * penalties, std::vector<ggml_logits_penalty_entry> * entries) {
    auto b     = llama_batch_init(tokens.size(), 0, 1);
    b.n_tokens = tokens.size();
    for (int i = 0; i < b.n_tokens; ++i) {
        b.token[i]     = tokens[i];
        b.pos[i]       = pos + i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = all || i == b.n_tokens - 1;
    }
    bool selected = false;
    auto consume = [&](ggml_backend_t backend, const ggml_tensor * logits) {
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (logits->ne[1] != b.n_tokens || b.n_tokens > GGML_LOGITS_MAX_ROWS) {
            return false;
        }
        ggml_logits_candidates candidates{};
        if (proposals) {
            // Causal row i predicts block[i + 1]. The last row supplies only the next argmax.
            candidates.count = b.n_tokens - 1;
            std::copy_n(proposals + 1, candidates.count, candidates.tokens);
            candidates.ratio = self_spec_acceptance_ratio;
            candidates.delta = self_spec_acceptance_delta;
        }
        const auto * verify = proposals ? &candidates : nullptr;
        if (penalties) {
            auto select = reinterpret_cast<ggml_select_penalized_logits_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_select_penalized_logits"));
            if (select) {
                const auto penalty = penalties->backend_penalty(b.n_tokens, !proposals, *entries);
                selected = select(backend, logits, verify, &penalty, selection);
            }
        } else {
            auto select = reinterpret_cast<ggml_select_logits_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_select_logits"));
            if (select) {
                selected = select(backend, logits, verify, selection);
            }
        }
        return selected;
    };
    int rc = selection ? llama_decode_with_logits(ctx, b, consume) : llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc) {
        throw std::runtime_error("decode: " + std::to_string(rc));
    }
    return selected;
}

bool common_self_decode(llama_context * ctx, const std::vector<llama_token> & tokens, int pos, bool all,
                        ggml_logits_selection * selection, const llama_token * proposals) {
    return self_decode(ctx, tokens, pos, all, selection, proposals, nullptr, nullptr);
}

static constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;

static std::vector<uint8_t> save(llama_context * c) {
    std::vector<uint8_t> s(llama_state_seq_get_size_ext(c, 0, flags));
    if (llama_state_seq_get_data_ext(c, s.data(), s.size(), 0, flags) != s.size()) {
        throw std::runtime_error("state save");
    }
    return s;
}

static void restore(llama_context * c, const std::vector<uint8_t> & s, int pos) {
    if (!s.empty() && llama_state_seq_set_data_ext(c, s.data(), s.size(), 0, flags) != s.size()) {
        throw std::runtime_error("state restore");
    }
    if (!llama_memory_seq_rm(llama_get_memory(c), 0, pos, -1)) {
        throw std::runtime_error("KV trim");
    }
}

static bool accept(const float * logits, int n, int token, bool exact) {
    if (exact) {
        return best(logits, n) == token;
    }
    float mx = *std::max_element(logits, logits + n);
    double z = 0, entropy = 0;
    static thread_local std::vector<double> exps;
    exps.resize(n);
    for (int i = 0; i < n; ++i) {
        exps[i] = std::exp(double(logits[i] - mx));
        z += exps[i];
    }
    const double log_z = std::log(z), log_floor = std::log(1e-12);
    for (int i = 0; i < n; ++i) {
        entropy -= exps[i] / z * std::max(double(logits[i] - mx) - log_z, log_floor);
    }
    // Higher entropy lowers the probability threshold, so the verifier can accept a non-greedy proposal.
    return exps[token] / z >= std::min(self_spec_acceptance_ratio, self_spec_acceptance_delta * std::exp(-entropy));
}

self_spec_round common_self_spec_step(llama_context * ctx, int pos, llama_token pending, const common_params_spec_self & opt,
                                     const common_self_penalty * penalties) {
    self_spec_round result;
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int nv = llama_vocab_n_tokens(vocab);
    const int width = opt.width;
    ggml_logits_selection selected{};
    const bool penalized = penalties && penalties->active(width);
    auto * selection = !opt.exact && width == 16 ? &selected : nullptr;
    auto * backend_penalties = penalized ? penalties : nullptr;
    std::vector<ggml_logits_penalty_entry> entries;
    std::vector<float> adjusted;
    auto logits = [&](int row, bool preview) {
        const float * raw = llama_get_logits_ith(ctx, row);
        if (!penalized) {
            return raw;
        }
        adjusted.assign(raw, raw + nv);
        penalties->apply(adjusted.data(), row, width, preview);
        return static_cast<const float *>(adjusted.data());
    };
    auto checkpoint = opt.rollback ? llama_checkpoint_masked_draft(ctx, 0, pos, width) : std::function<void()>{};
    auto state = checkpoint ? std::vector<uint8_t>{} : save(ctx);
    auto t     = Clock::now();
    // Draft [pending, MASK, ...] in one noncausal pass. Draft row j predicts the token at j,
    // so a block of width 16 supplies 15 proposals.
    std::vector<llama_token> block(width, llama_vocab_mask(vocab));
    block[0] = pending;
    llama_set_n_expert_used(ctx, 0);
    llama_set_causal_attn(ctx, false);

    if (self_decode(ctx, block, pos, true, selection, nullptr, backend_penalties, &entries)) {
        result.gpu_draft = true;
        for (int j = 1; j < width; ++j) {
            block[j] = selected.best[j];
        }
    } else {
        for (int j = 1; j < width; ++j) {
            block[j] = best(logits(j, true), nv);
        }
    }
    // Verification must start from the same prefix as drafting. Discard the preview state
    // before running the proposed block with causal attention.
    llama_set_causal_attn(ctx, true);
    if (checkpoint) {
        checkpoint();
    } else {
        restore(ctx, state, pos);
    }
    result.draft_s = seconds(t);
    t = Clock::now();
    llama_set_n_expert_used(ctx, opt.verify_experts);
    const bool device_selected = self_decode(ctx, block, pos, true, selection, block.data(), backend_penalties, &entries);
    // Causal row n predicts block[n + 1]. Accept consecutive proposals from the left:
    // after the first rejection, later rows were conditioned on a token we will discard.
    // Row n also supplies the next pending token, including when every proposal passes.
    int n = 0;
    if (device_selected) {
        result.gpu_verify = true;
        n = selected.accepted;
        pending = selected.best[n];
    } else {
        while (n < width - 1 && accept(logits(n, false), nv, block[n + 1], opt.exact)) {
            ++n;
        }
        pending = best(logits(n, false), nv);
    }
    result.verify_s = seconds(t);
    t = Clock::now();
    // Keep block[0] and the n accepted proposals. Verification evaluated the whole block,
    // so trim the suffix or restore the saved prefix and replay those n + 1 inputs.
    if (n + 1 < width) {
        if (opt.rollback) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + n + 1, -1)) {
                throw std::runtime_error("recurrent rollback");
            }
        } else {
            restore(ctx, state, pos);
            common_self_decode(ctx, { block.begin(), block.begin() + n + 1 }, pos, false);
        }
    }
    result.commit_s = seconds(t);
    result.tokens.assign(block.begin() + 1, block.begin() + n + 1);
    result.tokens.push_back(pending);
    return result;
}
