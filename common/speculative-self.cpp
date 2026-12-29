#include "speculative-self.h"
#include "speculative-penalty.h"
#include "common.h"
#include "log.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <map>

using Clock = std::chrono::steady_clock;

bool common_self_can_use_clover(const common_params & params, const common_params_spec_self & opt) {
    return params.n_parallel == 1 && opt.rollback && !opt.exact && opt.width == 16 && opt.verify_experts == 6 &&
           params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
           !params.no_kv_offload && params.lora_adapters.empty() && !params.moe_slot_bank && !params.repack_experts;
}

llama_context * common_self_init_context(llama_model * model, llama_context_params cparams, const common_params & params) {
    // Reserve the replay row on the loader thread. Inference may run on a different thread.
    llama_clover_session session(common_self_can_use_clover(params, params.speculative.self) ? model : nullptr);
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    bool packed;
    if (!ctx || !session.prepare_experts(ctx.get(), packed)) {
        return nullptr;
    }
    if (packed) {
        LOG_INF("Clover: packed expert weights for prefill and decode\n");
    } else if (session.reg) {
        LOG_INF("Clover: using original expert weights for prefill and decode\n");
    }
    return ctx.release();
}

static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

static int best(const float * p, int n) {
    return std::max_element(p, p + n) - p;
}

struct delayed_head {
    int prefix = 0;
    std::vector<float> hidden;
    ggml_logits_selection full{};
    bool confirmed = false;
};

static bool self_decode(llama_context * ctx, const std::vector<llama_token> & tokens, int pos, bool all,
                        ggml_logits_selection * selection, const llama_token * proposals,
                        const common_self_penalty * penalties, std::vector<ggml_logits_penalty_entry> * entries,
                        float * confidence = nullptr, int verify_rows = 16, float * ratios = nullptr,
                        delayed_head * head = nullptr) {
    auto b = llama_batch_init(tokens.size(), 0, 1);
    b.n_tokens = tokens.size();
    for (int i = 0; i < b.n_tokens; ++i) {
        if (b.token) {
            b.token[i] = tokens[i];
        }
        b.pos[i]       = pos + i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = all || i == b.n_tokens - 1;
    }
    const ggml_tensor * paired_logits = nullptr;
    bool selected = false;
    auto consume = [&](ggml_backend_t backend, const ggml_tensor * logits) {
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (logits->ne[1] != b.n_tokens || b.n_tokens > GGML_LOGITS_MAX_ROWS) {
            return false;
        }
        if (paired_logits && logits->view_src == paired_logits && logits->view_offs == 0) {
            selected = true;
            return true;
        }
        if (confidence && ratios) {
            using fn = bool (*)(ggml_backend_t, const ggml_tensor *, ggml_logits_selection *, float *, float *);
            auto select = reinterpret_cast<fn>(ggml_backend_reg_get_proc_address(reg, "clover_select_margin"));
            if (select && select(backend, logits, selection, confidence, ratios)) {
                selected = true;
                return true;
            }
            ratios[0] = -1.0f; // Ordinary selection requires a full-width verifier.
        }
        ggml_logits_candidates candidates{};
        if (proposals) {
            // Causal row i predicts block[i + 1]. The last row supplies only the next argmax.
            candidates.count = b.n_tokens - 1;
            // The auxiliary projection has already supplied the exact
            // candidates. Row j-1 is still valid when input j is wrong.
            const auto * exact = head && head->confirmed ? head->full.best : proposals;
            std::copy_n(exact + 1, candidates.count, candidates.tokens);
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
    int rc;
    if (head) {
        auto auxiliary = [&](ggml_backend_t backend, const ggml_tensor * output) {
            if (!proposals) {
                GGML_ASSERT(output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) && output->ne[0] == 2048 &&
                            output->ne[1] == 16);
                head->hidden.resize(ggml_nelements(output));
                ggml_backend_synchronize(backend);
                ggml_backend_tensor_get(output, head->hidden.data(), 0, ggml_nbytes(output));
                return true;
            }
            const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            // Both heads have already been projected. Select their winners in
            // one submission, falling back to the regular callbacks on failure.
            if (!penalties && selection && b.n_tokens == 16) {
                using pair_fn = bool (*)(ggml_backend_t, const ggml_tensor *, const ggml_logits_candidates *,
                                         ggml_logits_selection *, ggml_logits_selection *);
                auto pair = reinterpret_cast<pair_fn>(ggml_backend_reg_get_proc_address(reg, "clover_select_pair"));
                ggml_logits_candidates params{};
                params.count = 15;
                params.ratio = self_spec_acceptance_ratio;
                params.delta = self_spec_acceptance_delta;
                if (pair && pair(backend, output, &params, selection, &head->full)) {
                    paired_logits = output->view_src;
                    head->confirmed = true;
                    return true;
                }
            }
            auto select = reinterpret_cast<ggml_select_logits_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_select_logits"));
            if (output->ne[0] == 248320 && output->ne[1] == 16 && select) {
                head->confirmed = select(backend, output, nullptr, &head->full);
            }
            return head->confirmed;
        };
        rc = llama_decode_clover_head(ctx, b, head->prefix, verify_rows, proposals ? head->hidden.data() : nullptr,
                                      consume, auxiliary);
        if (!rc && (head->hidden.empty() || (proposals && !head->confirmed))) {
            rc = -1; // Never commit unconfirmed proposals.
        }
    } else if (verify_rows < 16) {
        rc = llama_decode_clover_head(ctx, b, 0, verify_rows, nullptr, consume, {});
    } else {
        rc = selection ? llama_decode_with_logits(ctx, b, consume) : llama_decode(ctx, b);
    }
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

// A short prefix is a scheduling hint. Full-vocabulary verification decides
// acceptance and retries at the original width if the prefix runs out.
static int clover_verify_length(const std::vector<llama_token> & tokens, const float * prob, const float * ratio) {
    constexpr int width = 16;
    constexpr double budget = 3.2;
    double risk = 0, recent = 0, drop = 0, last = 0;
    for (int j = 1; j <= width - 3; ++j) {
        const double p = prob[j], r = ratio[j];
        if (!(p > 0 && p <= 1 && r >= 0 && r <= 1)) {
            break;
        }
        // An uncertain duplicate often starts a discarded suffix.
        if (tokens[j] == tokens[j - 1] && p < 0.75) {
            const double prev = prob[j - 1];
            return j > 1 && (1 - prev) * p >= 0.8 * prev ? j - 1 : j;
        }

        // Squared runner-up ratios emphasize near ties. Track the whole
        // prefix and a shorter window to catch a sudden cluster of ties.
        risk += r * r;
        recent = 0.5 * recent + r * r;
        const double loss = -std::log(p);
        drop = 0.75 * drop + std::max(0.0, loss - last);
        last = loss;
        if (risk >= budget) {
            return r <= 0.85 ? j - 1 : j;
        }
        // Trust local evidence only if the next proposal is at least as
        // ambiguous. Otherwise a transient dip can cause a full retry.
        const double next = ratio[j + 1];
        const double scale = 1 + 2 * next * next;
        if (next >= r && (recent * scale >= budget || drop * scale >= 4.1)) {
            return j;
        }
        // A jump in confidence can signal a displaced suffix.
        if (j >= 2 && risk * (prob[j + 1] - p) >= 0.55) {
            return j;
        }
    }
    return width;
}

self_spec_round common_self_spec_step(llama_context * ctx, int pos, llama_token pending, const common_params_spec_self & opt,
                                     const common_self_penalty * penalties, bool predict_length, int * draft_limit) {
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
    // Keep checkpoint creation outside the reported draft interval, including replay mode.
    auto checkpoint = opt.rollback ? llama_checkpoint_masked_draft(ctx, 0, pos, width) : std::function<void()>{};
    auto state = checkpoint ? std::vector<uint8_t>{} : save(ctx);
    auto t = Clock::now();
    std::vector<llama_token> block(width, llama_vocab_mask(vocab));
    block[0] = pending;
    // These bounds only schedule work. Acceptance still uses the full vocabulary.
    const bool predict = predict_length && selection && opt.rollback && !penalized && pos > 0 && opt.verify_experts == 6 &&
                         llama_n_rs_seq(ctx) == 16 && llama_n_seq_max(ctx) == 1;
    float confidence[16] = {}, ratios[16] = {};
    delayed_head state_head{};
    constexpr int floor = 81920;
    if (predict && draft_limit && nv == 248320) {
        // Start with a regular round. Use the full path when earlier
        // proposals indicate that a partial projection would be expensive.
        if (*draft_limit > 0 && *draft_limit <= 131072) {
            state_head.prefix = *draft_limit;
        }
    } else {
        draft_limit = nullptr;
    }
    auto * head = state_head.prefix > 0 ? &state_head : nullptr;
    llama_set_n_expert_used(ctx, 0);
    llama_set_causal_attn(ctx, false);
    result.gpu_draft =
            self_decode(ctx, block, pos, true, selection, nullptr, backend_penalties, &entries,
                        predict ? confidence : nullptr, 16, predict ? ratios : nullptr, head);
    if (!result.gpu_draft) {
        for (int j = 1; j < width; ++j) {
            block[j] = best(logits(j, true), nv);
        }
    }
    llama_set_causal_attn(ctx, true);
    if (checkpoint) {
        checkpoint();
    } else {
        restore(ctx, state, pos);
    }
    if (result.gpu_draft) {
        std::copy(selected.best + 1, selected.best + width, block.begin() + 1);
    }
    result.draft_s = seconds(t);
    t = Clock::now();
    llama_set_n_expert_used(ctx, opt.verify_experts);
    const int verify_rows = predict && result.gpu_draft && ratios[0] >= 0
                                  ? clover_verify_length(block, confidence, ratios)
                                  : 16;
    bool device_selected = self_decode(ctx, block, pos, true, selection, block.data(), backend_penalties, &entries,
                                       nullptr, verify_rows, nullptr, head);
    bool changed = false;
    if (head) {
        // Only accepted inputs affect the causal rows used by the decision.
        // A changed accepted input invalidates later rows, including the
        // pending token, so restore and verify the corrected block below.
        const int count = device_selected ? selected.accepted : width - 1;
        changed = !std::equal(block.begin() + 1, block.begin() + 1 + count, head->full.best + 1);
        std::copy(head->full.best + 1, head->full.best + width, block.begin() + 1);
    }
    if (draft_limit) {
        *draft_limit = std::max(floor, *draft_limit);
        for (int i = 1; i < width; ++i) {
            if (block[i] < 245760) {
                *draft_limit = std::max(*draft_limit, (block[i] + 256) & ~255);
            }
        }
    }
    if (changed || (verify_rows < 16 && (!device_selected || selected.accepted >= verify_rows))) {
        // The prefix is insufficient or stale. Restore the initial KV and
        // recurrent state, then evaluate the original proposals at full width.
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1)) {
            throw std::runtime_error("Clover verifier prefix rollback failed");
        }
        device_selected = self_decode(ctx, block, pos, true, selection, block.data(), backend_penalties, &entries);
    }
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
