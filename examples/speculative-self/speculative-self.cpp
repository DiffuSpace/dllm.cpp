#include "speculative-self.h"
#include "speculative-penalty.h"
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json  = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

static int best(const float * p, int n) {
    return std::max_element(p, p + n) - p;
}

static int env_int(const char * name, int fallback) {
    const char * value = std::getenv(name);
    if (!value) {
        return fallback;
    }
    size_t end;
    int    n = std::stoi(value, &end);
    if (value[end] != '\0') {
        throw std::runtime_error(std::string("invalid integer for ") + name);
    }
    return n;
}

static common_params_spec_self self_options() {
    common_params_spec_self opt;
    opt.width = env_int("SPEC_SELF_WIDTH", opt.width);
    if (opt.width != 0 && (opt.width < 2 || opt.width > 32)) {
        throw std::runtime_error("SPEC_SELF_WIDTH must be 0 (AR) or 2..32");
    }
    opt.verify_experts = env_int("SPEC_SELF_VERIFY_EXPERTS", 0);
    if (opt.verify_experts < 0) {
        throw std::runtime_error("SPEC_SELF_VERIFY_EXPERTS must be nonnegative");
    }
    const char * mode = std::getenv("SPEC_SELF_ACCEPTANCE");
    if (mode && std::string(mode) != "greedy" && std::string(mode) != "entropy") {
        throw std::runtime_error("SPEC_SELF_ACCEPTANCE must be greedy or entropy");
    }
    opt.exact    = !mode || std::string(mode) == "greedy";
    opt.rollback = opt.width && env_int("SPEC_SELF_ROLLBACK", 0) == 1;
    return opt;
}

static void usage(int, char **) {
    std::cerr << "Masked-block self-speculation with one model:\n"
                 "  llama-speculative-self -m model.gguf -p 'prompt' -n 64\n"
                 "  SPEC_SELF_WIDTH=16 (0 for AR), SPEC_SELF_ACCEPTANCE=greedy|entropy,\n"
                 "  SPEC_SELF_VERIFY_EXPERTS=0 (model default), SPEC_SELF_ROLLBACK=0|1.\n"
                 "  Optional JSON benchmark input/output: SPEC_SELF_REQUESTS, SPEC_SELF_RESULTS.\n";
}

static json generate(llama_context *                  ctx,
                     const llama_vocab *              vocab,
                     const std::vector<llama_token> & prompt,
                     int                              limit,
                     const common_params_spec_self &  opt,
                     const common_params_sampling &   sampling,
                     ggml_backend_reg_t               reg) {
    const int  width          = opt.width;
    const int  verify_experts = opt.verify_experts;
    const bool exact          = opt.exact;
    const bool rollback       = opt.rollback;
    const int  nv             = llama_vocab_n_tokens(vocab);
    auto penalties = common_self_penalty_init(vocab, sampling, opt.penalties);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_causal_attn(ctx, true);
    llama_set_n_expert_used(ctx, 0);
    if (prompt.empty() || limit < 1 || prompt.size() > llama_n_ctx_seq(ctx)) {
        throw std::runtime_error("Invalid prompt length or output budget");
    }
    int              pos = 0, rounds = 0, drafted = 0, accepted = 0;
    std::vector<int> accepted_lengths;
    int draft_limit = 0; // Request-local high water mark for the speculative vocabulary.
    int              gpu_draft = 0, gpu_verify = 0, gpu_ar = 0;
    ggml_logits_selection selected{};
    auto * selection = !exact && (width == 0 || width == 16) ? &selected : nullptr;
    double              draft_s = 0, verify_s = 0, commit_s = 0;
    std::vector<int>    generated;
    std::vector<double> times;
    std::string         text;
    auto                start      = Clock::now();
    const size_t        batch_size = std::min<uint32_t>(512, llama_n_batch(ctx));
    for (size_t off = 0; off < prompt.size(); off += batch_size) {
        auto n = std::min(batch_size, prompt.size() - off);
        common_self_decode(ctx, { prompt.begin() + off, prompt.begin() + off + n }, pos, false);
        pos += n;
    }
    // At the start of each round, the cache holds positions [0, pos). The token at pos (pending)
    // has already been emitted and will be the first input to the next decode.
    int  pending = best(llama_get_logits_ith(ctx, -1), nv);
    // Use the private layout only when a complete last block fits.
    const bool fits = pos + int64_t(limit) + width <= llama_n_ctx_seq(ctx);
    llama_clover_request request(ctx, fits ? reg : nullptr, prompt.data(), int(prompt.size()));
    auto emit    = [&](int t) {
        generated.push_back(t);
        penalties.accept(t);
        times.push_back(seconds(start));
        text += common_token_to_piece(vocab, t, true);
        return llama_vocab_is_eog(vocab, t) || int(generated.size()) >= limit;
    };
    bool done = emit(pending);
    while (!done && pos < int(llama_n_ctx_seq(ctx))) {
        if (!width || pos + width > int(llama_n_ctx_seq(ctx))) {
            llama_set_n_expert_used(ctx, width ? verify_experts : 0);
            const bool penalized = penalties.active(1);
            if (common_self_decode(ctx, { pending }, pos++, true, width == 0 && !penalized ? selection : nullptr)) {
                ++gpu_ar;
                pending = selected.best[0];
            } else {
                const float * raw = llama_get_logits_ith(ctx, -1);
                std::vector<float> logits(raw, raw + nv);
                if (penalized) {
                    penalties.apply(logits.data(), 0, 1, false);
                }
                pending = best(logits.data(), nv);
            }
            done = emit(pending);
            continue;
        }
        const auto round = common_self_spec_step(ctx, pos, pending, opt, &penalties, request.active,
                                                 request.seeded() ? &draft_limit : nullptr);
        const int n = int(round.tokens.size()) - 1;
        accepted_lengths.push_back(n);
        ++rounds;
        drafted += width - 1;
        accepted += n;
        pos += n + 1;
        gpu_draft += round.gpu_draft;
        gpu_verify += round.gpu_verify;
        draft_s += round.draft_s;
        verify_s += round.verify_s;
        commit_s += round.commit_s;
        pending = round.tokens.back();
        for (auto token : round.tokens) {
            if ((done = emit(token))) {
                break;
            }
        }
    }
    request.restore();
    json result = {
        { "verify_experts", verify_experts },
        { "width", width },
        { "rollback", rollback },
        { "exact_greedy", exact },
        { "accept_ratio", self_spec_acceptance_ratio },
        { "accept_delta", self_spec_acceptance_delta },
        { "prompt_tokens", prompt.size() },
        { "tokens", generated },
        { "times", times },
        { "text", text },
        { "elapsed_s", seconds(start) },
        { "rounds", rounds },
        { "gpu_draft", gpu_draft },
        { "gpu_verify", gpu_verify },
        { "gpu_ar", gpu_ar },
        { "accepted_lengths", accepted_lengths },
        { "drafted", drafted },
        { "accepted", accepted },
        { "draft_s", draft_s },
        { "verify_s", verify_s },
        { "commit_s", commit_s },
        { "eos", llama_vocab_is_eog(vocab, generated.back()) }
    };
    return result;
}

int main(int argc, char ** argv) try {
    common_params params;
    params.sampling.temp = 0.0f;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI, usage)) {
        return 1;
    }
    auto opt = self_options();
    opt.penalties = params.speculative.self.penalties;
    if (params.n_parallel != 1 || params.sampling.temp != 0.0f) {
        throw std::runtime_error("This example supports a single sequence and greedy token selection (--temp 0)");
    }
    params.sampling.backend_sampling = false;
    params.warmup                    = false;
    common_init();
    llama_backend_init();
    if (opt.rollback) {
        params.n_rs_seq = opt.width;
    }
    auto   init  = common_init_from_params(params, opt.rollback);
    auto * model = init->model();
    if (!model) {
        throw std::runtime_error("model load failed");
    }
    if (opt.width && !llama_model_supports_masked_draft(model)) {
        throw std::runtime_error("This model does not support masked-block drafting. Use SPEC_SELF_WIDTH=0 for AR.");
    }
    if (opt.width) {
        char architecture[64] = {};
        llama_model_meta_val_str(model, "general.architecture", architecture, sizeof(architecture));
        common_self_penalty_set_defaults(architecture, opt.penalties);
    }
    const bool eligible = opt.rollback && !opt.exact && opt.width == 16 && opt.verify_experts == 6 &&
                          !params.use_mmap && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED &&
                          !params.no_kv_offload && params.lora_adapters.empty() &&
                          !params.moe_slot_bank && !params.repack_experts;
    llama_clover_session session(eligible ? model : nullptr);
    const auto clover = session.reg;
    if (clover) {
        std::cerr << "Clover: using the Metal fast path on M5 Pro\n";
    }
    llama_context_ptr rollback_ctx;
    if (opt.rollback) {
        auto cp     = common_context_params_to_llama(params);
        rollback_ctx.reset(llama_init_from_model(model, cp));
    }
    auto * ctx = opt.rollback ? rollback_ctx.get() : init->context();
    if (!ctx) {
        throw std::runtime_error("context load failed");
    }
    if (opt.width > int(llama_n_ubatch(ctx)) || opt.width > int(llama_n_batch(ctx))) {
        throw std::runtime_error("draft width exceeds the context batch or microbatch capacity");
    }
    const int model_experts = llama_n_expert_used(ctx);
    if (opt.verify_experts > model_experts) {
        throw std::runtime_error("verification expert count exceeds the model's configured top-k");
    }
    if (!opt.verify_experts) {
        opt.verify_experts = model_experts;
    }

    const auto *  vocab = llama_model_get_vocab(model);
    std::ofstream results;
    if (const char * path = std::getenv("SPEC_SELF_RESULTS")) {
        results.open(path);
        if (!results) {
            throw std::runtime_error("cannot open results file");
        }
    }
    if (const char * path = std::getenv("SPEC_SELF_REQUESTS")) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("cannot open requests file");
        }
        const json requests = json::parse(input);
        for (const auto & r : requests) {
            auto result = generate(ctx, vocab, r.at("tokens").get<std::vector<llama_token>>(),
                                   r.at("request").at("max_tokens").get<int>(), opt, params.sampling, clover);
            if (r.contains("dataset_index")) {
                result["dataset_index"] = r.at("dataset_index");
            }
            (results.is_open() ? static_cast<std::ostream &>(results) : std::cout) << result.dump() << std::endl;
        }
    } else {
        if (params.prompt.empty()) {
            throw std::runtime_error("provide a prompt with -p or set SPEC_SELF_REQUESTS");
        }
        const int  limit  = params.n_predict < 0 ? int(llama_n_ctx_seq(ctx)) : params.n_predict;
        const auto result = generate(ctx, vocab, common_tokenize(vocab, params.prompt, true, true), limit, opt,
                                     params.sampling, clover);
        std::cout << result.at("text").get<std::string>() << '\n';
        if (results.is_open()) {
            results << result.dump() << '\n';
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "ERROR " << e.what() << "\n";
    return 2;
}
