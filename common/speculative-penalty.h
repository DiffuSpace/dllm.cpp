#pragma once

#include "common.h"
#include "../ggml/src/ggml-logits-penalty.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

// A request's committed response only. Applying logits never advances this state:
// callers accept tokens after checking the response budget and stop conditions.
class common_self_penalty {
public:
    common_self_penalty() = default;
    common_self_penalty(int vocab_size, const common_params_sampling & sampling,
                        const common_params_spec_self_penalty & params,
                        std::vector<llama_token> stops, llama_token think_end);

    void reset();
    void accept(llama_token token);
    bool active(int width) const;
    void apply(float * logits, int row, int width, bool preview, bool visible_think_end = false) const;
    ggml_logits_penalty backend_penalty(int width, bool preview,
                                       std::vector<ggml_logits_penalty_entry> & entries) const;

    int64_t size() const { return output_count; }

private:
    float additive(int64_t count) const;
    float length_bias(int row, bool preview) const;
    int64_t think_row(bool preview) const;
    float think_bias(int row, bool preview) const;

    int vocab_size = 0;
    float repetition = 1.0f, frequency = 0.0f, presence = 0.0f;
    common_params_spec_self_penalty params;
    std::vector<llama_token> stops;
    llama_token think_end = LLAMA_TOKEN_NULL;
    int64_t output_count = 0;
    bool think_closed = false;
    std::unordered_map<llama_token, int64_t> counts;
};

common_self_penalty common_self_penalty_init(const llama_vocab * vocab, const common_params_sampling & sampling,
                                           const common_params_spec_self_penalty & params);

// Resolve model defaults before request overrides. Call only for self decoding.
void common_self_penalty_set_defaults(const std::string & architecture, common_params_spec_self_penalty & params);
