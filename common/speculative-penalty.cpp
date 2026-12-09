#include "speculative-penalty.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

void common_self_penalty_set_defaults(const std::string & architecture, common_params_spec_self_penalty & params) {
    if (architecture != "clover_moe") {
        return;
    }
    if (!params.length_bias_explicit) {
        params.length_bias = 10.0f;
    }
    if (!params.think_end_bias_explicit) {
        params.think_end_bias = 10.0f;
    }
}

static void validate(const common_params_spec_self_penalty & p) {
    if (!std::isfinite(p.length_bias) || p.length_bias < 0 ||
        !std::isfinite(p.think_end_bias) || p.think_end_bias < 0 ||
        p.length_start < 0 || p.think_end_start < 0 || p.length_window < 1 || p.think_end_window < 1) {
        throw std::invalid_argument("speculative penalties require finite nonnegative biases/starts and positive windows");
    }
}

common_self_penalty::common_self_penalty(int vocab_size, const common_params_sampling & sampling,
                                       const common_params_spec_self_penalty & params,
                                       std::vector<llama_token> stops, llama_token think_end)
    : vocab_size(vocab_size), repetition(sampling.penalty_repeat), frequency(sampling.penalty_freq),
      presence(sampling.penalty_present), params(params), stops(std::move(stops)), think_end(think_end) {
    validate(params);
    if (vocab_size < 1 || !std::isfinite(repetition) || repetition <= 0 ||
        !std::isfinite(frequency) || !std::isfinite(presence)) {
        throw std::invalid_argument("invalid self-speculative repetition/frequency/presence penalty");
    }
    if (params.think_end_bias && (think_end < 0 || think_end >= vocab_size)) {
        throw std::invalid_argument("think-end bias requires a single valid </think> vocabulary token");
    }
    for (auto token : this->stops) {
        if (token < 0 || token >= vocab_size) {
            throw std::invalid_argument("invalid speculative end-of-generation token");
        }
    }
    std::sort(this->stops.begin(), this->stops.end());
    this->stops.erase(std::unique(this->stops.begin(), this->stops.end()), this->stops.end());
}

void common_self_penalty::reset() {
    output_count = 0;
    think_closed = false;
    counts.clear();
}

void common_self_penalty::accept(llama_token token) {
    if (token < 0 || token >= vocab_size) {
        throw std::invalid_argument("invalid committed response token");
    }
    ++output_count;
    think_closed |= token == think_end;
    if (repetition != 1 || frequency != 0 || presence != 0) {
        ++counts[token];
    }
}

bool common_self_penalty::active(int width) const {
    return !counts.empty() ||
        (params.length_bias && !stops.empty() && output_count + width > params.length_start) ||
        (params.think_end_bias && !think_closed && output_count + width > params.think_end_start);
}

static float ramp(int64_t position, int start, int window, float bias) {
    return bias * std::min(1.0, std::max(0.0, double(position - start) / window));
}

float common_self_penalty::additive(int64_t count) const {
    return frequency * count + presence;
}

float common_self_penalty::length_bias(int row, bool preview) const {
    return ramp(output_count + (preview ? 0 : 1) + row,
                params.length_start, params.length_window, params.length_bias);
}

int64_t common_self_penalty::think_row(bool preview) const {
    // Preview row one and verify row zero predict the same response position.
    const int64_t first = output_count + (preview ? 0 : 1);
    return std::max<int64_t>(preview ? 1 : 0, int64_t(params.think_end_start) + 1 - first);
}

float common_self_penalty::think_bias(int row, bool preview) const {
    if (think_closed || row != think_row(preview)) {
        return 0;
    }
    return ramp(output_count + (preview ? 0 : 1) + row,
                params.think_end_start, params.think_end_window, params.think_end_bias);
}

ggml_logits_penalty common_self_penalty::backend_penalty(
        int width, bool preview, std::vector<ggml_logits_penalty_entry> & entries) const {
    if (entries.empty()) {
        entries.reserve(counts.size());
        for (const auto & item : counts) {
            entries.push_back({ item.first, additive(item.second) });
        }
    }
    ggml_logits_penalty result{};
    result.entries = entries.data();
    result.n_entries = entries.size();
    result.repetition = repetition;
    result.stops = stops.data();
    const auto eligible = think_row(preview);
    result.think_row = eligible < width ? int(eligible) : -1;
    result.think_token = think_end;
    result.think_bias = result.think_row >= 0 ? think_bias(result.think_row, preview) : 0;
    for (int row = 0; row < width; ++row) {
        result.length[row] = length_bias(row, preview);
        if (result.length[row] != 0) {
            result.n_stops = stops.size();
        }
    }
    return result;
}

void common_self_penalty::apply(float * logits, int row, int width, bool preview, bool visible_think_end) const {
    if (row < 0 || row >= width) {
        throw std::invalid_argument("invalid speculative logits row");
    }
    // Apply additive frequency/presence penalties, then sign-aware repetition scaling.
    // The same committed histogram is used for every row; proposals never enter it.
    for (const auto & item : counts) {
        float & score = logits[item.first];
        score -= additive(item.second);
        score = score > 0 ? score / repetition : score * repetition;
    }
    const float length = length_bias(row, preview);
    if (length != 0) {
        for (auto token : stops) {
            logits[token] += length;
        }
    }
    const float think = think_bias(row, preview);
    if (think && !(preview && visible_think_end)) {
        logits[think_end] += think;
    }
}

common_self_penalty common_self_penalty_init(const llama_vocab * vocab, const common_params_sampling & sampling,
                                           const common_params_spec_self_penalty & params) {
    validate(params);
    const int size = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> stops;
    if (params.length_bias) {
        for (llama_token token = 0; token < size; ++token) {
            if (llama_vocab_is_eog(vocab, token)) {
                stops.push_back(token);
            }
        }
    }
    llama_token think_end = LLAMA_TOKEN_NULL;
    if (params.think_end_bias) {
        const auto encoded = common_tokenize(vocab, "</think>", false, true);
        if (encoded.size() == 1 && common_token_to_piece(vocab, encoded[0], true) == "</think>") {
            think_end = encoded[0];
        }
    }
    return common_self_penalty(size, sampling, params, std::move(stops), think_end);
}
