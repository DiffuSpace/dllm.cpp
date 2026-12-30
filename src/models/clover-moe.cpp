#include "models.h"
#include "llama-ext.h"
#include "llama-context.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "llama-model-loader.h"

using clover_prepare_t = bool (*)(ggml_backend_dev_t);

static ggml_backend_reg_t prepare_clover(const llama_model & model) {
    if (model.arch != LLM_ARCH_CLOVER_MOE || model.layers.size() != 40 || model.hparams.n_expert_used != 8 ||
        model.output_s || !model.output || model.output->ne[0] != 2048 ||
        model.output->ne[1] != 248320 || !model.output->buffer) {
        return nullptr;
    }
    const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(model.output->buffer));
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto prepare = reg ? reinterpret_cast<clover_prepare_t>(ggml_backend_reg_get_proc_address(reg, "clover_prepare")) : nullptr;
    if (!prepare) {
        return nullptr;
    }
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto & layer = model.layers[i];
        if (model.dev_layer(int(i)) != dev || layer.ffn_gate_up_exps || layer.ffn_gate_exps_s ||
            layer.ffn_up_exps_s || layer.ffn_down_exps_s) {
            return nullptr;
        }
        for (const auto * w : {layer.ffn_down_exps, layer.ffn_gate_exps, layer.ffn_up_exps}) {
            const bool down = w == layer.ffn_down_exps;
            if (!w || !w->buffer || w->type != GGML_TYPE_Q4_0 || w->view_src || !ggml_is_contiguous(w) ||
                w->ne[0] != (down ? 512 : 2048) || w->ne[1] != (down ? 2048 : 512) || w->ne[2] != 256 ||
                w->ne[3] != 1 || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) != dev) {
                return nullptr;
            }
        }
    }
    return prepare(dev) ? reg : nullptr;
}

llama_clover_session::llama_clover_session(const llama_model * model) : reg(model ? prepare_clover(*model) : nullptr) {}

llama_clover_session::~llama_clover_session() {
    if (reg) {
        auto prepare = reinterpret_cast<clover_prepare_t>(ggml_backend_reg_get_proc_address(reg, "clover_prepare"));
        prepare(nullptr);
    }
}

// The model owns these writable Metal buffers. Both prefill and decode
// can read the same packed panels until the model is freed.
bool llama_clover_session::prepare_experts(llama_context * ctx, bool & packed) const {
    packed = false;
    if (!reg || !ctx || !ctx->get_cparams().flash_attn) {
        return true;
    }
    using pack_t = bool (*)(const ggml_tensor * const *, int, bool *);
    auto pack = reinterpret_cast<pack_t>(ggml_backend_reg_get_proc_address(reg, "clover_prepare_experts"));
    if (!pack) {
        return true;
    }
    std::vector<const ggml_tensor *> weights;
    for (const auto & layer : ctx->get_model().layers) {
        weights.insert(weights.end(), {layer.ffn_down_exps, layer.ffn_gate_exps, layer.ffn_up_exps});
    }
    llama_synchronize(ctx);
    return pack(weights.data(), int(weights.size()), &packed);
}

llama_clover_request::llama_clover_request(llama_context * ctx, ggml_backend_reg_t reg, const llama_token * prompt, int count) :
        active(reg && ctx->get_cparams().flash_attn) {
    if (!active || ctx->get_model().output->type != GGML_TYPE_Q6_K) {
        return;
    }
    // The vocabulary shortlist belongs to this request alone.
    const auto sched = ctx->get_sched();
    seed = reinterpret_cast<decltype(seed)>(ggml_backend_reg_get_proc_address(reg, "clover_seed_panels"));
    if (seed && sched) {
        constexpr int coverage = 3;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            const auto b = ggml_backend_sched_get_backend(sched, i);
            if (seed(b, prompt, count, coverage)) {
                backend = b;
                break;
            }
        }
    }
}

llama_clover_request::~llama_clover_request() {
    if (backend) {
        seed(backend, nullptr, 0, 0);
    }
}

static ggml_tensor * projection_slice(ggml_context * ctx, ggml_tensor * projection, int64_t rows, int64_t & offset) {
    auto * view = ggml_view_2d(ctx, projection, rows, projection->ne[1], projection->nb[1], offset * projection->nb[0]);
    offset += rows;
    return view;
}

bool llama_model_clover_moe::supports_masked_draft() const {
    if (layers.empty() || vocab.token_mask() == LLAMA_TOKEN_NULL || hparams.ssm_bd_reference_block_size == 0) {
        return false;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & layer = layers[i];
        if (hparams.is_recurrent(i) && !(layer.ssm_conv1d_right && layer.ssm_bd_logit_scale &&
                                        layer.ssm_bd_history_bias && layer.ssm_bd_history_c)) {
            return false;
        }
    }
    return true;
}

void llama_model_clover_moe::load_arch_hparams(llama_model_loader & ml) {
    // The original public Clover GGUF used four different diffusion tensor names
    // and stored raw A_log. Detect that format structurally, never from values.
    const char * old_names[] = {"ssm_conv1d.weight_right", "ssm_bd_logit_scale.weight",
                               "ssm_bd_history.bias", "ssm_bd_history.weight"};
    const char * new_names[] = {"ssm_conv1d_right", "ssm_bd_logit_scale",
                               "ssm_bd_history_bias", "ssm_bd_history_c"};
    bool has_old = false, has_new = false;
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        for (size_t j = 0; j < 4; ++j) {
            has_old |= ml.get_tensor_meta((prefix + old_names[j]).c_str()) != nullptr;
            has_new |= ml.get_tensor_meta((prefix + new_names[j]).c_str()) != nullptr;
        }
    }
    if (has_old && has_new) {
        throw std::runtime_error("Clover GGUF mixes legacy and current diffusion tensor names; A_log convention is ambiguous");
    }
    legacy_a_log = has_old;
    if (legacy_a_log) {
        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
            const std::string prefix = "blk." + std::to_string(i) + ".";
            for (size_t j = 0; j < 4; ++j) {
                ml.tensor_aliases.emplace(prefix + new_names[j], prefix + old_names[j]);
            }
        }
        LLAMA_LOG_INFO("%s: using legacy Clover tensor aliases and raw A_log convention\n", __func__);
    }

    if (hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
        throw std::runtime_error("Clover requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
    if (!ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared, false)) {
        // Only the identified legacy export is known to have one shared expert.
        if (!legacy_a_log) {
            ml.get_key(LLM_KV_EXPERT_SHARED_COUNT, hparams.n_expert_shared);
        }
        hparams.n_expert_shared = 1;
    }
    if (hparams.n_expert_shared > 0) {
        ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    }
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    if (!ml.get_key(LLM_KV_EXPERT_BLOCK_CORESET_TOP_P, hparams.expert_block_coreset_top_p, false)) {
        bool enabled = false;
        ml.get_key("clover_moe.moe_block_coreset_enabled", enabled, false);
        if (enabled) {
            ml.get_key("clover_moe.moe_block_coreset_top_p", hparams.expert_block_coreset_top_p);
        }
    }
    if (!ml.get_key(LLM_KV_SSM_BD_REFERENCE_BLOCK_SIZE, hparams.ssm_bd_reference_block_size, false)) {
        ml.get_key("clover_moe.block_size", hparams.ssm_bd_reference_block_size, false);
    }
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,             hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,              hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,              hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,          hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,             hparams.ssm_n_group);

    uint32_t full_attn_interval;
    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
    if (full_attn_interval == 0) {
        throw std::runtime_error("Clover requires a positive full attention interval");
    }
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        hparams.recurrent_layer_arr[i] = ((i + 1) % full_attn_interval != 0);
    }

    bool has_full = false;
    bool has_linear = false;
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        has_full   |= !hparams.is_recurrent(i);
        has_linear |=  hparams.is_recurrent(i);
    }
    if (!has_full || !has_linear) {
        throw std::runtime_error("Clover requires both full and linear attention layers");
    }

    if (hparams.ssm_dt_rank == 0 || hparams.ssm_n_group == 0 || hparams.ssm_d_state == 0 ||
        hparams.ssm_dt_rank % hparams.ssm_n_group != 0 ||
        hparams.ssm_d_inner != uint64_t(hparams.ssm_d_state) * hparams.ssm_dt_rank || hparams.ssm_d_conv == 0) {
        throw std::runtime_error("Clover has invalid gated delta net dimensions");
    }

    switch (hparams.n_layer) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

bool llama_model_clover_moe::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    if (legacy_a_log && !ml.no_alloc) {
        // Normalize only the small A vectors, once, without modifying the mmap.
        // Scalar exp avoids backend-specific fast-exp approximations in recurrent state.
        for (auto & layer : layers) {
            auto * source = layer.ssm_a;
            if (!source) {
                continue;
            }
            if (source->type != GGML_TYPE_F32) {
                throw std::runtime_error("legacy Clover A_log must be F32");
            }
            std::vector<float> values(ggml_nelements(source));
            ggml_backend_tensor_get(source, values.data(), 0, ggml_nbytes(source));
            for (auto & value : values) {
                value = -std::exp(value);
                if (!std::isfinite(value)) {
                    throw std::runtime_error("legacy Clover A_log produces a non-finite decay");
                }
            }
            ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
            if (!ctx) {
                throw std::runtime_error("cannot allocate legacy Clover A context");
            }
            auto * normalized = ggml_dup_tensor(ctx.get(), source);
            ggml_set_name(normalized, (std::string(source->name) + ".normalized").c_str());
            auto * buft = ggml_backend_buffer_get_type(source->buffer);
            ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
            if (!buffer) {
                throw std::runtime_error("cannot allocate legacy Clover A buffer");
            }
            ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_tensor_set(normalized, values.data(), 0, ggml_nbytes(normalized));
            layer.ssm_a = normalized;
            legacy_a_storage.emplace_back(std::move(ctx), std::move(buffer));
        }
    }
    if (ml.no_alloc || !params.repack_experts) {
        return true;
    }

    size_t packed_bytes = 0;
    auto copy_rows = [&](ggml_tensor * dst, std::initializer_list<ggml_tensor *> sources) {
        if (!dst) {
            return;
        }
        // Preserve the quantization blocks and interleave rows within each expert.
        size_t offset = 0;
        for (auto * src : sources) {
            std::vector<uint8_t> bytes(ggml_nbytes(src));
            ggml_backend_tensor_get(src, bytes.data(), 0, bytes.size());
            ggml_backend_tensor_set_2d(dst, bytes.data(), offset, src->nb[2], src->ne[2], dst->nb[2], src->nb[2]);
            offset += src->nb[2];
        }
        packed_bytes += ggml_nbytes(dst);
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & l = layers[i];
        if (l.ffn_gate_exps) {
            copy_rows(l.ffn_gate_up_exps, {l.ffn_gate_exps, l.ffn_up_exps});
        }
        copy_rows(packed[i].attention, {l.wq, l.wk, l.wv});
        copy_rows(packed[i].recurrent, {l.wqkv, l.wqkv_gate, l.ssm_beta, l.ssm_alpha});
        copy_rows(packed[i].shared, {l.ffn_gate_shexp, l.ffn_up_shexp});
        if (auto * taps = packed[i].right_taps) {
            const auto * right = l.ssm_conv1d_right;
            std::vector<float> src(ggml_nelements(right)), dst(src.size());
            ggml_backend_tensor_get(right, src.data(), 0, ggml_nbytes(right));
            for (int64_t ch = 0; ch < right->ne[1]; ++ch) {
                for (int64_t d = 0; d < right->ne[0]; ++d) {
                    dst[d * right->ne[1] + ch] = src[ch * right->ne[0] + d];
                }
            }
            ggml_backend_tensor_set(taps, dst.data(), 0, ggml_nbytes(taps));
            packed_bytes += ggml_nbytes(taps);
        }
    }
    for (const auto & repack : repack_jobs) {
        repack();
    }
    LLAMA_LOG_INFO("%s: packed %zu striped Q4 expert tensors\n", __func__, repack_jobs.size());
    repack_jobs.clear();
    LLAMA_LOG_INFO("%s: %.2f MiB of packed projection weights\n", __func__, packed_bytes / 1048576.0);
    return true;
}

void llama_model_clover_moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // The Metal preview can restore the sequence position without writing rollback slots.
    read_only_draft = devices.size() == 1 && ggml_backend_dev_backend_reg(devices.front().dev) == ggml_backend_reg_by_name("MTL");
    packed.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp;
        const int64_t n_ff_shexp = hparams.n_ff_shexp;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, 0);

        if (!hparams.is_recurrent(il)) {
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, 0);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, 0);
        } else {
            layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,     "weight", il), { n_embd, key_dim * 2 + value_dim }, 0);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", il), { n_embd, value_dim }, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", il), { hparams.ssm_d_conv, conv_dim }, 0);

            layer.ssm_conv1d_right    = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_RIGHT,    il),
                                                      { hparams.ssm_d_conv - 1, conv_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_bd_logit_scale  = create_tensor(tn(LLM_TENSOR_SSM_BD_LOGIT_SCALE,  il),
                                                      { n_v_heads }, TENSOR_NOT_REQUIRED);
            layer.ssm_bd_history_bias = create_tensor(tn(LLM_TENSOR_SSM_BD_HISTORY_BIAS, il),
                                                      { n_v_heads }, TENSOR_NOT_REQUIRED);
            layer.ssm_bd_history_c    = create_tensor(tn(LLM_TENSOR_SSM_BD_HISTORY_C,    il),
                                                      { n_v_heads }, TENSOR_NOT_REQUIRED);

            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,           il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", il), { head_v_dim }, 0);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,      "weight", il), { value_dim, n_embd }, 0);
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, 0);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, 0);
        if (hparams.n_expert_shared > 0) {
            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, 0);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, 0);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, 0);
            layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, 0);
        }
        if (params.repack_experts) {
            auto * dev = dev_layer(il);
            auto * buft = ggml_backend_dev_buffer_type(dev);
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            auto it = ml.ctx_map.find(buft);
            // Allocate in the loader's device context so the existing memory estimate includes the copies.
            if (!ggml_backend_buft_is_host(buft) && !(ml.use_mmap && props.caps.buffer_from_host_ptr) &&
                    it != ml.ctx_map.end()) {
                auto pack = [&](const std::string & name, std::initializer_list<ggml_tensor *> sources) -> ggml_tensor * {
                    auto * first = *sources.begin();
                    int64_t rows = 0;
                    for (auto * w : sources) {
                        if (!w || ggml_get_tensor(it->second.get(), w->name) != w || !ggml_is_contiguous(w) ||
                                w->type != first->type || w->ne[0] != first->ne[0] || w->ne[2] != first->ne[2] || w->ne[3] != 1) {
                            return nullptr;
                        }
                        rows += w->ne[1];
                    }
                    return ml.create_tensor_alloc(hparams, buft, name, {first->ne[0], rows, first->ne[2]}, first->type);
                };
                if (!layer.ffn_gate_up_exps) {
                    layer.ffn_gate_up_exps = pack(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il).str(),
                            {layer.ffn_gate_exps, layer.ffn_up_exps});
                }
                auto name = "blk." + std::to_string(il) + ".packed_";
                packed[il].attention = pack(name + "qkv", {layer.wq, layer.wk, layer.wv});
                packed[il].recurrent = pack(name + "recurrent", {layer.wqkv, layer.wqkv_gate, layer.ssm_beta, layer.ssm_alpha});
                packed[il].shared    = pack(name + "shared", {layer.ffn_gate_shexp, layer.ffn_up_shexp});
                auto * right = layer.ssm_conv1d_right;
                if (right && right->type == GGML_TYPE_F32 && ggml_is_contiguous(right) &&
                        ggml_get_tensor(it->second.get(), right->name) == right) {
                    packed[il].right_taps = ml.create_tensor_alloc(hparams, buft, name + "right_taps",
                            {right->ne[1], right->ne[0]}, right->type);
                }

                using repack_fn = bool (*)(ggml_backend_dev_t, ggml_tensor *, ggml_tensor *);
                auto repack = reinterpret_cast<repack_fn>(
                        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_repack_experts"));
                for (auto * w : {layer.ffn_gate_up_exps, layer.ffn_down_exps}) {
                    if (repack && w && ggml_get_tensor(it->second.get(), w->name) == w && repack(dev, w, nullptr)) {
                        // Reserve the device copy during estimation. Fill it once the original weights are ready.
                        auto * storage = ml.create_tensor_alloc(hparams, buft, std::string(w->name) + ".panels",
                                {int64_t(ggml_nbytes(w))}, GGML_TYPE_I8);
                        repack_jobs.emplace_back([=] { repack(dev, w, storage); });
                    }
                }
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_clover_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

int llama_decode_clover_head(llama_context * ctx, llama_batch batch, int prefix, int rows, const float * hidden,
                             const llama_logits_consumer & consume, const llama_logits_consumer & auxiliary) {
    auto & cp = ctx->cparams;
    const auto & m = ctx->get_model();
    const bool block = m.arch == LLM_ARCH_CLOVER_MOE && m.masked_draft_reads_recurrent_state_only() &&
                       batch.n_tokens == 16 && batch.pos && batch.token && batch.pos[0] > 0 &&
                       cp.flash_attn && cp.n_rs_seq == 16 && cp.n_seq_max == 1 && cp.n_ubatch >= 16 &&
                       rows >= 1 && rows <= 16 && consume && (!cp.causal_attn || cp.n_expert_used == 6);
    if (!prefix) {
        if (!block || !cp.causal_attn) {
            return ctx->decode_with_logits(batch, consume);
        }
    } else if (!block || !m.output || m.output->type != GGML_TYPE_Q6_K || m.output->ne[0] != 2048 ||
               m.output->ne[1] != 248320 || m.output_s || !ctx->loras->empty() || !auxiliary ||
               cp.causal_attn != (hidden != nullptr) || prefix < 256 || prefix > 245760 || prefix % 256 != 0) {
        return -1;
    }
    struct reset_head {
        llama_cparams & params;
        ~reset_head() {
            params.clover_head_prefix = 0;
            params.clover_head_hidden = nullptr;
            params.clover_verify_rows = 16;
        }
    } reset{cp};
    cp.clover_head_prefix = prefix;
    cp.clover_head_hidden = hidden;
    cp.clover_verify_rows = rows;
    return ctx->decode_with_logits(batch, consume, auxiliary);
}

// The same graph may serve a short first attempt and a full retry.
// Update both the routed expert dispatch and the recurrent/attention hints.
void llm_graph_result::set_clover_verify_rows(int rows) {
    clover_verify_args[1] = rows;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_GATED_DELTA_NET) {
            node->op_params[4] = GGML_HINT_PREFIX_16;
            node->op_params[5] = rows;
        }
    }
}

struct clover_head_input final : llm_graph_input_i {
    ggml_tensor * rows;
    const float * data;

    void set_input(const llama_ubatch *) override {
        GGML_ASSERT(data);
        ggml_backend_tensor_set(rows, data, 0, ggml_nbytes(rows));
        data = nullptr;
    }

    bool can_reuse(const llm_graph_params & params) override {
        data = params.cparams.clover_head_hidden;
        return data != nullptr;
    }
};

llama_model_clover_moe::graph::graph(const llama_model_clover_moe & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
            if (!cur) {
                inpL = ggml_get_rows(ctx0, inpSA, inp_out_ids);
                break;
            }
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        ggml_tensor * ffn_residual = cur;

        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_moe", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (cparams.clover_head_prefix && cparams.causal_attn) {
        auto input = std::make_unique<clover_head_input>();
        input->rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2048, 16);
        input->data = cparams.clover_head_hidden;
        ggml_set_input(input->rows);
        auto * all = ggml_mul_mat(ctx0, model.output, ggml_concat(ctx0, cur, input->rows, 1));
        ggml_mul_mat_set_hint(all, GGML_HINT_PAIRED_16);
        all->op_params[2] = cparams.clover_head_prefix;
        res->add_input(std::move(input));
        ggml_set_output(all);
        cur = ggml_view_2d(ctx0, all, all->ne[0], 16, all->nb[1], 0);
        res->t_preview = ggml_view_2d(ctx0, all, all->ne[0], 16, all->nb[1], 16 * all->nb[1]);
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
        if (cparams.clover_head_prefix) {
            res->t_preview = res->t_embd;
            ggml_mul_mat_set_hint(cur, GGML_HINT_TENTATIVE_16);
            cur->op_params[2] = cparams.clover_head_prefix;
        }
    }
    if (cparams.clover_head_prefix) {
        ggml_set_output(res->t_preview);
        ggml_build_forward_expand(gf, res->t_preview);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_clover_moe::graph::build_qkvz(
        ggml_tensor * input,
                int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_clover_moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
                int   il) {
    auto * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, il);
    return ggml_mul(ctx0, normalized, ggml_silu(ctx0, gate));
}

// Each projection occupies a contiguous [channels, 16] region. Views are
// intentionally separate so downstream kernels keep their native strides.
static ggml_tensor * input_panels(ggml_context * ctx, ggml_backend_dev_t dev, ggml_tensor * x, ggml_tensor * w,
                                  ggml_tensor * aux, ggml_tensor * small0, ggml_tensor * small1) {
    if (!dev || x->ne[1] != 16) {
        return nullptr;
    }
    using fn = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
                                 ggml_tensor *);
    auto make = reinterpret_cast<fn>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "clover_input_panels"));
    return make ? make(ctx, x, w, aux, small0, small1) : nullptr;
}

static ggml_tensor * input_panel_view(ggml_context * ctx, ggml_tensor * panels, int rows, int offset) {
    return ggml_view_2d(ctx, panels, rows, 16, rows * sizeof(float), offset * 16 * sizeof(float));
}

ggml_tensor * llama_model_clover_moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const auto & layer = model.layers[il];
    ggml_tensor * Qcur_full, * Kcur, * Vcur;
    auto * panels = !model.packed[il].attention && loras->empty() && !layer.wq_s && !layer.wk_s && !layer.wv_s &&
                                    ubatch.n_seqs == 1 && layer.wv
                            ? input_panels(ctx0, model.dev_layer(il), cur, layer.wq, layer.wk, layer.wv, nullptr)
                            : nullptr;
    if (panels) {
        Qcur_full = input_panel_view(ctx0, panels, 8192, 0);
        Kcur = input_panel_view(ctx0, panels, 512, 8192);
        Vcur = input_panel_view(ctx0, panels, 512, 8704);
    } else if (model.packed[il].attention && loras->empty() && !layer.wq_s && !layer.wk_s && !layer.wv_s) {
        auto * projection = build_lora_mm(model.packed[il].attention, cur);
        int64_t offset = 0;
        Qcur_full = projection_slice(ctx0, projection, layer.wq->ne[1], offset);
        Kcur = projection_slice(ctx0, projection, layer.wk->ne[1], offset);
        Vcur = projection_slice(ctx0, projection, layer.wv->ne[1], offset);
    } else {
        Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
        Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    }
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            Qcur_full->nb[1], 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    cb(Kcur, "Kcur", il);

    cb(Vcur, "Vcur", il);

    Kcur = ggml_view_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens,
            n_embd_head * Kcur->nb[0], Kcur->nb[1], 0);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            Qcur_full->nb[1],
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_view_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens,
            n_embd_head * Vcur->nb[0], Vcur->nb[1], 0);

    Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr,
            n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    // Intermediate prefill batches only need the final layer's cache writes.
    if (il == n_layer - 1 && n_outputs == 0 && cparams.causal_attn && !inp->self_k_rot && !inp->self_v_rot) {
        ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        return nullptr;
    }

    cur = build_attn(inp,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_clover_moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
               ggml_tensor * cur,
                       int   il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    const auto & layer = model.layers[il];
    ggml_tensor * qkv_mixed, * z, * beta, * alpha;
    const bool causal = cparams.causal_attn;
    auto * panels = !model.packed[il].recurrent && loras->empty() && !layer.wqkv_s && !layer.wqkv_gate_s &&
                                    !layer.ssm_beta_s && !layer.ssm_alpha_s && n_seqs == 1 && n_seq_tokens == 16 &&
                                    num_v_heads == 32 && layer.ssm_beta && layer.ssm_alpha
                            ? input_panels(ctx0, model.dev_layer(il), cur, layer.wqkv, layer.wqkv_gate,
                                           causal ? layer.ssm_beta : nullptr, causal ? layer.ssm_alpha : nullptr)
                            : nullptr;
    if (panels) {
        qkv_mixed = ggml_reshape_3d(ctx0, input_panel_view(ctx0, panels, 8192, 0), 8192, 16, 1);
        z = input_panel_view(ctx0, panels, 4096, 8192);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);
        cb(z, "z", il);
        // Masked preview does not consume the two causal projections.
        beta = causal ? input_panel_view(ctx0, panels, 32, 12288) : build_lora_mm(layer.ssm_beta, cur);
        alpha = causal ? input_panel_view(ctx0, panels, 32, 12320) : build_lora_mm(layer.ssm_alpha, cur);
    } else if (model.packed[il].recurrent && loras->empty() && !layer.wqkv_s && !layer.wqkv_gate_s &&
            !layer.ssm_beta_s && !layer.ssm_alpha_s) {
        auto * projection = build_lora_mm(model.packed[il].recurrent, cur);
        int64_t offset = 0;
        qkv_mixed = projection_slice(ctx0, projection, layer.wqkv->ne[1], offset);
        qkv_mixed = ggml_view_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs,
                qkv_mixed->nb[1], n_seq_tokens * qkv_mixed->nb[1], 0);
        z = ggml_cont(ctx0, projection_slice(ctx0, projection, layer.wqkv_gate->ne[1], offset));
        beta = ggml_cont(ctx0, projection_slice(ctx0, projection, num_v_heads, offset));
        alpha = ggml_cont(ctx0, projection_slice(ctx0, projection, num_v_heads, offset));
    } else {
        auto qkvz = build_qkvz(cur, il);
        qkv_mixed = qkvz.first;
        z = qkvz.second;
        beta = build_lora_mm(layer.ssm_beta, cur, layer.ssm_beta_s);
        alpha = build_lora_mm(layer.ssm_alpha, cur, layer.ssm_alpha_s);
    }
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    auto * beta_input = beta;
    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    const bool    preview = !cparams.causal_attn;
    auto load_state = [&](ggml_tensor * bank) {
        auto * state = build_rs(inp, bank, bank->ne[0], n_seqs);
        if (preview && n_seq_tokens == cparams.n_rs_seq && !model.masked_draft_reads_recurrent_state_only()) {
            // Removing the whole preview selects the oldest rollback slot.
            const int64_t row = n_seq_tokens * mctx_cur->get_size() + mctx_cur->get_head();
            auto * slot = ggml_view_2d(ctx0, bank, bank->ne[0], n_seqs, bank->nb[1], row * bank->nb[1]);
            return ggml_cpy(ctx0, state, slot);
        }
        return state;
    };
    using make_recurrent_t = ggml_tensor * (*)(ggml_backend_dev_t, ggml_context *, ggml_tensor *, ggml_tensor *,
                                               ggml_tensor *, ggml_tensor *, ggml_tensor *, float);
    const bool prefill = cparams.causal_attn && n_seq_tokens >= 128 && cparams.n_rs_seq == 16;
    auto * dev_recurrent = cparams.offload_kqv && (n_seq_tokens == 16 || prefill) && n_seqs == 1 && num_k_heads == 16 &&
                                           num_v_heads == 32 && head_k_dim == 128 && head_v_dim == 128
                                   ? model.dev_layer(il)
                                   : nullptr;
    const char * recurrent_op = prefill ? "clover_prefill_recurrent" : "clover_recurrent";
    auto make_recurrent = dev_recurrent ? reinterpret_cast<make_recurrent_t>(ggml_backend_reg_get_proc_address(
                                                  ggml_backend_dev_backend_reg(dev_recurrent), recurrent_op))
                                        : nullptr;
    const bool direct_history = !prefill && make_recurrent && model.masked_draft_reads_recurrent_state_only() &&
                                cparams.n_rs_seq == 16 && mctx_cur->get_size() == 1 && mctx_cur->get_head() == 0 && mctx_cur->get_n_rs() == 1 &&
                                mctx_cur->get_rs_z() < 0 && conv_kernel_size == 4 && conv_channels == 8192 &&
                                conv_states_all->ne[0] == 3 * conv_channels && conv_states_all->ne[1] == 17 &&
                                conv_states_all->type == GGML_TYPE_F32 && ggml_is_contiguous(conv_states_all) &&
                                conv_states_all->buffer && !conv_states_all->view_src;
    auto history_view = [&]() {
        // Keep the rollback index allocated even when all state gathers disappear.
        ggml_build_forward_expand(gf, inp->s_copy_main);
        auto * view =
                ggml_view_3d(ctx0, conv_states_all, 3, conv_channels, 1, 3 * sizeof(float), conv_states_all->nb[1], 0);
        inp->state_views.push_back(view);
        return view;
    };
    ggml_tensor * prepared = nullptr;
    ggml_tensor * direct_conv = nullptr;
    ggml_tensor * conv_input  = nullptr;
    if (preview) {
        const auto & layer = model.layers[il];
        GGML_ASSERT(layer.ssm_conv1d_right && layer.ssm_bd_logit_scale && layer.ssm_bd_history_bias &&
                    layer.ssm_bd_history_c && hparams.ssm_bd_reference_block_size > 0);
        // Preview uses the committed convolution history for its left context.
        auto * history = direct_history ? history_view() :
                ggml_reshape_3d(ctx0, load_state(conv_states_all), conv_kernel_size - 1, conv_channels, n_seqs);
        {
            using fn  = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *);
            auto reg  = ggml_backend_dev_backend_reg(model.dev_layer(il));
            auto make = reinterpret_cast<fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ssm_conv_bidirectional"));
            if (make) {
                direct_conv = make(ctx0, qkv_mixed, history, conv_kernel, layer.ssm_conv1d_right);
            }
        }
        if (!direct_conv) {
            conv_input = ggml_concat(ctx0, history, ggml_transpose(ctx0, qkv_mixed), 0);
            cb(conv_input, "clover_conv_input", il);
        }
    } else {
        const bool single_sequence = n_seqs == 1 && mctx_cur->get_head() == 0 && mctx_cur->get_size() == 1;
        const bool rollback_block = (n_seq_tokens == 16 || prefill) &&
                                    cparams.n_rs_seq == 16 && conv_states_all->ne[1] == 17;
        if (single_sequence && rollback_block && conv_channels == 8192 && conv_kernel_size == 4) {
            using fn  = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *);
            auto reg  = ggml_backend_dev_backend_reg(model.dev_layer(il));
            auto make = reinterpret_cast<fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ssm_conv_histories"));
            if (make) {
                auto * history = direct_history ? history_view() : build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
                auto * joined  = make(ctx0, conv_states_all, history, qkv_mixed, conv_kernel);
                if (joined) {
                    const size_t cache_bytes = ggml_nbytes(conv_states_all);
                    // Preserve the 17 snapshots at the front of the joined
                    // buffer so the existing direct history copy still applies.
                    auto * combined = make_recurrent
                                              ? make_recurrent(dev_recurrent, ctx0, joined, alpha, beta_input,
                                                               layer.ssm_dt, layer.ssm_a, 0)
                                              : nullptr;
                    if (combined) {
                        joined = combined;
                        prepared = ggml_view_1d(ctx0, joined, (8192 + 64) * n_seq_tokens, cache_bytes);
                    } else {
                        direct_conv = ggml_view_2d(ctx0, joined, conv_channels, n_seq_tokens,
                                                   conv_channels * sizeof(float), cache_bytes);
                    }
                    ggml_build_forward_expand(gf, prepared ? prepared : direct_conv);
                    auto * histories = ggml_view_1d(ctx0, joined, ggml_nelements(conv_states_all), 0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, histories, conv_states_all));
                }
            }
        }
        if (!direct_conv && !prepared) {
            conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);
        }
    }

    // Only the one-cell compact Metal path reads a single already materialized
    // state without zeroing, relocating, or copying any other cache rows.
    const bool direct_state = make_recurrent &&
                              model.masked_draft_reads_recurrent_state_only() && n_seq_tokens == 16 && n_seqs == 1 &&
                              cparams.n_rs_seq == 16 && mctx_cur->get_size() == 1 && mctx_cur->get_n_rs() == 1 &&
                              mctx_cur->get_rs_z() < 0 && head_v_dim == 128 && num_v_heads == 32 &&
                              ssm_states_all->ne[1] == 18 && ssm_states_all->type == GGML_TYPE_F32 &&
                              ggml_is_contiguous(ssm_states_all) && ssm_states_all->buffer && !ssm_states_all->view_src;
    ggml_tensor * state;
    if (direct_state) {
        const size_t column = head_v_dim * sizeof(float);
        state = ggml_view_4d(ctx0, ssm_states_all, head_v_dim, head_v_dim, num_v_heads, 1, column, head_v_dim * column,
                             ssm_states_all->nb[1], 0);
        inp->state_views.push_back(state);
    } else {
        state = ggml_reshape_4d(ctx0, load_state(ssm_states_all), head_v_dim, head_v_dim, num_v_heads, n_seqs);
    }
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_silu = nullptr;
    ggml_tensor * q_conv = nullptr;
    ggml_tensor * k_conv = nullptr;
    ggml_tensor * v_conv = nullptr;
    if (!prepared) {
        ggml_tensor * conv_output_proper = direct_conv ? direct_conv : ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        if (preview && !direct_conv) {
            // Independent future taps: right tap d-1 multiplies input at t+d.
            for (int64_t d = 1; d < conv_kernel_size && d < n_seq_tokens; ++d) {
                auto * future = ggml_view_3d(ctx0, qkv_mixed, conv_channels, n_seq_tokens - d, n_seqs, qkv_mixed->nb[1],
                                             qkv_mixed->nb[2], d * qkv_mixed->nb[1]);
                // Each transposed row supplies one tap across all convolution channels.
                auto * taps = model.packed[il].right_taps;
                if (!taps) {
                    taps = ggml_cont(ctx0, ggml_transpose(ctx0, model.layers[il].ssm_conv1d_right));
                }
                auto * tap = ggml_view_1d(ctx0, taps, conv_channels, (d - 1) * taps->nb[1]);
                auto * term = ggml_mul(ctx0, future, tap);
                conv_output_proper = ggml_add(ctx0, conv_output_proper, ggml_pad(ctx0, term, 0, d, 0, 0));
            }
        }
        cb(conv_output_proper, "conv_output_raw", il);

        conv_output_silu = ggml_silu(ctx0, conv_output_proper);
        cb(conv_output_silu, "conv_output_silu", il);

        ggml_tensor * conv_qkv_mix = conv_output_silu;

        int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
        int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

        q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                              ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);

        k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                              ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                              head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

        v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                              ggml_row_size(conv_qkv_mix->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                              ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

        cb(q_conv, "q_conv", il);
        cb(k_conv, "k_conv", il);
        cb(v_conv, "v_conv", il);

        q_conv = build_gdn_l2_norm(ctx0, q_conv, 1e-6f);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, 1e-6f);

        if (make_recurrent && !preview) {
            prepared = make_recurrent(dev_recurrent, ctx0, conv_output_proper, alpha, beta_input, layer.ssm_dt,
                                      layer.ssm_a, 0);
        }
    }
    if (prepared) {
        auto view = [&](int channels, int heads, size_t offset) {
            const size_t stride = channels * sizeof(float);
            return ggml_view_4d(ctx0, prepared, channels, heads, n_seq_tokens, 1, stride, stride * heads,
                                stride * heads * n_seq_tokens, offset * sizeof(float));
        };
        q_conv = view(128, 16, 0);
        k_conv = view(128, 16, 2048 * n_seq_tokens);
        v_conv = view(128, 32, 4096 * n_seq_tokens);
        gate = view(1, 32, 8192 * n_seq_tokens);
        beta = view(1, 32, 8224 * n_seq_tokens);
    }

    if (num_k_heads != num_v_heads && (preview || !cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    auto build_preview = [&]() -> ggml_tensor * {
        const auto & layer = model.layers[il];
        if (cparams.offload_kqv && ssm_states_all->buffer && num_k_heads == 16 &&
            num_v_heads == 32 && head_k_dim == 128 && head_v_dim == 128 && n_seq_tokens == 16 && n_seqs == 1) {
            auto * dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ssm_states_all->buffer));
            using make_t = ggml_tensor * (*)(ggml_backend_dev_t, ggml_context *, ggml_tensor *, ggml_tensor *,
                                             ggml_tensor *, ggml_tensor *, ggml_tensor *, float);
            auto make = dev ? reinterpret_cast<make_t>(ggml_backend_reg_get_proc_address(
                                      ggml_backend_dev_backend_reg(dev), "clover_draft_layout"))
                            : nullptr;
            if (make) {
                const float ratio = logf(float(n_seq_tokens) / hparams.ssm_bd_reference_block_size);
                if (auto * mix = make(dev, ctx0, conv_output_silu, state, layer.ssm_bd_logit_scale,
                                      layer.ssm_bd_history_bias, layer.ssm_bd_history_c, ratio)) {
                    return mix;
                }
            }
        }
        cb(q_conv, "clover_preview_q", il);
        cb(k_conv, "clover_preview_k", il);
        auto * q      = ggml_permute(ctx0, q_conv, 0, 2, 1, 3);
        auto * k      = ggml_permute(ctx0, k_conv, 0, 2, 1, 3);
        auto * v      = ggml_permute(ctx0, v_conv, 0, 2, 1, 3);
        auto * history =
            ggml_mul_mat(ctx0, state, ggml_scale(ctx0, ggml_cont(ctx0, q), 1.0f / sqrtf(float(head_k_dim))));
        ggml_mul_mat_set_prec(history, GGML_PREC_F32);
        cb(history, "clover_preview_raw_history", il);
        const float log_ratio = logf(float(n_seq_tokens) / hparams.ssm_bd_reference_block_size);
        // Mix local tokens and the committed history in one pass on a supporting device.
        if (cparams.offload_kqv && ssm_states_all->buffer) {
            auto * dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ssm_states_all->buffer));
            auto * mix = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
            mix->op = GGML_OP_RECURRENT_ATTN_PREVIEW;
            memcpy(mix->op_params, &log_ratio, sizeof(log_ratio));
            ggml_tensor * inputs[] = {q_conv, k_conv, v_conv, gate, history, layer.ssm_bd_logit_scale,
                                      layer.ssm_bd_history_bias, layer.ssm_bd_history_c};
            for (size_t i = 0; i < 8; ++i) {
                mix->src[i] = inputs[i]->type == GGML_TYPE_F32 ? inputs[i] : ggml_cast(ctx0, inputs[i], GGML_TYPE_F32);
            }
            const auto type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
            if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    ggml_backend_dev_supports_op(dev, mix)) {
                return mix;
            }
        }
        auto *      history_logit =
            ggml_add(ctx0, layer.ssm_bd_history_bias, ggml_scale(ctx0, layer.ssm_bd_history_c, log_ratio));
        auto * logits = ggml_mul_mat(ctx0, k, q);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        logits = ggml_mul(ctx0, logits, ggml_reshape_4d(ctx0, layer.ssm_bd_logit_scale, 1, 1, num_v_heads, 1));
        history_logit  = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, history_logit, 1, 1, num_v_heads, 1), 1,
                                        n_seq_tokens, num_v_heads, n_seqs);
        auto * weights = ggml_soft_max(ctx0, ggml_concat(ctx0, logits, history_logit, 0));
        cb(weights, "clover_preview_weights", il);
        auto * local_weights  = ggml_view_4d(ctx0, weights, n_seq_tokens, n_seq_tokens, num_v_heads, n_seqs,
                                             weights->nb[1], weights->nb[2], weights->nb[3], 0);
        auto * history_weight = ggml_view_4d(ctx0, weights, 1, n_seq_tokens, num_v_heads, n_seqs, weights->nb[1],
                                             weights->nb[2], weights->nb[3], n_seq_tokens * ggml_element_size(weights));
        auto * local          = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v)), local_weights);
        ggml_mul_mat_set_prec(local, GGML_PREC_F32);
        cb(local, "clover_preview_local", il);
        cb(history, "clover_preview_history", il);
        auto * output = ggml_add(ctx0, local, ggml_mul(ctx0, history, history_weight));
        return ggml_cont(ctx0, ggml_permute(ctx0, output, 0, 2, 1, 3));
    };
    ggml_tensor * output = preview ? build_preview()
                                   : build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    if (preview) {
        cb(output, "clover_preview_output", il);
    }

    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // The verifier can overlap its separate gate activation with the state update.
    ggml_tensor * attn_out_norm =
            make_recurrent
                    ? make_recurrent(dev_recurrent, ctx0, output, layer.ssm_norm, z_2d, nullptr, nullptr, norm_rms_eps)
                    : nullptr;
    if (!attn_out_norm) {
        attn_out_norm = build_norm_gated(output, layer.ssm_norm, z_2d, il);
    }

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_clover_moe::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    ggml_tensor *router_logits = nullptr, *shared_value = nullptr, *shared_gate = nullptr;
    const auto & layer = model.layers[il];
    const int64_t routes = n_expert_used;
    const bool single_block = cur->ne[1] == 16 && ubatch.n_seqs == 1;
    const bool unscaled = !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && !layer.ffn_down_shexp_s;
    if (single_block && loras->empty() && unscaled && layer.ffn_gate_inp_shexp && layer.ffn_down_shexp) {
        using make_t = ggml_tensor * (*)(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
                                         ggml_tensor *);
        auto   reg   = ggml_backend_dev_backend_reg(model.dev_layer(il));
        auto   make  = reinterpret_cast<make_t>(ggml_backend_reg_get_proc_address(reg, "clover_multi_panel"));
        auto * multi = make ? make(ctx0, cur, layer.ffn_gate_inp, layer.ffn_gate_shexp, layer.ffn_up_shexp,
                                   layer.ffn_gate_inp_shexp) :
                              nullptr;
        if (multi) {
            router_logits = ggml_view_2d(ctx0, multi, 256, 16, 256 * 4, 0);
            auto * gu     = ggml_view_2d(ctx0, multi, 1024, 16, 1024 * 4, 256 * 16 * 4);
            shared_gate   = ggml_view_2d(ctx0, multi, 1, 16, 4, 1280 * 16 * 4);
            shared_value  = ggml_mul_mat(ctx0, layer.ffn_down_shexp, ggml_swiglu(ctx0, gu));
        }
    }
    if ((!cparams.causal_attn) && hparams.expert_block_coreset_top_p > 0.0f) {
        // Single-request preview: retain the smallest block-wide expert coreset
        // whose accumulated per-token top-k probability mass reaches top_p.
        GGML_ASSERT(ubatch.n_seqs == 1);
        if (!router_logits) {
            router_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
        }
        cb(router_logits, "clover_coreset_logits", il);
        auto * probs    = ggml_soft_max(ctx0, router_logits);
        auto * ids      = ggml_argsort_top_k(ctx0, router_logits, routes);
        ggml_tensor * masked   = nullptr;
        auto *        device   = model.dev_layer(il);
        if (device && n_expert == 256 && routes == 8 && cur->ne[1] == 16) {
            using make_t = ggml_tensor * (*)(ggml_backend_dev_t, ggml_context *, ggml_tensor *, ggml_tensor *,
                                             ggml_tensor *, float);
            auto make    = reinterpret_cast<make_t>(
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "clover_coreset"));
            if (make) {
                masked = make(device, ctx0, router_logits, probs, ids, hparams.expert_block_coreset_top_p);
            }
        }
        if (masked) {
            router_logits = masked;
        } else {
            auto * selected = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, cur->ne[1]), ids);
            auto * shape    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_expert);
            auto * mass =
                ggml_get_rows_back(ctx0, ggml_reshape_2d(ctx0, selected, 1, routes * cur->ne[1]),
                                   ggml_reshape_1d(ctx0, ggml_cont(ctx0, ids), routes * cur->ne[1]), shape);
            mass         = ggml_reshape_1d(ctx0, mass, n_expert);
            mass         = ggml_div(ctx0, mass, ggml_clamp(ctx0, ggml_sum_rows(ctx0, mass), 1e-9f, INFINITY));
            auto * order = ggml_argsort(ctx0, mass, GGML_SORT_ORDER_DESC);
            auto * ordered =
                ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, mass, 1, n_expert), order), n_expert);
            auto * previous = ggml_sub(ctx0, ggml_cumsum(ctx0, ordered), ordered);
            auto * keep = ggml_step(ctx0, ggml_scale_bias(ctx0, previous, -1.0f, hparams.expert_block_coreset_top_p));
            auto * allowed =
                ggml_set_rows(ctx0, ggml_fill(ctx0, shape, 0.0f), ggml_reshape_2d(ctx0, keep, 1, n_expert), order);
            allowed = ggml_reshape_1d(ctx0, allowed, n_expert);
            cb(allowed, "clover_coreset_allowed", il);
            router_logits = ggml_add(ctx0, router_logits, ggml_log(ctx0, allowed));
        }
    }

    // Adapters and separate scales still address the original gate and up weights.
    auto * gate_up = layer.ffn_gate_exps && (!loras->empty() || layer.ffn_gate_exps_s || layer.ffn_up_exps_s)
            ? nullptr : layer.ffn_gate_up_exps;
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, routes,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, gate_up,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    const bool verifier = cparams.causal_attn && routes == 6;
    const bool masked = !cparams.causal_attn && routes == 8;
    if (single_block && (verifier || masked)) {
        using make_t = bool (*)(ggml_context *, ggml_tensor *, int *);
        auto * reg = ggml_backend_dev_backend_reg(model.dev_layer(il));
        auto make = reinterpret_cast<make_t>(ggml_backend_reg_get_proc_address(reg, "clover_build_experts"));
        if (make) {
            // Metal checks the weight layout and leaves the ordinary graph intact on fallback.
            make(ctx0, moe_out, verifier ? res->clover_verify_args : nullptr);
        }
    }
    cb(moe_out, "ffn_moe_out", il);

    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp;
        if (shared_value) {
            ffn_shexp = shared_value;
        } else if (model.packed[il].shared && loras->empty() && !layer.ffn_gate_shexp_s && !layer.ffn_up_shexp_s) {
            auto * gate_up = build_lora_mm(model.packed[il].shared, cur);
            ffn_shexp = build_lora_mm(layer.ffn_down_shexp, ggml_swiglu(ctx0, gate_up), layer.ffn_down_shexp_s);
        } else {
            ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, NULL, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, NULL, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, NULL, layer.ffn_down_shexp_s,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(ffn_shexp, "ffn_shexp", il);

        if (!shared_gate) {
            shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        }
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
        // Schedule the shared branch first so the routed sum and its two additions can fuse.
        if (moe_out->op == GGML_OP_CUSTOM) {
            ggml_build_forward_expand(gf, ffn_shexp);
        }
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}
