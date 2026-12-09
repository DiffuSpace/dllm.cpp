from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

from .base import ModelBase, gguf
from .qwen import _LinearAttentionVReorderBase

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("CloverMoeModelLM")
class CloverMoeModel(_LinearAttentionVReorderBase):
    model_arch = gguf.MODEL_ARCH.CLOVER_MOE
    supports_mtp_export = False

    def __init__(self, *args, **kwargs):
        self.no_mtp = True
        super().__init__(*args, **kwargs)

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        interval = self.hparams["full_attention_interval"]
        expected = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(self.hparams["num_hidden_layers"])
        ]
        if self.hparams.get("layer_types", expected) != expected:
            raise ValueError("This omni port requires the periodic Clover attention layout")
        super().set_gguf_parameters()
        coreset_top_p = (
            self.hparams.get("moe_block_coreset_top_p", 0.9)
            if self.hparams.get("moe_block_coreset_enabled", False) else 0.0
        )
        self.gguf_writer.add_expert_block_coreset_top_p(coreset_top_p)
        self.gguf_writer.add_ssm_bd_reference_block_size(self.hparams.get("block_size", 32))
        self.gguf_writer.add_mask_token_id(self.hparams["mask_token_id"])
        self.gguf_writer.add_expert_shared_count(self.hparams.get("num_shared_experts", 1))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        for suffix in (
            "conv_right_weight",
            "bd_softmax_logit_scale",
            "bd_softmax_history_bias",
            "bd_softmax_history_c",
        ):
            if name.endswith("." + suffix):
                import torch

                nk = self.hparams["linear_num_key_heads"]
                nv = self.hparams["linear_num_value_heads"]
                data_torch = data_torch.float()
                if suffix == "conv_right_weight":
                    data_torch = data_torch.squeeze(1)
                    qk = 2 * nk * self.hparams["linear_key_head_dim"]
                    data_torch = torch.cat(
                        (
                            data_torch[:qk],
                            self._reorder_v_heads(data_torch[qk:], 0, nk, nv // nk, self.hparams["linear_value_head_dim"]),
                        ),
                        dim=0,
                    )
                else:
                    data_torch = self._reorder_v_heads(data_torch.reshape(nv), 0, nk, nv // nk, 1)
                yield self.map_tensor_name(name), data_torch
                return
        if name.endswith(".A_log") or (name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight")):
            data_torch = data_torch.float()

        yield from super().modify_tensors(data_torch, name, bid)
