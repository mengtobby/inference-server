"""Qwen2 decoder using a pluggable paged attention backend."""

import torch
from torch import Tensor

from forkserve.attention.base import AttentionBackend, AttentionMetadata
from forkserve.model.config import ModelConfig
from forkserve.model.layers import apply_rope, linear, rms_norm, swiglu_mlp
from forkserve.model.loader import LayerWeights, ModelWeights


class QwenModel:
    """Run decoder layers while the backend owns cache writes."""

    def __init__(
        self, weights: ModelWeights, config: ModelConfig, backend: AttentionBackend
    ) -> None:
        self.weights = weights
        self.config = config
        self.backend = backend

    def _layer(
        self,
        x: Tensor,
        positions: Tensor,
        cache: Tensor,
        meta: AttentionMetadata,
        index: int,
        weights: LayerWeights,
    ) -> Tensor:
        cfg = self.config
        norm = rms_norm(x, weights.input_norm, cfg.rms_norm_eps)
        q = linear(norm, weights.q_w, weights.q_b).reshape(-1, cfg.num_heads, cfg.head_dim)
        k = linear(norm, weights.k_w, weights.k_b).reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        v = linear(norm, weights.v_w, weights.v_b).reshape(-1, cfg.num_kv_heads, cfg.head_dim)
        q = apply_rope(q, positions, self.weights.rope)
        k = apply_rope(k, positions, self.weights.rope)
        attended = self.backend.forward(index, q, k, v, cache, meta)
        x = x + linear(attended.reshape(x.shape[0], -1), weights.o_w)
        norm = rms_norm(x, weights.post_attn_norm, cfg.rms_norm_eps)
        return x + swiglu_mlp(norm, weights.gate_w, weights.up_w, weights.down_w)

    @torch.inference_mode()
    def forward(
        self, input_ids: Tensor, positions: Tensor, kv_cache: Tensor, meta: AttentionMetadata
    ) -> Tensor:
        """Return normalized hidden states for all scheduled token rows."""
        x = self.weights.embed[input_ids]
        for index, weights in enumerate(self.weights.layers):
            x = self._layer(x, positions, kv_cache, meta, index, weights)
        return rms_norm(x, self.weights.final_norm, self.config.rms_norm_eps)

    @torch.inference_mode()
    def logits(self, hidden: Tensor) -> Tensor:
        """Project hidden states to fp32 vocabulary logits."""
        return linear(hidden, self.weights.lm_head).float()
