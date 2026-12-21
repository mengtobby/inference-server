"""Strict loading of Qwen2 safetensors weights."""

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from forkserve.model.config import ModelConfig
from forkserve.model.layers import RopeTables, build_rope_tables


@dataclass(frozen=True)
class LayerWeights:
    input_norm: Tensor
    q_w: Tensor
    q_b: Tensor
    k_w: Tensor
    k_b: Tensor
    v_w: Tensor
    v_b: Tensor
    o_w: Tensor
    post_attn_norm: Tensor
    gate_w: Tensor
    up_w: Tensor
    down_w: Tensor


@dataclass(frozen=True)
class ModelWeights:
    embed: Tensor
    layers: tuple[LayerWeights, ...]
    final_norm: Tensor
    lm_head: Tensor
    rope: RopeTables


_LAYER_NAMES = {
    "input_norm": "input_layernorm.weight",
    "q_w": "self_attn.q_proj.weight",
    "q_b": "self_attn.q_proj.bias",
    "k_w": "self_attn.k_proj.weight",
    "k_b": "self_attn.k_proj.bias",
    "v_w": "self_attn.v_proj.weight",
    "v_b": "self_attn.v_proj.bias",
    "o_w": "self_attn.o_proj.weight",
    "post_attn_norm": "post_attention_layernorm.weight",
    "gate_w": "mlp.gate_proj.weight",
    "up_w": "mlp.up_proj.weight",
    "down_w": "mlp.down_proj.weight",
}


def expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return checkpoint shapes for all required parameters."""
    d, inter = config.hidden_size, config.intermediate_size
    q, kv = config.num_heads * config.head_dim, config.num_kv_heads * config.head_dim
    shapes = {"model.embed_tokens.weight": (config.vocab_size, d), "model.norm.weight": (d,)}
    layer_shapes = [
        (d,),
        (q, d),
        (q,),
        (kv, d),
        (kv,),
        (kv, d),
        (kv,),
        (d, q),
        (d,),
        (inter, d),
        (inter, d),
        (d, inter),
    ]
    for index in range(config.num_layers):
        for suffix, shape in zip(_LAYER_NAMES.values(), layer_shapes, strict=True):
            shapes[f"model.layers.{index}.{suffix}"] = shape
    if not config.tie_word_embeddings:
        shapes["lm_head.weight"] = (config.vocab_size, d)
    return shapes


def _validate(handle: Any, config: ModelConfig) -> None:
    shapes = expected_shapes(config)
    names = set(handle.keys())
    missing = sorted(shapes.keys() - names)
    if missing:
        raise ValueError(f"Missing tensor names: {missing[:10]}")
    allowed = set(shapes)
    if config.tie_word_embeddings:
        allowed.add("lm_head.weight")
    unexpected = sorted(names - allowed)
    if unexpected:
        raise ValueError(f"Unexpected tensor names: {unexpected[:10]}")
    if config.tie_word_embeddings and "lm_head.weight" in names:
        shapes["lm_head.weight"] = shapes["model.embed_tokens.weight"]
    for name, expected in shapes.items():
        actual = tuple(handle.get_slice(name).get_shape())
        if actual != expected:
            raise ValueError(f"{name}: expected shape {expected}, actual shape {actual}")
    if (
        config.tie_word_embeddings
        and "lm_head.weight" in names
        and not torch.equal(
            handle.get_tensor("lm_head.weight"), handle.get_tensor("model.embed_tokens.weight")
        )
    ):
        raise ValueError("lm_head.weight differs from tied model.embed_tokens.weight")


def load_weights(
    model_dir: str | os.PathLike[str],
    config: ModelConfig,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ModelWeights:
    """Validate the checkpoint, then move each parameter to its destination."""
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    with safe_open(str(path), framework="pt") as handle:
        _validate(handle, config)
        data = {
            name: handle.get_tensor(name).to(device=device, dtype=dtype)
            for name in expected_shapes(config)
        }
    layers = tuple(
        LayerWeights(
            **{
                field: data[f"model.layers.{index}.{suffix}"]
                for field, suffix in _LAYER_NAMES.items()
            }
        )
        for index in range(config.num_layers)
    )
    embed = data["model.embed_tokens.weight"]
    return ModelWeights(
        embed,
        layers,
        data["model.norm.weight"],
        embed if config.tie_word_embeddings else data["lm_head.weight"],
        build_rope_tables(
            config.head_dim, config.rope_theta, config.max_position_embeddings, device
        ),
    )


def num_parameters(weights: ModelWeights) -> int:
    """Count distinct parameter storage pointers, excluding RoPE tables."""
    tensors = [weights.embed, weights.final_norm, weights.lm_head]
    tensors.extend(
        getattr(layer, field.name) for layer in weights.layers for field in fields(layer)
    )
    seen: set[int] = set()
    total = 0
    for tensor in tensors:
        pointer = tensor.data_ptr()
        if pointer not in seen:
            seen.add(pointer)
            total += tensor.numel()
    return total
