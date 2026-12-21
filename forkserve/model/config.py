"""Validated Qwen2 model configuration."""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    @property
    def group_size(self) -> int:
        """Return the number of query heads sharing each KV head."""
        return self.num_heads // self.num_kv_heads


def _required(raw: Mapping[str, Any], key: str) -> Any:
    if key not in raw:
        raise ValueError(f"Missing required key: {key}")
    return raw[key]


def _positive_int(raw: Mapping[str, Any], key: str) -> int:
    value = _required(raw, key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")
    return value


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a positive finite number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a positive finite number, got {value!r}")
    return float(value)


def _rope_theta(raw: Mapping[str, Any]) -> float:
    parameters = raw.get("rope_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError(f"rope_parameters must be a mapping, got {parameters!r}")
    rope_type = parameters.get("rope_type", "default")
    if rope_type != "default":
        raise ValueError(f"Unsupported rope_parameters.rope_type: {rope_type!r}")
    top = raw.get("rope_theta")
    nested = parameters.get("rope_theta")
    if "rope_theta" in raw and "rope_theta" in parameters and top != nested:
        raise ValueError(f"Conflicting rope_theta values: {top!r} and {nested!r}")
    if "rope_theta" not in raw and "rope_theta" not in parameters:
        raise ValueError("Missing required key: rope_theta")
    return _positive_float(top if "rope_theta" in raw else nested, "rope_theta")


def _validate_features(raw: Mapping[str, Any], num_layers: int) -> None:
    for key, expected in (("model_type", "qwen2"), ("hidden_act", "silu")):
        value = _required(raw, key)
        if value != expected:
            raise ValueError(f"Unsupported {key}: {value!r}")
    if raw.get("rope_scaling") is not None:
        raise ValueError(f"Unsupported rope_scaling: {raw['rope_scaling']!r}")
    sliding = raw.get("use_sliding_window", False)
    if not isinstance(sliding, bool) or sliding:
        raise ValueError(f"Unsupported use_sliding_window: {sliding!r}")
    if "layer_types" in raw:
        layers = raw["layer_types"]
        if not isinstance(layers, list) or len(layers) != num_layers:
            raise ValueError(f"Invalid layer_types: {layers!r}")
        if any(layer != "full_attention" for layer in layers):
            raise ValueError(f"Unsupported layer_types: {layers!r}")


def config_from_dict(raw: Mapping[str, Any]) -> ModelConfig:
    """Parse a Hugging Face configuration and validate supported model math."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"config must be a mapping, got {raw!r}")
    vocab = _positive_int(raw, "vocab_size")
    hidden = _positive_int(raw, "hidden_size")
    intermediate = _positive_int(raw, "intermediate_size")
    layers = _positive_int(raw, "num_hidden_layers")
    heads = _positive_int(raw, "num_attention_heads")
    kv_heads = _positive_int(raw, "num_key_value_heads")
    max_positions = _positive_int(raw, "max_position_embeddings")
    _validate_features(raw, layers)
    if heads % kv_heads:
        raise ValueError(
            f"num_attention_heads {heads} not divisible by num_key_value_heads {kv_heads}"
        )
    if "head_dim" not in raw and hidden % heads:
        raise ValueError(f"hidden_size {hidden} not divisible by num_attention_heads {heads}")
    head_dim = _positive_int(raw, "head_dim") if "head_dim" in raw else hidden // heads
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    tied = raw.get("tie_word_embeddings", False)
    if not isinstance(tied, bool):
        raise ValueError(f"tie_word_embeddings must be a bool, got {tied!r}")
    return ModelConfig(
        vocab,
        hidden,
        intermediate,
        layers,
        heads,
        kv_heads,
        head_dim,
        _positive_float(_required(raw, "rms_norm_eps"), "rms_norm_eps"),
        _rope_theta(raw),
        max_positions,
        tied,
    )


def load_config(model_dir: str | os.PathLike[str]) -> ModelConfig:
    """Read and validate config.json from a model directory."""
    path = Path(model_dir) / "config.json"
    try:
        with path.open(encoding="utf-8") as file:
            raw = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    return config_from_dict(raw)
