import copy
import json
from dataclasses import FrozenInstanceError

import pytest

from forkserve.model.config import config_from_dict, load_config


@pytest.fixture
def legacy():
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
        "hidden_size": 896,
        "initializer_range": 0.02,
        "intermediate_size": 4864,
        "max_position_embeddings": 32768,
        "max_window_layers": 21,
        "model_type": "qwen2",
        "num_attention_heads": 14,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "sliding_window": 32768,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.43.1",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 151936,
    }


def test_legacy_config(legacy):
    original = copy.deepcopy(legacy)
    config = config_from_dict(legacy)
    assert legacy == original
    assert (config.vocab_size, config.hidden_size, config.intermediate_size) == (151936, 896, 4864)
    assert (config.num_layers, config.num_heads, config.num_kv_heads) == (24, 14, 2)
    assert (config.head_dim, config.group_size, config.max_position_embeddings) == (64, 7, 32768)
    assert (config.rms_norm_eps, config.rope_theta, config.tie_word_embeddings) == (1e-6, 1e6, True)
    with pytest.raises(FrozenInstanceError):
        config.head_dim = 2


def test_transformers_five_config(legacy):
    legacy.pop("rope_theta")
    legacy.pop("torch_dtype")
    legacy.pop("tie_word_embeddings")
    legacy.update(
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        dtype="bfloat16",
        layer_types=["full_attention"] * 24,
        sliding_window=None,
        head_dim=64,
    )
    original = copy.deepcopy(legacy)
    config = config_from_dict(legacy)
    assert config.rope_theta == 1e6
    assert config.head_dim == 64
    assert config.tie_word_embeddings is False
    assert legacy == original


@pytest.mark.parametrize(
    ("changes", "key"),
    [
        ({"model_type": "llama"}, "model_type"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"vocab_size": 0}, "vocab_size"),
        ({"hidden_size": -1}, "hidden_size"),
        ({"intermediate_size": 0}, "intermediate_size"),
        ({"num_hidden_layers": 0}, "num_hidden_layers"),
        ({"num_attention_heads": 0}, "num_attention_heads"),
        ({"num_key_value_heads": 0}, "num_key_value_heads"),
        ({"max_position_embeddings": 0}, "max_position_embeddings"),
        ({"head_dim": 0}, "head_dim"),
        ({"head_dim": 3}, "head_dim"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
        ({"hidden_size": 897}, "hidden_size"),
        ({"rms_norm_eps": 0}, "rms_norm_eps"),
        ({"rope_theta": -1}, "rope_theta"),
        ({"rope_scaling": {}}, "rope_scaling"),
        ({"rope_parameters": {"rope_type": "linear", "rope_theta": 1e6}}, "rope_type"),
        ({"rope_parameters": {"rope_type": "default", "rope_theta": 5}}, "rope_theta"),
        ({"use_sliding_window": True}, "use_sliding_window"),
        ({"layer_types": ["full_attention"]}, "layer_types"),
        ({"layer_types": ["sliding_attention"] * 24}, "layer_types"),
        ({"vocab_size": True}, "vocab_size"),
        ({"rms_norm_eps": float("nan")}, "rms_norm_eps"),
        ({"tie_word_embeddings": "yes"}, "tie_word_embeddings"),
        ({"rope_parameters": []}, "rope_parameters"),
    ],
)
def test_invalid_config(legacy, changes, key):
    legacy.update(changes)
    with pytest.raises(ValueError, match=key):
        config_from_dict(legacy)


@pytest.mark.parametrize(
    "key",
    [
        "model_type",
        "hidden_act",
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
    ],
)
def test_missing_required(legacy, key):
    del legacy[key]
    with pytest.raises(ValueError, match=key):
        config_from_dict(legacy)


def test_load_config(tmp_path, legacy):
    path = tmp_path / "config.json"
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_config(tmp_path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        load_config(tmp_path)
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert load_config(tmp_path).head_dim == 64
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        load_config(tmp_path)
