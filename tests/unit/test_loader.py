import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from forkserve.model.config import ModelConfig, load_config
from forkserve.model.loader import expected_shapes, load_weights, num_parameters


def tiny_config(tied: bool = True) -> ModelConfig:
    return ModelConfig(32, 16, 24, 2, 4, 2, 4, 1e-6, 1e6, 64, tied)


def tensors(config: ModelConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(42)
    return {name: torch.randn(shape).bfloat16() for name, shape in expected_shapes(config).items()}


def test_load_and_count_tied(tmp_path: object) -> None:
    config = tiny_config()
    data = tensors(config)
    save_file(data, str(tmp_path / "model.safetensors"))
    weights = load_weights(tmp_path, config)
    assert weights.lm_head is weights.embed
    assert weights.embed.dtype == torch.float32
    assert torch.equal(weights.embed, data["model.embed_tokens.weight"].float())
    assert num_parameters(weights) == sum(t.numel() for t in data.values())
    assert weights.rope.cos.shape == (64, 2)


def test_untied_head_required_and_counted(tmp_path: object) -> None:
    config = tiny_config(False)
    data = tensors(config)
    head = data.pop("lm_head.weight")
    save_file(data, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="lm_head.weight"):
        load_weights(tmp_path, config)
    data["lm_head.weight"] = head
    save_file(data, str(tmp_path / "model.safetensors"))
    weights = load_weights(tmp_path, config)
    assert weights.lm_head is not weights.embed
    assert num_parameters(weights) == sum(t.numel() for t in data.values())


def test_extra_tied_head_must_match(tmp_path: object) -> None:
    config = tiny_config()
    data = tensors(config)
    data["lm_head.weight"] = data["model.embed_tokens.weight"].clone()
    save_file(data, str(tmp_path / "model.safetensors"))
    assert load_weights(tmp_path, config).lm_head is not None
    data["lm_head.weight"][0, 0] += 1
    save_file(data, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="lm_head.weight"):
        load_weights(tmp_path, config)


def test_invalid_checkpoint(tmp_path: object) -> None:
    config = tiny_config()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        load_weights(tmp_path, config)
    data = tensors(config)
    name = "model.layers.0.self_attn.q_proj.weight"
    original = data.pop(name)
    save_file(data, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match=name):
        load_weights(tmp_path, config)
    data[name] = original
    data["unexpected"] = torch.ones(1)
    save_file(data, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="unexpected"):
        load_weights(tmp_path, config)
    del data["unexpected"]
    data[name] = torch.ones(1)
    save_file(data, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="q_proj.weight.*expected.*actual"):
        load_weights(tmp_path, config)


def test_transformers_checkpoint(tmp_path: object) -> None:
    torch.manual_seed(42)
    hf_config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
    )
    model = Qwen2ForCausalLM(hf_config)
    model.save_pretrained(tmp_path)
    config = load_config(tmp_path)
    weights = load_weights(tmp_path, config)
    state = model.state_dict()
    assert torch.equal(weights.embed, state["model.embed_tokens.weight"])
    assert torch.equal(weights.final_norm, state["model.norm.weight"])
    assert torch.equal(weights.lm_head, state["lm_head.weight"])
    fields = {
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
    for index, layer in enumerate(weights.layers):
        for field, suffix in fields.items():
            assert torch.equal(getattr(layer, field), state[f"model.layers.{index}.{suffix}"])
