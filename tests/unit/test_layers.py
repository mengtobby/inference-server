import pytest
import torch
import torch.nn.functional as functional
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2MLP,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
)

from forkserve.model.layers import (
    apply_rope,
    build_rope_tables,
    causal_mask,
    gqa_attention,
    linear,
    rms_norm,
    stable_softmax,
    swiglu_mlp,
)


def test_linear_and_rms_norm():
    torch.manual_seed(1)
    x, w, b = torch.randn(3, 8), torch.randn(5, 8), torch.randn(5)
    torch.testing.assert_close(linear(x, w, b), x @ w.T + b)
    weight = torch.randn(8)
    expected = weight * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6))
    ref = Qwen2RMSNorm(8, eps=1e-6)
    ref.weight.data.copy_(weight)
    torch.testing.assert_close(rms_norm(x, weight, 1e-6), expected)
    torch.testing.assert_close(rms_norm(x, weight, 1e-6), ref(x))


def test_rope_against_hf_and_properties():
    torch.manual_seed(2)
    config = Qwen2Config(
        hidden_size=16,
        num_attention_heads=2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e6,
        },
    )
    rope = build_rope_tables(8, 1e6, 32)
    positions = torch.tensor([0, 3, 12])
    x = torch.randn(3, 2, 8)
    cos, sin = Qwen2RotaryEmbedding(config)(x, positions[None, :])
    torch.testing.assert_close(rope.cos[positions], cos[0, :, :4], atol=1e-6, rtol=0)
    torch.testing.assert_close(rope.sin[positions], sin[0, :, :4], atol=1e-6, rtol=0)
    hf, _ = apply_rotary_pos_emb(x.permute(1, 0, 2)[None], x.permute(1, 0, 2)[None], cos, sin)
    actual = apply_rope(x, positions, rope)
    torch.testing.assert_close(actual, hf[0].permute(1, 0, 2), atol=1e-6, rtol=0)
    torch.testing.assert_close(actual.norm(dim=-1), x.norm(dim=-1))
    q, k = torch.randn(1, 1, 8), torch.randn(1, 1, 8)

    def dot(m: int, n: int) -> torch.Tensor:
        return (
            apply_rope(q, torch.tensor([m]), rope) * apply_rope(k, torch.tensor([n]), rope)
        ).sum()

    torch.testing.assert_close(dot(2, 8), dot(7, 13), atol=1e-4, rtol=0)
    c, s = rope.cos[3], rope.sin[3]
    pairs = x[1, 0].reshape(-1, 2)
    interleaved = torch.stack(
        (pairs[:, 0] * c - pairs[:, 1] * s, pairs[:, 1] * c + pairs[:, 0] * s), -1
    ).flatten()
    assert not torch.allclose(actual[1, 0], interleaved)


def test_softmax_and_mask():
    scores = torch.tensor([[10000.0, 10001.0, 9999.0], [-10000.0, -10001.0, -9999.0]])
    result = stable_softmax(scores)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.softmax(scores, -1))
    assert torch.equal(
        causal_mask(torch.tensor([0, 2]), torch.tensor([0, 1, 3])),
        torch.tensor([[True, False, False], [True, True, False]]),
    )


@pytest.mark.parametrize("groups", [1, 2, 7])
def test_attention(groups):
    torch.manual_seed(3)
    q, k, v = torch.randn(6, 2 * groups, 8), torch.randn(6, 2, 8), torch.randn(6, 2, 8)
    positions = torch.arange(6)
    kr, vr = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    scores = torch.einsum("thd,shd->hts", q, kr) * 8**-0.5
    scores = scores.masked_fill(~causal_mask(positions, positions), float("-inf"))
    expected = torch.einsum("hts,shd->thd", scores.softmax(-1), vr)
    actual = gqa_attention(q, k, v, positions, positions)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(gqa_attention(q[-1:], k, v, positions[-1:], positions), actual[-1:])


def test_validation():
    for args in [(0, 1.0, 1), (3, 1.0, 1), (4, 0.0, 1), (4, 1.0, 0)]:
        with pytest.raises(ValueError):
            build_rope_tables(*args)
    rope = build_rope_tables(4, 10000.0, 3)
    x = torch.randn(2, 1, 4)
    for positions in [
        torch.tensor([0.0, 1.0]),
        torch.tensor([[0, 1]]),
        torch.tensor([0]),
        torch.tensor([0, 3]),
        torch.tensor([-1, 0]),
    ]:
        with pytest.raises(ValueError):
            apply_rope(x, positions, rope)
    with pytest.raises(ValueError):
        gqa_attention(
            torch.randn(2, 3, 4),
            x.expand(-1, 2, -1),
            x.expand(-1, 2, -1),
            torch.arange(2),
            torch.arange(2),
        )
    with pytest.raises(ValueError):
        gqa_attention(x, x, x.double(), torch.arange(2), torch.arange(2))


def test_mlp():
    torch.manual_seed(4)
    config = Qwen2Config(hidden_size=8, intermediate_size=12)
    mlp = Qwen2MLP(config)
    x = torch.randn(3, 8)
    torch.testing.assert_close(
        swiglu_mlp(x, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight), mlp(x)
    )
    torch.testing.assert_close(
        swiglu_mlp(x, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight),
        functional.linear(
            functional.silu(functional.linear(x, mlp.gate_proj.weight))
            * functional.linear(x, mlp.up_proj.weight),
            mlp.down_proj.weight,
        ),
    )


def test_attention_does_not_materialize_grouped_kv():
    torch.manual_seed(5)
    groups, kv_heads, tokens, dim = 7, 2, 512, 64
    q = torch.randn(1, groups * kv_heads, dim)
    k, v = torch.randn(tokens, kv_heads, dim), torch.randn(tokens, kv_heads, dim)
    with torch.profiler.profile(profile_memory=True) as profile:
        gqa_attention(q, k, v, torch.tensor([tokens - 1]), torch.arange(tokens))
    grouped_kv_bytes = groups * k.numel() * k.element_size()
    allocations = [(event.name, event.cpu_memory_usage) for event in profile.events()]
    assert all(size < grouped_kv_bytes for _, size in allocations), allocations
