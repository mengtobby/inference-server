"""Tensor primitives for the Qwen2 forward pass."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor


def linear(x: Tensor, w: Tensor, b: Tensor | None = None) -> Tensor:
    """Project the last dimension using weights stored as output by input."""
    result = x @ w.T
    return result if b is None else result + b


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Scale each vector by its root mean square in fp32."""
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * normed.to(x.dtype)


@dataclass(frozen=True)
class RopeTables:
    """Half-width cosine and sine tables for split-half rotations."""

    cos: Tensor
    sin: Tensor


def build_rope_tables(
    head_dim: int, theta: float, max_positions: int, device: torch.device | str = "cpu"
) -> RopeTables:
    """Precompute position times inverse frequency in fp32."""
    if head_dim <= 0 or head_dim % 2 or theta <= 0 or max_positions <= 0:
        raise ValueError(
            "head_dim must be positive and even; theta and max_positions must be positive"
        )
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim)
    )
    angles = (
        torch.arange(max_positions, dtype=torch.int64, device=device).float()[:, None]
        * inv_freq[None, :]
    )
    return RopeTables(cos=angles.cos(), sin=angles.sin())


def _validate_positions(positions: Tensor, length: int, name: str) -> None:
    if positions.ndim != 1 or positions.shape[0] != length or positions.dtype != torch.int64:
        raise ValueError(f"{name} must be a one-dimensional int64 tensor of length {length}")


def apply_rope(x: Tensor, positions: Tensor, rope: RopeTables) -> Tensor:
    """Rotate each split-half pair using its explicit token position."""
    if x.ndim != 3 or x.shape[-1] % 2 or x.shape[-1] == 0:
        raise ValueError("x must have shape [tokens, heads, positive even head_dim]")
    if (
        rope.cos.ndim != 2
        or rope.sin.shape != rope.cos.shape
        or rope.cos.shape[1] * 2 != x.shape[-1]
    ):
        raise ValueError("RoPE tables must have matching half-head dimensions")
    _validate_positions(positions, x.shape[0], "positions")
    if torch.any(positions < 0) or torch.any(positions >= rope.cos.shape[0]):
        raise ValueError("positions must lie within the RoPE tables")
    c, s = rope.cos[positions][:, None, :].float(), rope.sin[positions][:, None, :].float()
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)


def stable_softmax(scores: Tensor, dim: int = -1) -> Tensor:
    """Normalize exponentials; each row needs a finite entry.

    Max subtraction is the seed of FlashAttention's online softmax.
    """
    scores32 = scores.float()
    exp = torch.exp(scores32 - scores32.amax(dim=dim, keepdim=True))
    return (exp / exp.sum(dim=dim, keepdim=True)).to(scores.dtype)


def causal_mask(q_positions: Tensor, k_positions: Tensor) -> Tensor:
    """Allow a key exactly when its position is no later than the query."""
    if q_positions.ndim != 1 or k_positions.ndim != 1:
        raise ValueError("query and key positions must be one-dimensional")
    if q_positions.dtype != torch.int64 or k_positions.dtype != torch.int64:
        raise ValueError("query and key positions must have int64 dtype")
    return k_positions[None, :] <= q_positions[:, None]


def gqa_attention(
    q: Tensor, k: Tensor, v: Tensor, q_positions: Tensor, k_positions: Tensor
) -> Tensor:
    """Fold query groups into rows to attend without replicating KV heads."""
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k and v must have shape [tokens, heads, head_dim]")
    tq, heads, dim = q.shape
    tk, kv_heads, kdim = k.shape
    if (
        v.shape != k.shape
        or dim != kdim
        or heads == 0
        or kv_heads == 0
        or dim == 0
        or heads % kv_heads
    ):
        raise ValueError("attention shapes must have matching dimensions and divisible head counts")
    if not q.is_floating_point() or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k and v must have the same floating-point dtype")
    if (
        q.device != k.device
        or q.device != v.device
        or q.device != q_positions.device
        or q.device != k_positions.device
    ):
        raise ValueError("attention tensors and positions must share a device")
    _validate_positions(q_positions, tq, "q_positions")
    _validate_positions(k_positions, tk, "k_positions")
    mask = causal_mask(q_positions, k_positions)
    if tk == 0 or (tq > 0 and not mask.any(dim=-1).all()):
        raise ValueError("each query must have at least one visible key")
    groups = heads // kv_heads
    qg = q.reshape(tq, kv_heads, groups, dim).permute(1, 2, 0, 3)
    qg = qg.reshape(kv_heads, groups * tq, dim).float()
    scores = (qg @ k.permute(1, 2, 0).float()) * dim**-0.5
    scores = scores.reshape(kv_heads, groups, tq, tk)
    probabilities = stable_softmax(scores.masked_fill(~mask, float("-inf")))
    out = probabilities.reshape(kv_heads, groups * tq, tk) @ v.permute(1, 0, 2).float()
    out = out.reshape(kv_heads, groups, tq, dim)
    return out.permute(2, 0, 1, 3).reshape(tq, heads, dim).to(q.dtype)


def swiglu_mlp(x: Tensor, gate_w: Tensor, up_w: Tensor, down_w: Tensor) -> Tensor:
    """Multiply the SiLU gate by the up projection, then project down."""
    return linear(functional.silu(linear(x, gate_w)) * linear(x, up_w), down_w)
