import torch
import torch.nn.functional as functional

from forkserve.attention.base import AttentionMetadata
from forkserve.attention.torch_ref import TorchRefBackend


def test_scattered_attention_and_replay() -> None:
    torch.manual_seed(4)
    q = torch.randn(5, 4, 8)
    k = torch.randn(5, 2, 8)
    v = torch.randn(5, 2, 8)
    cache = torch.zeros(1, 4, 2, 2, 2, 8)
    meta = AttentionMetadata([3, 2], [3, 2], [[3, 0], [2]], torch.tensor([6, 7, 0, 4, 5]))
    backend = TorchRefBackend()
    actual = backend.forward(0, q, k, v, cache, meta)
    for start, length in [(0, 3), (3, 2)]:
        expected = functional.scaled_dot_product_attention(
            q[start : start + length].transpose(0, 1),
            k[start : start + length].repeat_interleave(2, 1).transpose(0, 1),
            v[start : start + length].repeat_interleave(2, 1).transpose(0, 1),
            is_causal=True,
        ).transpose(0, 1)
        torch.testing.assert_close(actual[start : start + length], expected)
    before = cache.clone()
    replay = AttentionMetadata([3], [1], [[3, 0]], torch.tensor([-1]))
    result = backend.forward(0, q[2:3], k[2:3], v[2:3], cache, replay)
    torch.testing.assert_close(result, actual[2:3])
    assert torch.equal(cache, before)


def test_cached_prefix_with_multitoken_queries() -> None:
    torch.manual_seed(123)
    backend = TorchRefBackend()
    cache = torch.zeros(1, 7, 2, 2, 2, 8)
    q, k, v = (torch.randn(8, heads, 8) for heads in (4, 2, 2))
    # Two contexts of lengths five and three, with disjoint, scattered physical blocks.
    prefix = AttentionMetadata([3, 2], [3, 2], [[5, 1, 6], [3, 0]], torch.tensor([10, 11, 2, 6, 7]))
    backend.forward(0, q[[0, 1, 2, 5, 6]], k[[0, 1, 2, 5, 6]], v[[0, 1, 2, 5, 6]], cache, prefix)
    step = AttentionMetadata([5, 3], [2, 1], [[5, 1, 6], [3, 0]], torch.tensor([3, 12, 0]))
    actual = backend.forward(0, q[[3, 4, 7]], k[[3, 4, 7]], v[[3, 4, 7]], cache, step)
    for row, start, length, count in [(0, 0, 5, 2), (2, 5, 3, 1)]:
        mask = torch.arange(length)[None, :] <= torch.arange(length - count, length)[:, None]
        expected = functional.scaled_dot_product_attention(
            q[start + length - count : start + length].transpose(0, 1),
            k[start : start + length].repeat_interleave(2, 1).transpose(0, 1),
            v[start : start + length].repeat_interleave(2, 1).transpose(0, 1),
            attn_mask=mask,
        ).transpose(0, 1)
        torch.testing.assert_close(actual[row : row + count], expected)
