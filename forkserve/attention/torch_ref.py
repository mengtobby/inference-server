"""Correct paged attention using PyTorch's reference attention."""

import torch
import torch.nn.functional as functional
from torch import Tensor

from forkserve.attention.base import NO_WRITE, AttentionMetadata


class TorchRefBackend:
    """Write paged K/V, then attend to each sequence independently."""

    def forward(
        self,
        layer_idx: int,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        kv_cache: Tensor,
        meta: AttentionMetadata,
    ) -> Tensor:
        """Write new rows, then attend causally to each sequence in fp32."""
        cache = kv_cache[layer_idx]
        block_size = cache.shape[2]
        slots = meta.slot_mapping
        valid = slots != NO_WRITE
        blocks = torch.div(slots[valid], block_size, rounding_mode="floor")
        offsets = slots[valid] % block_size
        cache[blocks, 0, offsets] = k[valid]
        cache[blocks, 1, offsets] = v[valid]
        outputs = []
        start = 0
        for length, query_len, table in zip(
            meta.seq_lens, meta.query_lens, meta.block_tables, strict=True
        ):
            positions = torch.arange(length, device=q.device)
            ids = torch.tensor(table, device=q.device, dtype=torch.long)
            block_ids = ids[positions // block_size]
            offsets = positions % block_size
            keys = cache[block_ids, 0, offsets].repeat_interleave(q.shape[1] // k.shape[1], 1)
            values = cache[block_ids, 1, offsets].repeat_interleave(q.shape[1] // k.shape[1], 1)
            queries = q[start : start + query_len].transpose(0, 1).float()
            mask = (
                positions[None, :]
                <= torch.arange(length - query_len, length, device=q.device)[:, None]
            )
            result = functional.scaled_dot_product_attention(
                queries,
                keys.transpose(0, 1).float(),
                values.transpose(0, 1).float(),
                attn_mask=mask,
            )
            outputs.append(result.transpose(0, 1).to(q.dtype))
            start += query_len
        return torch.cat(outputs, dim=0)
