"""The interface between the model and whichever code computes attention."""

from dataclasses import dataclass
from typing import Protocol

import torch

# A slot_mapping entry with this value means "run this token but do not store its K/V".
NO_WRITE = -1


@dataclass(frozen=True)
class AttentionMetadata:
    """Where each sequence's tokens sit in the flat batch and in the block pool.

    Sequence i owns the next query_lens[i] rows of the flat batch. Those rows are positions
    seq_lens[i] - query_lens[i] up to seq_lens[i] - 1. Token t of a sequence is stored in block
    block_tables[i][t // block_size] at offset t % block_size.
    """

    seq_lens: list[int]
    query_lens: list[int]
    block_tables: list[list[int]]
    slot_mapping: torch.Tensor  # [T] int64: block_id * block_size + offset, or NO_WRITE


class AttentionBackend(Protocol):
    """Computes attention over paged K/V."""

    def forward(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: torch.Tensor,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        """Store the new K/V, then attend causally within each sequence.

        q is [T, num_heads, head_dim]; k and v are [T, num_kv_heads, head_dim]; RoPE is already
        applied to q and k. kv_cache is
        [num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim], where index 0 of the "2"
        is K and index 1 is V (FlashInfer's paged NHD layout per layer). It is written in place.
        Returns [T, num_heads, head_dim].
        """
        ...
