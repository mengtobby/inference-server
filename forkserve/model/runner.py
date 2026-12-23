"""Translate scheduled sequences into model inputs and paged cache operations."""

import os
from typing import Protocol

import torch
from torch import Tensor

from forkserve.attention.base import NO_WRITE, AttentionMetadata
from forkserve.model.qwen import QwenModel
from forkserve.sched.batch import Batch


class KVView(Protocol):
    """The cache bookkeeping needed by the runner."""

    num_blocks: int
    block_size: int

    def pending_copies(self) -> list[tuple[int, int, int]]:
        """Consume pending source, destination and token-count copies."""
        ...

    def is_writable(self, block_id: int) -> bool:
        """Return whether a block is neither shared nor sealed."""
        ...


class ModelRunner:
    """Own the tensor storage while the KV manager owns block bookkeeping."""

    def __init__(self, model: QwenModel, kv: KVView) -> None:
        self.model = model
        self.kv = kv
        self.debug = os.environ.get("FORKSERVE_DEBUG") == "1"
        self.last_copies: list[tuple[int, int, int]] = []  # copies made by the latest forward
        cfg = model.config
        self.kv_cache = torch.zeros(
            (cfg.num_layers, kv.num_blocks, 2, kv.block_size, cfg.num_kv_heads, cfg.head_dim),
            dtype=model.weights.embed.dtype,
            device=model.weights.embed.device,
        )

    @torch.inference_mode()
    def forward(self, batch: Batch) -> Tensor:
        """Apply copies and return the final token logits for each scheduled sequence."""
        if not batch.items:
            raise ValueError("batch must not be empty")
        copies = self.kv.pending_copies()
        self.last_copies = copies
        if copies:
            src = [source for source, _, _ in copies]
            dst = [dest for _, dest, _ in copies]
            self.kv_cache[:, dst] = self.kv_cache[:, src].clone()
        tokens: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        lengths: list[int] = []
        ends: list[int] = []
        for item in batch.items:
            seq, count = item.seq, item.num_tokens
            start = seq.next_position
            if count <= 0 or start + count > len(seq.tokens) or (seq.is_replay and count != 1):
                raise ValueError("invalid scheduled token count")
            for pos in range(start, start + count):
                if pos // self.kv.block_size >= len(seq.block_table):
                    raise ValueError("block table is too short")
                block = seq.block_table[pos // self.kv.block_size]
                slot = (
                    NO_WRITE
                    if seq.is_replay
                    else block * self.kv.block_size + pos % self.kv.block_size
                )
                if slot != NO_WRITE and self.debug and not self.kv.is_writable(block):
                    raise RuntimeError("write to shared or sealed block")
                tokens.append(seq.tokens[pos])
                positions.append(pos)
                slots.append(slot)
            lengths.append(start + count)
            ends.append(len(tokens) - 1)
        device = self.kv_cache.device
        meta = AttentionMetadata(
            lengths,
            [item.num_tokens for item in batch.items],
            [item.seq.block_table for item in batch.items],
            torch.tensor(slots, dtype=torch.long, device=device),
        )
        hidden = self.model.forward(
            torch.tensor(tokens, device=device),
            torch.tensor(positions, device=device),
            self.kv_cache,
            meta,
        )
        return self.model.logits(hidden[ends])
