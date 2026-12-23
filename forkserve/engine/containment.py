"""Contain a step in which some rows came out with broken scores (NaN or infinity).

Why the damage is normally limited to this step: in attention, every query reads the K/V of every
earlier position, and a NaN or infinity anywhere in what it reads makes its own output broken. Each
stored block was read in full by the row that wrote it (that row's scores were checked), so stored
K/V is normally sound and the fault happened in this step. Only the broken requests fail, and
everyone else keeps both their cache and the work this step did for them.

As a safeguard the K/V that the broken rows read is still checked. A block that really holds
broken values is dropped from the cache together with every sequence that uses it; nothing else is
touched.
"""

import logging
from typing import TYPE_CHECKING, cast

import torch

from forkserve.engine.sequence import SeqState, Sequence
from forkserve.engine.types import ErrorEvent, Event
from forkserve.sched.batch import Batch, ScheduledSeq

if TYPE_CHECKING:
    from forkserve.engine.core import Engine

FAILURE_MESSAGE = "the model produced no usable scores"


class Containment:
    """Methods share the engine's single-threaded bookkeeping."""

    def _contain(
        self, batch: Batch, logits: torch.Tensor, usable: list[bool], events: list[Event]
    ) -> Batch:
        """Fail the broken requests and return the part of the batch that may be committed."""
        engine = cast("Engine", self)
        bad = [item for item, fine in zip(batch.items, usable, strict=True) if not fine]
        failed = {engine._turns[item.seq.seq_id].request_id for item in bad}
        broken = self._broken_blocks([item.seq for item in bad])
        self._clear_writes(bad)
        logging.error(
            "unusable scores: failing %d request(s), %d stored block(s) broken",
            len(failed),
            len(broken),
        )
        for sid, turn in list(engine._turns.items()):
            if turn.request_id in failed:
                self._fail(engine._seqs[sid])
        reset = self._drop_broken(broken) if broken else set()
        engine._failed_requests += len(failed)
        events.extend(ErrorEvent(rid, FAILURE_MESSAGE) for rid in sorted(failed))
        kept = [
            item
            for item in batch.items
            if item.seq.seq_id in engine._turns and item.seq.seq_id not in reset
        ]
        return Batch(kept, sum(item.num_tokens for item in kept))

    def _fail(self, seq: Sequence) -> None:
        """End a sequence's turn without committing this step's writes."""
        engine = cast("Engine", self)
        engine._finish(seq)
        if seq.is_session:
            # Its prompt tokens stay. Blocks reserved for this step's tokens go.
            engine.kv.truncate(seq, len(seq.tokens))

    def _broken_blocks(self, seqs: list[Sequence]) -> set[int]:
        """Blocks whose stored (committed) K/V holds NaN or infinity."""
        engine = cast("Engine", self)
        cache, size = engine.runner.kv_cache, engine.kv.block_size
        broken: set[int] = set()
        for seq in seqs:
            for index, block in enumerate(seq.block_table):
                stored = min(size, seq.num_computed - index * size)
                if stored <= 0:
                    break
                if block not in broken and not torch.isfinite(cache[:, block, :, :stored]).all():
                    broken.add(block)
        return broken

    def _clear_writes(self, items: list[ScheduledSeq]) -> None:
        """Zero what the broken rows wrote this step, so no reused slot keeps a NaN.

        A kernel that reads whole blocks multiplies masked slots by zero, and zero times NaN is
        still NaN.
        """
        engine = cast("Engine", self)
        size = engine.kv.block_size
        blocks: list[int] = []
        offsets: list[int] = []
        for item in items:
            seq = item.seq
            if seq.is_replay:
                continue  # it read the cache but wrote nothing
            for pos in range(seq.num_computed, seq.num_computed + item.num_tokens):
                blocks.append(seq.block_table[pos // size])
                offsets.append(pos % size)
        if blocks:
            cache = engine.runner.kv_cache
            index = torch.tensor(blocks, device=cache.device)
            engine.runner.kv_cache[:, index, :, torch.tensor(offsets, device=cache.device)] = 0

    def _drop_broken(self, broken: set[int]) -> set[str]:
        """Make every user of a broken block compute again, then forget the blocks.

        Running and waiting sequences go back to the queue; idle sessions are parked and compute
        their K/V on their next turn. Returns the IDs of the sequences that lost their blocks.
        """
        engine = cast("Engine", self)
        users = [seq for seq in engine.kv.live.values() if broken.intersection(seq.block_table)]
        for seq in users:
            if seq.state == SeqState.RUNNING and seq.seq_id in engine._turns:
                engine.scheduler.preempt(seq)
            else:
                engine.kv.release(seq)
        engine.kv.discard(broken)
        cache = engine.runner.kv_cache
        cache[:, torch.tensor(sorted(broken), device=cache.device)] = 0
        return {seq.seq_id for seq in users}
