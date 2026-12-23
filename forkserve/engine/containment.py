"""Contain a step in which some requests produced NaN or infinity.

A request fails this step if its scores are broken or if any K/V it wrote is not finite. The
second check matters: an infinite key can get zero weight from its writer's own query, so the
writer's scores look fine, while a later query with the opposite sign turns it into NaN. Because
every step's writes are checked before they are committed, everything stored is finite, and a
failure is the fault of this step for that request alone. Only the failed requests stop; everyone
else keeps their cache and the work this step did for them.

As a safeguard against memory corrupted some other way, the stored K/V the failed rows read is
checked too. A block that really holds NaN or infinity is dropped together with every sequence
that uses it, including the source of a copy-on-write made from it this step.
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
WRITE_CHECK_SLICE = 512  # slots per check; about 12 MB of K/V for Qwen2.5-0.5B in float32
BLOCK_CHECK_SLICE = 32  # whole blocks per check; the same 12 MB


class Containment:
    """Methods share the engine's single-threaded bookkeeping."""

    def _contain(self, batch: Batch, usable: list[bool], events: list[Event]) -> Batch:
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
        # Report the failures first: if dropping blocks goes wrong, recovery no longer sees them.
        engine._failed_requests += len(failed)
        events.extend(ErrorEvent(rid, FAILURE_MESSAGE) for rid in sorted(failed))
        reset = self._drop_broken(broken) if broken else set()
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

    def _writes_finite(self, batch: Batch) -> list[bool]:
        """For each item: is everything it wrote this step finite? Checked in slices, to bound
        the temporary copy."""
        engine = cast("Engine", self)
        cache = engine.runner.kv_cache
        blocks, offsets, owners = self._written_slots(batch.items)
        fine = [True] * len(batch.items)
        for start in range(0, len(blocks), WRITE_CHECK_SLICE):
            end = start + WRITE_CHECK_SLICE
            index = torch.tensor(blocks[start:end], device=cache.device)
            where = torch.tensor(offsets[start:end], device=cache.device)
            written = cache[:, index, :, where]  # [slots, layers, K or V, heads, dim]
            ok = torch.isfinite(written).flatten(1).all(1).tolist()
            for owner, slot_ok in zip(owners[start:end], ok, strict=True):
                fine[owner] = fine[owner] and slot_ok
        return fine

    def _broken_blocks(self, seqs: list[Sequence]) -> set[int]:
        """Blocks whose stored (committed) K/V holds NaN or infinity, plus their copy sources."""
        engine = cast("Engine", self)
        cache, size = engine.runner.kv_cache, engine.kv.block_size
        full: dict[int, None] = {}  # ordered and without repeats
        tails: dict[int, int] = {}  # partial block -> how many of its slots are stored
        for seq in seqs:
            stored_blocks, tail = divmod(seq.num_computed, size)
            full.update(dict.fromkeys(seq.block_table[:stored_blocks]))
            if tail and stored_blocks < len(seq.block_table):
                block = seq.block_table[stored_blocks]
                tails[block] = max(tails.get(block, 0), tail)
        broken = _non_finite_blocks(cache, list(full))
        broken.update(
            block
            for block, stored in tails.items()
            if block not in full and not torch.isfinite(cache[:, block, :, :stored]).all()
        )
        # A copy made this step holds what its source holds, and the source has other users.
        broken.update(src for src, dst, _ in engine.runner.last_copies if dst in broken)
        return broken

    def _written_slots(self, items: list[ScheduledSeq]) -> tuple[list[int], list[int], list[int]]:
        """Block, offset and item index of every slot the items write this step."""
        size = cast("Engine", self).kv.block_size
        blocks: list[int] = []
        offsets: list[int] = []
        owners: list[int] = []
        for number, item in enumerate(items):
            seq = item.seq
            if seq.is_replay:
                continue  # it read the cache but wrote nothing
            for pos in range(seq.num_computed, seq.num_computed + item.num_tokens):
                blocks.append(seq.block_table[pos // size])
                offsets.append(pos % size)
                owners.append(number)
        return blocks, offsets, owners

    def _clear_writes(self, items: list[ScheduledSeq]) -> None:
        """Zero what the failed rows wrote this step, so no reused slot keeps a NaN.

        A kernel that reads whole blocks multiplies masked slots by zero, and zero times NaN is
        still NaN.
        """
        engine = cast("Engine", self)
        blocks, offsets, _ = self._written_slots(items)
        if blocks:
            cache = engine.runner.kv_cache
            index = torch.tensor(blocks, device=cache.device)
            cache[:, index, :, torch.tensor(offsets, device=cache.device)] = 0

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
                engine._parks += seq.seq_id not in engine._turns  # an idle session
                engine.kv.release(seq)
        engine.kv.discard(broken)
        cache = engine.runner.kv_cache
        cache[:, torch.tensor(sorted(broken), device=cache.device)] = 0
        return {seq.seq_id for seq in users}


def _non_finite_blocks(cache: torch.Tensor, blocks: list[int]) -> set[int]:
    """Which of these whole blocks hold NaN or infinity, checked a slice of blocks at a time.

    A block's sum is non-finite whenever the block holds NaN or infinity, and summing is
    several times faster than testing every value. Large finite values can also overflow the
    sum, so each block whose sum fails is then tested value by value.
    """
    broken: set[int] = set()
    for start in range(0, len(blocks), BLOCK_CHECK_SLICE):
        part = blocks[start : start + BLOCK_CHECK_SLICE]
        sums = _block_sums(cache, part)
        suspects = [
            block for block, ok in zip(part, torch.isfinite(sums).tolist(), strict=True) if not ok
        ]
        broken.update(block for block in suspects if not torch.isfinite(cache[:, block]).all())
    return broken


def _block_sums(cache: torch.Tensor, blocks: list[int]) -> torch.Tensor:
    """Each block's sum, in float32 so ordinary half-precision values do not overflow it."""
    chunk = cache.index_select(1, torch.tensor(blocks, device=cache.device))
    return chunk.sum(dim=[dim for dim in range(chunk.dim()) if dim != 1], dtype=torch.float32)
