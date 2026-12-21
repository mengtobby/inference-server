"""Continuous batching with prefix followers and recompute preemption."""

import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from forkserve.engine.sequence import SeqState, Sequence
from forkserve.kvcache.manager import KVCacheManager
from forkserve.sched.batch import Batch, ScheduledSeq
from forkserve.sched.policies import ForkAffinityPolicy, Policy


@dataclass(frozen=True)
class SchedulerConfig:
    """Bound each batch and each prefill so decodes can make progress."""

    max_batch_tokens: int = 8192
    max_num_seqs: int = 256
    prefill_chunk: int = 512
    dedupe_inflight: bool = True

    def __post_init__(self) -> None:
        if min(self.max_batch_tokens, self.max_num_seqs, self.prefill_chunk) <= 0:
            raise ValueError("scheduler limits must be positive")


@dataclass(frozen=True)
class SchedulerStats:
    """Cumulative scheduling counters."""

    preemptions: int
    follower_skips: int
    admitted: int
    steps: int


def fits_alone(num_tokens: int, kv: KVCacheManager) -> bool:
    """Leave one spare block for a copy-on-write when running alone."""
    if num_tokens < 0:
        raise ValueError("num_tokens must be nonnegative")
    return (num_tokens + kv.block_size - 1) // kv.block_size + 1 <= kv.num_blocks


class Scheduler:
    """Own queue membership; the engine owns finished sequences and their blocks."""

    def __init__(
        self,
        kv: KVCacheManager,
        config: SchedulerConfig = SchedulerConfig(),
        policy: Policy | None = None,
        reclaim_idle: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.kv, self.config = kv, config
        self.policy = policy if policy is not None else ForkAffinityPolicy()
        self.reclaim_idle, self.clock = reclaim_idle, clock
        self._running: list[Sequence] = []
        self._waiting: list[Sequence] = []
        self._replays: set[str] = set()
        self._preemptions = self._followers = self._admitted = self._steps = 0

    @property
    def running(self) -> list[Sequence]:
        """Return an admission-ordered copy of the running queue."""
        return self._running.copy()

    @property
    def waiting(self) -> list[Sequence]:
        """Return a copy so callers cannot change queue membership."""
        return self._waiting.copy()

    def add(self, seq: Sequence) -> None:
        """Queue a nonempty sequence once, preserving any existing cache claims."""
        if not seq.tokens or any(s.seq_id == seq.seq_id for s in self._running + self._waiting):
            raise ValueError("empty sequence or duplicate sequence id")
        if seq.state != SeqState.PREEMPTED:
            seq.state = SeqState.WAITING
        self._waiting.append(seq)

    def remove(self, seq: Sequence) -> None:
        """Forget a sequence without changing its cache ownership."""
        self._running = [s for s in self._running if s is not seq]
        self._waiting = [s for s in self._waiting if s is not seq]

    def preempt(self, seq: Sequence) -> None:
        """Release a running sequence and put it first for recomputation."""
        if not any(s is seq for s in self._running):
            raise ValueError("sequence is not running")
        self._running.remove(seq)
        self.kv.release(seq)
        seq.state = SeqState.PREEMPTED
        self._waiting.insert(0, seq)
        self._preemptions += 1

    def has_work(self) -> bool:
        """Whether either queue contains a request."""
        return bool(self._running or self._waiting)

    def stats(self) -> SchedulerStats:
        """Return a snapshot of cumulative counters."""
        return SchedulerStats(self._preemptions, self._followers, self._admitted, self._steps)

    def _victim(self, protected: set[str]) -> Sequence | None:
        candidates = [s for s in reversed(self._running) if s.seq_id not in protected]
        if not candidates:
            return None
        groups = [s.fork_group_id for s in self._running if s.fork_group_id is not None]
        return min(
            candidates,
            key=lambda s: (
                self.kv.num_reclaimable_by_release(s) == 0,
                s.fork_group_id is not None and groups.count(s.fork_group_id) > 1,
            ),
        )

    def _make_room(
        self, target: Sequence, count: int, protected: set[str], allow_preempt: bool
    ) -> bool:
        while not self.kv.reserve(target, count):
            if self.reclaim_idle():
                continue
            holder = next(
                (
                    s
                    for s in reversed(self._waiting)
                    if s is not target and s.block_table and s.seq_id not in protected
                ),
                None,
            )
            if holder is not None:
                self.kv.release(holder)
                continue
            victim = self._victim(protected) if allow_preempt else None
            if victim is None:
                return False
            self.preempt(victim)
            if victim is target:
                return False
        return True

    def _chunk(self, seq: Sequence, budget: int) -> int:
        remaining = len(seq.tokens) - seq.next_position
        count = min(remaining, self.config.prefill_chunk, budget)
        if count < remaining:
            end = seq.num_computed + count
            aligned = end - end % self.kv.block_size
            if aligned > seq.num_computed:
                count = aligned - seq.num_computed
        return count

    def _reserve_chunk(self, seq: Sequence, count: int) -> int:
        while count > 0:
            if self.kv.reserve(seq, count):
                return count
            count //= 2
            if count > self.kv.block_size:
                count -= count % self.kv.block_size
        return 0

    def _append(self, items: list[ScheduledSeq], seq: Sequence, count: int) -> None:
        replay = seq.is_replay
        if replay:
            self._replays.add(seq.seq_id)
        items.append(ScheduledSeq(seq, count, len(seq.tokens) - seq.next_position > 1))

    def _prefill(self, seq: Sequence, budget: int, keys: set[Hashable]) -> int:
        self.kv.attach_prefix(seq)
        key = self.kv.next_block_key(seq)
        if self.config.dedupe_inflight and key is not None and key in keys:
            self._followers += 1
            return -1
        count = self._reserve_chunk(seq, self._chunk(seq, budget))
        if count and key is not None:
            keys.add(key)
        return count

    def schedule(self) -> Batch:
        """Build one batch; pending writes are protected from all preemption."""
        self._steps += 1
        self._replays.clear()
        items: list[ScheduledSeq] = []
        keys: set[Hashable] = set()
        budget = self.config.max_batch_tokens
        for seq in self._running.copy():
            if budget == 0 or len(items) == self.config.max_num_seqs:
                break
            if seq in self._running and len(seq.tokens) - seq.next_position == 1:
                protected = {item.seq.seq_id for item in items}
                if self._make_room(seq, 1, protected, True):
                    self._append(items, seq, 1)
                    budget -= 1
        for seq in self._running.copy():
            if budget == 0 or len(items) == self.config.max_num_seqs:
                break
            if any(item.seq is seq for item in items):
                continue
            count = self._prefill(seq, budget, keys)
            if count > 0:
                self._append(items, seq, count)
                budget -= count
        self._admit(items, keys, budget)
        if not items and self.has_work():
            self._force_progress(items)
        return Batch(items, sum(item.num_tokens for item in items))

    def _admit(self, items: list[ScheduledSeq], keys: set[Hashable], budget: int) -> None:
        for seq in self.policy.order(self._waiting.copy(), self._running.copy(), self.kv):
            if budget == 0 or len(self._running) >= self.config.max_num_seqs:
                break
            count = self._prefill(seq, budget, keys)
            if count < 0:
                continue
            if count == 0:
                count = self._chunk(seq, budget)
                if not self._make_room(seq, count, {i.seq.seq_id for i in items}, False):
                    break
            self._waiting.remove(seq)
            self._running.append(seq)
            seq.state = SeqState.RUNNING
            self._admitted += 1
            self._append(items, seq, count)
            budget -= count

    def _force_progress(self, items: list[ScheduledSeq]) -> None:
        seq = self._running[0] if self._running else self._waiting[0]
        self.kv.attach_prefix(seq)
        count = min(self._chunk(seq, self.config.max_batch_tokens), 1)
        if not self._make_room(seq, count, {seq.seq_id}, True):
            self.kv.release(seq)
            count = 1
            if not self._make_room(seq, count, {seq.seq_id}, True):
                raise RuntimeError("sequence cannot fit even after reclaiming memory")
        if seq in self._waiting:
            self._waiting.remove(seq)
            self._running.append(seq)
            seq.state = SeqState.RUNNING
            self._admitted += 1
        self._append(items, seq, count)

    def on_step_done(self, batch: Batch, finished: list[str]) -> None:
        """Commit completed writes; finished cache claims remain owned by the engine."""
        for item in batch.items:
            seq = item.seq
            if seq.seq_id not in self._replays:
                seq.num_computed += item.num_tokens
                self.kv.commit_full_blocks(seq)
            seq.last_access = self.clock()
        done = set(finished)
        for seq in self._running.copy():
            if seq.seq_id in done:
                self._running.remove(seq)
                seq.state = SeqState.FINISHED
        self._replays.clear()
