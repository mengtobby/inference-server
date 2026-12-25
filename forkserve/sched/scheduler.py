"""Continuous batching with prefix followers and recompute preemption."""

import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from forkserve.engine.sequence import SeqState, Sequence
from forkserve.kvcache.manager import KVCacheManager
from forkserve.sched.batch import Batch, ScheduledSeq
from forkserve.sched.policies import ForkAffinityPolicy, Policy

FOLLOW = -1  # another sequence is computing the same block in this step
MAX_WITHHELD = 4  # steps a prefill waits for enough budget to finish a block, then stops waiting


@dataclass(frozen=True)
class SchedulerConfig:
    """Bound each batch and each prefill so decodes can make progress.

    `prefill_budget_while_decoding` caps the prompt tokens of a step that also decodes, so a
    running generation never waits long for its next token; None means no cap beyond
    `max_batch_tokens`. A step with nothing to decode is not capped, since nobody waits on it.
    """

    max_batch_tokens: int = 8192
    max_num_seqs: int = 256
    prefill_chunk: int = 512
    dedupe_inflight: bool = True
    prefill_budget_while_decoding: int | None = None

    def __post_init__(self) -> None:
        if min(self.max_batch_tokens, self.max_num_seqs, self.prefill_chunk) <= 0:
            raise ValueError("scheduler limits must be positive")
        cap = self.prefill_budget_while_decoding
        if cap is not None and cap <= 0:
            raise ValueError("prefill_budget_while_decoding must be positive")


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
        reclaim_idle: Callable[[int], bool] = lambda shortage: False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.kv, self.config = kv, config
        self.policy = policy if policy is not None else ForkAffinityPolicy()
        self.reclaim_idle, self.clock = reclaim_idle, clock
        self._running: list[Sequence] = []
        self._waiting: list[Sequence] = []
        self._replays: set[str] = set()
        # kv.changes when parking last found nothing to park. Until it moves, nothing can be.
        self._idle_checked: int | None = None
        self._withheld: dict[str, int] = {}  # steps each prefill has waited for budget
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
        # Compare by identity: comparing two sequences field by field would be slow.
        self._running = [s for s in self._running if s is not seq]
        self._waiting = [s for s in self._waiting if s is not seq]
        self._withheld.pop(seq.seq_id, None)

    def preempt(self, seq: Sequence) -> None:
        """Release a running sequence and put it first for recomputation."""
        if not any(s is seq for s in self._running):
            raise ValueError("sequence is not running")
        self.remove(seq)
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
        self, target: Sequence, count: int, chosen: set[str], allow_preempt: bool
    ) -> bool:
        """Reserve blocks for target, asking for sacrifices from the cheapest to the dearest.

        Cached blocks are evicted by reserve itself. After that: park idle sessions, take blocks
        from waiting sequences, and only then (if allowed) preempt running ones. Sequences in
        `chosen` are already part of this step, so their blocks are about to be written.
        """
        if self.kv.reserve(target, count):
            return True
        while self._idle_checked != self.kv.changes:
            if not self.reclaim_idle(self.kv.shortage(target, count)):
                self._idle_checked = self.kv.changes
            if self.kv.reserve(target, count):
                return True
        for holder in reversed(self._waiting.copy()):
            if holder is target or not holder.block_table or holder.seq_id in chosen:
                continue
            self.kv.release(holder)  # counts as a change, so idle sessions are looked at again
            if self.kv.reserve(target, count):
                return True
        while allow_preempt:
            victim = self._victim(chosen)
            if victim is None:
                return False
            self.preempt(victim)
            if victim is target:
                return False
            if self.kv.reserve(target, count):
                return True
        return False

    def _chunk(self, seq: Sequence, budget: int) -> int:
        """Tokens to run next. Prefill stops at block boundaries so others can reuse the blocks.

        A prefill_chunk smaller than a block is rounded up to one block. Returns 0 when the rest
        of this step's budget cannot finish a block, since the next step may have more left. A
        sequence waits like this for at most MAX_WITHHELD steps in all; after that it takes what
        is left every step, without stopping at block boundaries, so a steady crowd of decodes
        cannot starve it. It never waits in the middle of a block, where waiting gains nothing.
        """
        remaining = len(seq.tokens) - seq.next_position
        count = min(remaining, max(self.config.prefill_chunk, self.kv.block_size), budget)
        waited = self._withheld.get(seq.seq_id, 0)
        if count == remaining or waited >= MAX_WITHHELD:
            return count
        end = seq.num_computed + count
        aligned = end - end % self.kv.block_size
        if aligned > seq.num_computed:
            return aligned - seq.num_computed
        at_boundary = seq.num_computed % self.kv.block_size == 0
        if budget < self.config.max_batch_tokens and at_boundary and waited < MAX_WITHHELD:
            self._withheld[seq.seq_id] = waited + 1
            return 0
        self._withheld[seq.seq_id] = MAX_WITHHELD
        return count

    def _reserve_chunk(self, seq: Sequence, count: int) -> int:
        while count > 0:
            if self.kv.reserve(seq, count):
                return count
            count //= 2
            if count > self.kv.block_size:
                count -= count % self.kv.block_size
        return 0

    def _append(
        self, items: list[ScheduledSeq], chosen: set[str], seq: Sequence, count: int
    ) -> None:
        if seq.is_replay:
            self._replays.add(seq.seq_id)
        chosen.add(seq.seq_id)
        items.append(ScheduledSeq(seq, count, len(seq.tokens) - seq.next_position > 1))

    def _prefill(self, seq: Sequence, budget: int, keys: set[Hashable], chosen: set[str]) -> int:
        """Reserve the next chunk. Returns its size, 0 if nothing fits, or FOLLOW to skip."""
        self.kv.attach_prefix(seq)
        key = self.kv.next_block_key(seq)
        if self.config.dedupe_inflight and key is not None and key in keys:
            self._followers += 1
            return FOLLOW
        count = self._chunk(seq, budget)
        # Ask idle sessions for room before settling for less, or a long prompt would crawl.
        if count and not self._make_room(seq, count, chosen, False):
            count = self._reserve_chunk(seq, count // 2)
        if count and key is not None:
            keys.add(key)
        return count

    def schedule(self) -> Batch:
        """Build one batch; pending writes are protected from all preemption."""
        self._steps += 1
        self._replays.clear()
        items: list[ScheduledSeq] = []
        chosen: set[str] = set()
        keys: set[Hashable] = set()
        budget = self.config.max_batch_tokens
        for seq in self._running.copy():
            if budget == 0 or len(items) == self.config.max_num_seqs:
                break
            preempted = seq.state != SeqState.RUNNING  # by a sequence earlier in this loop
            if preempted or len(seq.tokens) - seq.next_position != 1:
                continue
            if self._make_room(seq, 1, chosen, True):
                self._append(items, chosen, seq, 1)
                budget -= 1
        budget = self._prompt_budget(budget, decoding=bool(items))
        for seq in self._running.copy():
            if budget == 0 or len(items) == self.config.max_num_seqs:
                break
            if seq.seq_id in chosen:
                continue
            count = self._prefill(seq, budget, keys, chosen)
            if count > 0:
                self._append(items, chosen, seq, count)
                budget -= count
        self._admit(items, keys, chosen, budget)
        if not items and self.has_work():
            self._force_progress(items, chosen)
        return Batch(items, sum(item.num_tokens for item in items))

    def _prompt_budget(self, budget: int, decoding: bool) -> int:
        """Prompt tokens this step may take. A cap below one block is rounded up to a block,
        since a prompt stops at block boundaries and could not use less."""
        cap = self.config.prefill_budget_while_decoding
        if cap is None or not decoding:
            return budget
        return min(budget, max(cap, self.kv.block_size))

    def _start(self, seq: Sequence) -> None:
        self._waiting = [s for s in self._waiting if s is not seq]
        self._running.append(seq)
        seq.state = SeqState.RUNNING
        self._admitted += 1

    def _admit(
        self, items: list[ScheduledSeq], keys: set[Hashable], chosen: set[str], budget: int
    ) -> None:
        if budget == 0 or not self._waiting or len(self._running) >= self.config.max_num_seqs:
            return  # nobody can start, so do not spend time ordering the queue
        for seq in self.policy.order(self._waiting.copy(), self._running.copy(), self.kv):
            if budget == 0 or len(self._running) >= self.config.max_num_seqs:
                break
            count = self._prefill(seq, budget, keys, chosen)
            if count == FOLLOW:
                continue
            if count == 0:
                break  # nobody behind may overtake, or a large request could wait forever
            self._start(seq)
            self._append(items, chosen, seq, count)
            budget -= count

    def _force_progress(self, items: list[ScheduledSeq], chosen: set[str]) -> None:
        """Nothing fitted, so let the oldest sequence run one token at everyone else's expense."""
        seq = self._running[0] if self._running else self._waiting[0]
        self.kv.attach_prefix(seq)
        if not self._make_room(seq, 1, {seq.seq_id}, True):
            self.kv.release(seq)
            if not self._make_room(seq, 1, {seq.seq_id}, True):
                raise RuntimeError("sequence cannot fit even after reclaiming memory")
        if seq.state != SeqState.RUNNING:
            self._start(seq)
        self._append(items, chosen, seq, 1)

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
                self.remove(seq)
                seq.state = SeqState.FINISHED
        self._replays.clear()
