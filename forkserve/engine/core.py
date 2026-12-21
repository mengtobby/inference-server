"""Synchronous owner of requests, scheduling, and cache lifetime."""

import logging
import secrets
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace

import torch

from forkserve.engine.errors import CapacityError, InvalidRequestError
from forkserve.engine.sequence import SamplingParams, SeqState, Sequence
from forkserve.engine.sessions import Session, Sessions
from forkserve.engine.types import (
    EngineConfig,
    EngineStats,
    ErrorEvent,
    Event,
    FinishedEvent,
    SessionReady,
    StepTrace,
    TokenEvent,
)
from forkserve.kvcache.manager import KVCacheManager
from forkserve.model.qwen import QwenModel
from forkserve.model.runner import ModelRunner
from forkserve.sample.sampler import Sampler, usable_rows, validate_params
from forkserve.sched.batch import Batch, ScheduledSeq
from forkserve.sched.scheduler import Scheduler, fits_alone


@dataclass
class Turn:
    """Progress of one sequence on one request. A sequence has a Turn only while it is busy."""

    request_id: str
    index: int  # which of the request's n choices this is
    prompt: int  # prompt length in tokens
    cached: int  # prompt tokens served from the cache
    covered: int = 0  # prompt tokens already counted as cached or computed
    output: int = 0  # tokens generated so far
    n: int = 1  # choices still to fork off when the prompt is done
    ready: bool = False  # True for session creation: stop after the prompt


_DEFAULT_CONFIG = EngineConfig()


class Engine(Sessions):
    """Serialize all changes to sequences and their cache claims."""

    def __init__(
        self,
        model: QwenModel,
        config: EngineConfig = _DEFAULT_CONFIG,
        stop_ids: Collection[int] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model, self.config, self.clock = model, config, clock
        self.stop_ids = frozenset(stop_ids)
        self._sessions: dict[str, Session] = {}
        self._turns: dict[str, Turn] = {}
        self._seqs: dict[str, Sequence] = {}
        self._events: list[Event] = []
        self._steps = self._prefill = self._prompt = self._cached = self._output = 0
        self._parks = self._forks = self._peak = 0
        self._old_cows = self._old_evictions = self._old_dedupes = 0
        self._old_preemptions = self._old_followers = 0
        self._last_step: StepTrace | None = None
        self.sampler = Sampler()
        self._reset_bookkeeping()
        self.runner = ModelRunner(self.model, self.kv)
        self.runner.debug = config.debug

    def _reset_bookkeeping(self) -> None:
        """Start with an empty block pool and empty queues. Allocates no tensors."""
        self.kv = KVCacheManager(
            self.config.num_blocks,
            self.config.block_size,
            self.config.enable_prefix_cache,
            self.clock,
        )
        self.scheduler = Scheduler(
            self.kv, self.config.scheduler, reclaim_idle=self.reclaim_idle, clock=self.clock
        )

    @staticmethod
    def _id(prefix: str) -> str:
        return prefix + "_" + secrets.token_hex(16)

    def _request_id(self, requested: str | None) -> str:
        rid = self._id("r") if requested is None else requested
        if (
            not isinstance(rid, str)
            or not rid
            or any(t.request_id == rid for t in self._turns.values())
        ):
            raise InvalidRequestError("invalid or duplicate request id")
        return rid

    def _validate_n(self, n: int) -> None:
        if type(n) is not int or not 1 <= n <= self.config.max_n:
            raise InvalidRequestError("n out of range")

    def _validate_tokens(self, tokens: list[int], empty: bool) -> None:
        if (
            not isinstance(tokens, list)
            or (not empty and not tokens)
            or any(type(t) is not int or not 0 <= t < self.model.config.vocab_size for t in tokens)
        ):
            raise InvalidRequestError("invalid token ids")

    def _validate_length(self, length: int) -> None:
        if length > self.model.config.max_position_embeddings or not fits_alone(length, self.kv):
            raise InvalidRequestError("request cannot fit")

    def _params(self, params: SamplingParams) -> SamplingParams:
        """A private, checked copy. Plain floats, because huge ints break tensor division."""
        validate_params(params)
        self._validate_tokens(params.stop_token_ids, True)
        return replace(
            params,
            temperature=float(params.temperature),
            top_p=float(params.top_p),
            seed=params.seed if params.seed is not None else secrets.randbits(62),
            stop_token_ids=params.stop_token_ids.copy(),
        )

    def _capacity(self) -> None:
        """Refuse new work when almost no block could be freed for it."""
        self._queue_capacity()
        needed = self.config.watermark * self.config.num_blocks
        available = self.kv.num_free_blocks() + self.kv.num_evictable_blocks()
        if available < needed:  # only then is it worth counting what idle sessions could give
            claims = self.idle_claims()
            available += sum(self.kv.refcount(block) == n for block, n in claims.items())
        if available < needed:
            raise CapacityError("cache watermark reached")

    def _queue_capacity(self) -> None:
        if len(self.scheduler.waiting) >= self.config.max_waiting:
            raise CapacityError("waiting queue full")

    def _session_capacity(self, new: int) -> None:
        """Parked sessions use no blocks but still use memory, so their number is limited too."""
        if len(self._sessions) + new > self.config.max_sessions:
            raise CapacityError("too many sessions")

    def _start(
        self,
        seq: Sequence,
        rid: str,
        index: int,
        prompt: int,
        n: int = 1,
        ready: bool = False,
    ) -> None:
        # Cached tokens are counted when the turn first runs: it may lose blocks while it waits.
        self._turns[seq.seq_id] = Turn(rid, index, prompt, cached=0, n=n, ready=ready)
        self._seqs[seq.seq_id] = seq
        self._prompt += prompt
        self.scheduler.add(seq)

    def submit(
        self, prompt: list[int], params: SamplingParams, n: int = 1, request_id: str | None = None
    ) -> str:
        """Queue a completion, sharing the initial prefill across its choices."""
        self._validate_tokens(prompt, False)
        self._validate_n(n)
        copied = self._params(params)
        self._validate_length(len(prompt) + copied.max_tokens)
        self._capacity()
        rid = self._request_id(request_id)
        seq = Sequence(self._id("q"), prompt.copy(), 0, [], copied, last_access=self.clock())
        self._start(seq, rid, 0, len(prompt), n=n)
        return rid

    def _finish(self, seq: Sequence) -> None:
        self.scheduler.remove(seq)
        seq.state = SeqState.FINISHED
        self._turns.pop(seq.seq_id)
        self._seqs.pop(seq.seq_id)
        if not seq.is_session:
            self.kv.release(seq)
        else:
            seq.last_access = self.clock()

    def cancel(self, request_id: str) -> bool:
        """Cancel all choices belonging to a request at a step boundary."""
        seqs = [
            self._seqs[sid] for sid, turn in self._turns.items() if turn.request_id == request_id
        ]
        for seq in seqs:
            turn = self._turns[seq.seq_id]
            for index in range(turn.index, turn.index + turn.n):
                self._events.append(FinishedEvent(request_id, index, "cancelled"))
            self._finish(seq)
        return bool(seqs)

    def _branches(self, seq: Sequence, turn: Turn) -> list[Sequence]:
        if turn.n == 1:
            return [seq]
        group = self._id("g")
        seq.fork_group_id = group
        children = self.kv.fork(seq, len(seq.tokens), turn.n - 1, group)
        for index, child in enumerate(children, 1):
            seed = seq.params.seed
            if seed is None:
                raise RuntimeError("missing sampling seed")
            child.params = replace(seq.params, seed=(seed + index) % (2**63))
            self._turns[child.seq_id] = Turn(
                turn.request_id, index, turn.prompt, turn.cached, covered=turn.prompt
            )
            self._seqs[child.seq_id] = child
        turn.n = 1
        self._forks += len(children)
        return [seq, *children]

    def _sample(self, batch: Batch, logits: torch.Tensor, events: list[Event]) -> None:
        """Choose the next token of every sequence that has now run all of its tokens.

        Results go straight into `events`, so nothing already decided is lost if a later
        sequence fails.
        """
        items: list[ScheduledSeq] = []
        rows: list[int] = []
        usable = usable_rows(logits)
        for row, item in enumerate(batch.items):
            seq, turn = item.seq, self._turns.get(item.seq.seq_id)
            if turn is None or seq.num_computed != len(seq.tokens):
                continue  # its request just failed, or its prompt is not finished
            if not usable[row]:
                self._fail_request(turn.request_id, "the model produced no usable scores", events)
            elif turn.ready:
                events.append(SessionReady(turn.request_id, seq.seq_id, len(seq.tokens)))
                self._finish(seq)
            else:
                branches = self._branches(seq, turn)
                items.extend(ScheduledSeq(branch, 1, False) for branch in branches)
                rows.extend([row] * len(branches))
        tokens = self.sampler.sample_rows(logits, rows, Batch(items, len(items)))
        for item, token in zip(items, tokens, strict=True):
            if item.seq.seq_id in self._turns:
                self._append_token(item.seq, token, events)

    def _append_token(self, seq: Sequence, token: int, events: list[Event]) -> None:
        turn = self._turns[seq.seq_id]
        seq.tokens.append(token)
        turn.output += 1
        self._output += 1
        reason = None
        if token in self.stop_ids or token in seq.params.stop_token_ids:
            reason = "stop"
        elif turn.output >= seq.params.max_tokens:
            reason = "length"
        events.append(
            TokenEvent(
                turn.request_id, turn.index, token, reason, turn.prompt, turn.output, turn.cached
            )
        )
        if reason is not None:
            self._finish(seq)
        elif seq.state == SeqState.WAITING:  # a choice that was forked off just now
            self.scheduler.add(seq)

    def _fail_request(self, request_id: str, message: str, events: list[Event]) -> None:
        """End one request with an error and leave all others alone."""
        for sid in [sid for sid, turn in self._turns.items() if turn.request_id == request_id]:
            self._finish(self._seqs[sid])
        events.append(ErrorEvent(request_id, message))

    def _recover(self, error: Exception) -> list[Event]:
        """Drop every request in flight and start with an empty cache.

        After a failed step nobody knows which K/V was written, so none of it can be trusted.
        Sessions keep their tokens and compute their K/V again on their next turn.
        """
        logging.error("engine step failed", exc_info=error)
        requests = {turn.request_id for turn in self._turns.values()}
        kv, sched = self.kv.stats(), self.scheduler.stats()
        self._old_cows += kv.cow_copies
        self._old_evictions += kv.evictions
        self._old_dedupes += kv.dedupes
        self._old_preemptions += sched.preemptions
        self._old_followers += sched.follower_skips
        # Reset by hand instead of asking the old manager, which may be what failed. The K/V
        # tensor is reused: a new one might not fit next to it, and every block is written
        # before it is read.
        for seq in [*self._seqs.values(), *(s.seq for s in self._sessions.values())]:
            seq.block_table, seq.num_computed, seq.state = [], 0, SeqState.FINISHED
        self._turns.clear()
        self._seqs.clear()
        self._reset_bookkeeping()
        self.runner.kv = self.kv
        return [ErrorEvent(rid, "internal engine error") for rid in sorted(requests)]

    def step(self) -> list[Event]:
        """Schedule one batch, commit its writes, then sample completed rows."""
        self.expire_sessions()
        events, self._events = self._events, []
        if not self.scheduler.has_work():
            if self.config.debug:
                self.check_invariants()
            return events
        try:
            self._run_batch(events)
        except Exception as error:
            events.extend(self._recover(error))
        if self.config.debug:
            self.check_invariants()
        return events

    def _run_batch(self, events: list[Event]) -> None:
        """One pass through the model: choose the work, compute it, commit it, sample from it."""
        start = time.monotonic()
        before_kv, before_sched = self.kv.stats(), self.scheduler.stats()
        batch = self.scheduler.schedule()
        self._account(batch)
        logits = self.runner.forward(batch)
        self.scheduler.on_step_done(batch, [])
        self._record(
            batch, before_kv.cow_copies, before_kv.evictions, before_sched.preemptions, start
        )
        self._sample(batch, logits, events)

    def _account(self, batch: Batch) -> None:
        """Count attached and computed prompt tokens before advancing positions."""
        for item in batch.items:
            seq = item.seq
            turn = self._turns[seq.seq_id]
            attached = max(0, min(seq.num_computed, turn.prompt) - turn.covered)
            turn.cached += attached
            self._cached += attached
            turn.covered = max(turn.covered, min(seq.num_computed, turn.prompt))
            if not seq.is_replay:
                count = max(0, min(item.num_tokens, turn.prompt - seq.num_computed))
                self._prefill += count
                turn.covered = max(turn.covered, min(turn.prompt, seq.num_computed + count))

    def _record(
        self, batch: Batch, cows: int, evictions: int, preemptions: int, start: float
    ) -> None:
        self._steps += 1
        pre = [item for item in batch.items if item.is_prefill]
        dec = [item for item in batch.items if not item.is_prefill]
        pre_tokens = sum(item.num_tokens for item in pre)
        kv, sched = self.kv.stats(), self.scheduler.stats()
        self._peak = max(self._peak, kv.referenced)
        self._last_step = StepTrace(
            self._steps,
            len(pre),
            len(dec),
            pre_tokens,
            sum(item.num_tokens for item in dec),
            kv.cow_copies - cows,
            kv.evictions - evictions,
            sched.preemptions - preemptions,
            time.monotonic() - start,
        )

    def has_work(self) -> bool:
        """Include queued cancellation events so callers can drain them."""
        return bool(self._events) or self.scheduler.has_work()

    def stats(self) -> EngineStats:
        """Return an immutable snapshot of engine and cache counters."""
        kv, sched = self.kv.stats(), self.scheduler.stats()
        return EngineStats(
            self._steps,
            self._prefill,
            self._prompt,
            self._cached,
            self._output,
            len(self.scheduler.running),
            len(self.scheduler.waiting),
            len(self._sessions),
            kv.free,
            kv.cached,
            kv.referenced,
            self._peak,
            self._old_cows + kv.cow_copies,
            self._old_evictions + kv.evictions,
            self._old_preemptions + sched.preemptions,
            self._parks,
            self._old_dedupes + kv.dedupes,
            self._old_followers + sched.follower_skips,
            self._forks,
            self._last_step,
        )

    def check_invariants(self) -> None:
        """Check cache ownership between steps."""
        self.kv.check_invariants()
