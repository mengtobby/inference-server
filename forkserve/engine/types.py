"""Immutable engine configuration, events, and snapshots."""

import os
from dataclasses import dataclass, field

from forkserve.sched.scheduler import SchedulerConfig


@dataclass(frozen=True)
class EngineConfig:
    """Limits and switches, fixed for the life of the engine."""

    num_blocks: int = 1024
    block_size: int = 16
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    enable_prefix_cache: bool = True
    watermark: float = 0.05
    max_waiting: int = 1024
    max_n: int = 64
    max_sessions: int = 4096
    debug: bool = field(default_factory=lambda: os.environ.get("FORKSERVE_DEBUG") == "1")

    def __post_init__(self) -> None:
        limits = (self.num_blocks, self.block_size, self.max_n, self.max_waiting, self.max_sessions)
        if min(limits) < 1:
            raise ValueError("engine limits must be positive")
        if not 0 <= self.watermark <= 1:
            raise ValueError("watermark must be in [0, 1]")


@dataclass(frozen=True)
class TokenEvent:
    """One new token. finish_reason is set on the last one: "stop" or "length"."""

    request_id: str
    index: int
    token: int
    finish_reason: str | None
    num_prompt_tokens: int
    num_output_tokens: int
    num_cached_tokens: int


@dataclass(frozen=True)
class FinishedEvent:
    """A choice ended without a new token, for example because it was cancelled."""

    request_id: str
    index: int
    finish_reason: str


@dataclass(frozen=True)
class SessionReady:
    """A new session's prompt is in the cache."""

    request_id: str
    session_id: str
    num_tokens: int


@dataclass(frozen=True)
class ErrorEvent:
    """The request was dropped because a step failed."""

    request_id: str
    message: str


Event = TokenEvent | FinishedEvent | SessionReady | ErrorEvent


@dataclass(frozen=True)
class SessionInfo:
    """A snapshot of one session. shared_blocks are also used by another sequence."""

    session_id: str
    length: int
    num_computed: int
    blocks: int
    shared_blocks: int
    parent: str | None
    children: tuple[str, ...]
    last_access: float
    state: str


@dataclass(frozen=True)
class StepTrace:
    """What one step did, for the trace log."""

    step: int
    prefill_items: int
    decode_items: int
    prefill_tokens: int
    decode_tokens: int
    cow_copies: int
    evictions: int
    preemptions: int
    seconds: float


@dataclass(frozen=True)
class EngineStats:
    """Totals since start, plus the current state of the queues and the block pool."""

    steps: int
    computed_prefill_tokens: int
    prompt_tokens: int
    cached_prompt_tokens: int
    output_tokens: int
    running: int
    waiting: int
    sessions: int
    free_blocks: int
    cached_blocks: int
    referenced_blocks: int
    peak_referenced_blocks: int
    cow_copies: int
    evictions: int
    preemptions: int
    parks: int
    dedupes: int
    follower_skips: int
    forks: int
    failed_requests: int  # failed because the model produced unusable scores
    last_step: StepTrace | None
