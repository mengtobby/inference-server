"""Checks a request must pass before it may touch the queues or the cache."""

import secrets
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from forkserve.engine.errors import CapacityError, InvalidRequestError
from forkserve.engine.sequence import SamplingParams
from forkserve.sample.sampler import validate_params
from forkserve.sched.scheduler import fits_alone

if TYPE_CHECKING:
    from forkserve.engine.core import Engine


class Admission:
    """Part of Engine: says no early, with a clear reason, and changes nothing when it does."""

    def _request_id(self, requested: str | None) -> str:
        engine = cast("Engine", self)
        rid = engine._id("r") if requested is None else requested
        if (
            not isinstance(rid, str)
            or not rid
            or any(t.request_id == rid for t in engine._turns.values())
        ):
            raise InvalidRequestError("invalid or duplicate request id")
        return rid

    def _validate_n(self, n: int) -> None:
        engine = cast("Engine", self)
        if type(n) is not int or not 1 <= n <= engine.config.max_n:
            raise InvalidRequestError("n out of range")

    def _validate_tokens(self, tokens: list[int], empty: bool) -> None:
        engine = cast("Engine", self)
        if (
            not isinstance(tokens, list)
            or (not empty and not tokens)
            or any(
                type(t) is not int or not 0 <= t < engine.model.config.vocab_size for t in tokens
            )
        ):
            raise InvalidRequestError("invalid token ids")

    def _validate_length(self, length: int) -> None:
        engine = cast("Engine", self)
        if length > engine.model.config.max_position_embeddings or not fits_alone(
            length, engine.kv
        ):
            raise InvalidRequestError("request cannot fit")

    def _params(self, params: SamplingParams) -> SamplingParams:
        """A private, checked copy. Plain floats, because huge ints break tensor division."""
        validate_params(params)
        self._validate_tokens(params.stop_token_ids, True)
        copied = replace(
            params,
            temperature=float(params.temperature),
            top_p=float(params.top_p),
            seed=params.seed if params.seed is not None else secrets.randbits(62),
            stop_token_ids=params.stop_token_ids.copy(),
        )
        validate_params(copied)  # again, because converting can round a tiny number to zero
        return copied

    def _capacity(self) -> None:
        """Refuse new work when almost no block could be freed for it."""
        engine = cast("Engine", self)
        self._queue_capacity()
        needed = engine.config.watermark * engine.config.num_blocks
        available = engine.kv.num_free_blocks() + engine.kv.num_evictable_blocks()
        if available < needed:  # only then is it worth counting what idle sessions could give
            claims = engine.idle_claims()
            available += sum(engine.kv.refcount(block) == n for block, n in claims.items())
        if available < needed:
            raise CapacityError("cache watermark reached")

    def _queue_capacity(self) -> None:
        engine = cast("Engine", self)
        if len(engine.scheduler.waiting) >= engine.config.max_waiting:
            raise CapacityError("waiting queue full")

    def _session_capacity(self, new: int) -> None:
        """Parked sessions use no blocks but still use memory, so their number is limited too."""
        engine = cast("Engine", self)
        if len(engine._sessions) + new > engine.config.max_sessions:
            raise CapacityError("too many sessions")
