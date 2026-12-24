"""Persistent session operations, including cache parking and expiration."""

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from forkserve.engine.errors import InvalidRequestError, SessionBusyError, SessionNotFoundError
from forkserve.engine.sequence import SamplingParams, SeqState, Sequence
from forkserve.engine.types import SessionInfo

if TYPE_CHECKING:
    from forkserve.engine.core import Engine


@dataclass
class Session:
    """A sequence that outlives its requests, plus what the server remembers about it."""

    seq: Sequence
    ttl: float
    children: list[str]
    children_named: int = 0


class Sessions:
    """Methods share the engine's single-threaded bookkeeping."""

    def _session(self, session_id: str) -> Session:
        engine = cast("Engine", self)
        session = engine._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        session.seq.last_access = engine.clock()
        return session

    def create_session(
        self,
        prompt: list[int],
        ttl_seconds: float = 600.0,
        request_id: str | None = None,
        params: SamplingParams | None = None,
    ) -> tuple[str, str]:
        """Queue a session prefill and return its request and session IDs.

        With `params` the same request then generates, as `generate` would, and its first token
        comes out of the step that reads the last of the prompt. The session is reported ready
        before that token.
        """
        engine = cast("Engine", self)
        if (
            not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise InvalidRequestError("ttl_seconds must be positive and finite")
        engine._validate_tokens(prompt, False)
        copied = None if params is None else engine._params(params)
        engine._validate_length(len(prompt) + (0 if copied is None else copied.max_tokens))
        engine._capacity()
        engine._session_capacity(1)
        rid = engine._request_id(request_id)
        sid = engine._id("s")
        seq = Sequence(
            sid,
            prompt.copy(),
            0,
            [],
            copied or SamplingParams(),
            is_session=True,
            last_access=engine.clock(),
        )
        engine._sessions[sid] = Session(seq, float(ttl_seconds), [])
        engine._start(seq, rid, 0, len(prompt), ready=copied is None, announce=copied is not None)
        return rid, sid

    def generate(
        self,
        session_id: str,
        append: list[int],
        params: SamplingParams,
        request_id: str | None = None,
    ) -> str:
        """Append a turn and queue generation, retaining the resulting tokens.

        The appended tokens join the session at once and stay even if the turn is cancelled or
        fails. To undo a turn, truncate the session back to its earlier length.
        """
        engine = cast("Engine", self)
        session = engine._session(session_id)
        seq = session.seq
        if seq.seq_id in engine._turns:
            raise SessionBusyError(session_id)
        engine._validate_tokens(append, True)
        copied = engine._params(params)
        engine._validate_length(len(seq.tokens) + len(append) + copied.max_tokens)
        engine._queue_capacity()
        rid = engine._request_id(request_id)
        seq.tokens.extend(append)
        seq.params = copied
        engine._start(seq, rid, 0, len(seq.tokens))
        return rid

    def fork(self, session_id: str, at_token: int | None = None, n: int = 1) -> list[str]:
        """Share the available computed prefix with idle child sessions."""
        engine = cast("Engine", self)
        session = engine._session(session_id)
        seq = session.seq
        engine._validate_n(n)
        at = len(seq.tokens) if at_token is None else at_token
        if type(at) is not int or not 0 < at <= len(seq.tokens):
            raise InvalidRequestError("invalid fork position")
        engine._session_capacity(n)
        # The session counts its own children, so a name is never reused, even after a child is
        # deleted or the cache is rebuilt.
        first = session.children_named + 1
        session.children_named += n
        names = [f"{session_id}.{index}" for index in range(first, first + n)]
        children = engine.kv.fork(seq, at, n, engine._id("g"), names)
        for child in children:
            child.state = SeqState.FINISHED
            child.last_access = engine.clock()
            engine._sessions[child.seq_id] = Session(child, session.ttl, [])
            session.children.append(child.seq_id)
        engine._forks += n
        return [child.seq_id for child in children]

    def truncate(self, session_id: str, to_token: int) -> None:
        """Discard a suffix from an idle session."""
        engine = cast("Engine", self)
        seq = engine._session(session_id).seq
        if seq.seq_id in engine._turns:
            raise SessionBusyError(session_id)
        if type(to_token) is not int or not 0 < to_token <= len(seq.tokens):
            raise InvalidRequestError("invalid truncation position")
        engine.kv.truncate(seq, to_token)

    def delete_session(self, session_id: str) -> None:
        """Cancel any turn, drop the session and make its private blocks first to be evicted."""
        engine = cast("Engine", self)
        session = engine._session(session_id)
        seq = session.seq
        turn = engine._turns.get(seq.seq_id)
        if turn is not None:
            engine.cancel(turn.request_id)
        engine.kv.release(seq)
        engine.kv.mark_cold(seq.seq_id)
        engine.kv.forget(seq.seq_id)
        parent = engine._sessions.get(seq.parent_id or "")
        if parent is not None and session_id in parent.children:
            parent.children.remove(session_id)
        del engine._sessions[session_id]

    def session_info(self, session_id: str) -> SessionInfo:
        """Return a snapshot rather than exposing the mutable sequence."""
        engine = cast("Engine", self)
        session = engine._session(session_id)
        seq = session.seq
        return SessionInfo(
            session_id,
            len(seq.tokens),
            seq.num_computed,
            len(seq.block_table),
            sum(engine.kv.refcount(b) > 1 for b in seq.block_table),
            seq.parent_id,
            tuple(session.children),
            seq.last_access,
            "busy" if seq.seq_id in engine._turns else "idle",
        )

    def session_tokens(self, session_id: str) -> list[int]:
        """Return a copy of the session's token history."""
        engine = cast("Engine", self)
        return engine._session(session_id).seq.tokens.copy()

    def expire_sessions(self) -> None:
        """Expire only idle sessions so active work is never interrupted."""
        engine = cast("Engine", self)
        now = engine.clock()
        expired = [
            sid
            for sid, s in engine._sessions.items()
            if sid not in engine._turns and now - s.seq.last_access >= s.ttl
        ]
        for sid in expired:
            engine.delete_session(sid)

    def _idle(self) -> list[Sequence]:
        """Idle sessions that hold blocks, longest idle first."""
        engine = cast("Engine", self)
        idle = [
            s.seq
            for sid, s in engine._sessions.items()
            if sid not in engine._turns and s.seq.block_table
        ]
        return sorted(idle, key=lambda seq: seq.last_access)

    def idle_claims(self) -> Counter[int]:
        """How many idle sessions hold each block. If that is all its users, it can be freed."""
        return Counter(block for seq in self._idle() for block in seq.block_table)

    def reclaim_idle(self, shortage: int = 1) -> bool:
        """Park the longest-idle sessions until `shortage` more blocks can be reused.

        A parked session keeps its tokens and gives up its blocks. Sessions whose blocks are all
        in use by running work are skipped, because parking them would free nothing. Returns
        False when no session was parked.
        """
        engine = cast("Engine", self)
        kv, claims = engine.kv, self.idle_claims()
        parked = gained = 0
        for seq in self._idle():
            # The last block has the fewest users, so it decides whether anything can be freed.
            last = seq.block_table[-1]
            if gained >= shortage or kv.refcount(last) != claims[last]:
                continue
            claims.subtract(seq.block_table)
            gained += kv.num_reclaimable_by_release(seq)
            kv.release(seq)
            parked += 1
        engine._parks += parked
        return parked > 0
