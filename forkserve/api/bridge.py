"""Bridge owner-thread events into an asyncio request queue."""

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import TypeVar

from fastapi import Request

from forkserve.api.detokenize import IncrementalDetokenizer
from forkserve.api.schemas import Sampling
from forkserve.engine.core import Engine
from forkserve.engine.loop import EngineThread
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import Event, TokenEvent
from forkserve.metrics.metrics import Metrics
from forkserve.model.tokenizer import Tokenizer

T = TypeVar("T")


def tokens(tokenizer: Tokenizer, prompt: str | list[int]) -> list[int]:
    """Encode text or copy caller-supplied token IDs."""
    return tokenizer.encode(prompt) if isinstance(prompt, str) else prompt.copy()


def params(body: Sampling) -> SamplingParams:
    """Translate validated API sampling settings to engine settings."""
    return SamplingParams(body.max_tokens, body.temperature, body.top_p, body.top_k, body.seed)


def stops(body: Sampling) -> list[str]:
    """Normalize the OpenAI stop field."""
    return [body.stop] if isinstance(body.stop, str) else (body.stop or [])


async def invoke(future: Future[T]) -> T:
    """Wait without blocking the event loop."""
    return await asyncio.wrap_future(future)


class Bridge:
    """Transfer events in order and record token timings on the event loop."""

    def __init__(self, owner: EngineThread, metrics: Metrics) -> None:
        self.owner = owner
        self.metrics = metrics
        self.queue: asyncio.Queue[Event] = asyncio.Queue()
        self.loop = asyncio.get_running_loop()
        self.started = time.monotonic()
        self.last: dict[int, float] = {}
        self.request_id: str | None = None
        self.stop_decoder: IncrementalDetokenizer | None = None

    def _deliver(self, event: Event) -> None:
        if isinstance(event, TokenEvent):
            now = time.monotonic()
            previous = self.last.get(event.index)
            if previous is None:
                self.metrics.observe_ttft(now - self.started)
            else:
                self.metrics.observe_inter_token(now - previous)
            self.last[event.index] = now
        self.queue.put_nowait(event)

    def callback(self, event: Event) -> None:
        """Schedule queue delivery from the engine owner thread."""
        if self.stop_decoder is not None and isinstance(event, TokenEvent):
            self.stop_decoder.push(event.token)
            if self.stop_decoder.stopped:
                self.owner.cancel(event.request_id)
        self.loop.call_soon_threadsafe(self._deliver, event)

    async def submit(self, fn: Callable[[Engine], T]) -> T:
        """Register before the engine can emit events."""
        future = self.owner.submit(fn, self.callback)
        try:
            result = await asyncio.shield(invoke(future))
        except asyncio.CancelledError:
            result = await invoke(future)
            rid = result[0] if isinstance(result, tuple) else result
            if isinstance(rid, str):
                await invoke(self.owner.cancel(rid))
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], str):
                session_id = result[1]
                await invoke(self.owner.call(lambda engine: engine.delete_session(session_id)))
            raise
        rid = result[0] if isinstance(result, tuple) else result
        if not isinstance(rid, str):
            raise RuntimeError("engine returned an invalid request id")
        self.request_id = rid
        return result

    async def cancel(self) -> None:
        """Release active engine work at the next step boundary."""
        if self.request_id is not None:
            await invoke(self.owner.cancel(self.request_id))

    async def next(self, request: Request, monitor_disconnect: bool = True) -> Event:
        """Notice non-streaming disconnects even when tokens arrive continuously."""
        while True:
            if monitor_disconnect and await request.is_disconnected():
                raise asyncio.CancelledError
            try:
                return await asyncio.wait_for(self.queue.get(), timeout=0.1)
            except TimeoutError:
                continue
