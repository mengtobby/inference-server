"""Run all engine operations on one owner thread."""

import logging
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import TypeVar

from forkserve.engine.core import Engine
from forkserve.engine.errors import ForkserveError
from forkserve.engine.types import EngineStats, ErrorEvent, Event

T = TypeVar("T")
_LOG = logging.getLogger(__name__)


class EngineThread:
    """Serialize engine operations and deliver events on the owner thread."""

    def __init__(self, engine: Engine, on_step: Callable[[EngineStats], None] | None = None):
        self._engine = engine
        self._on_step = on_step
        self._queue: queue.Queue[Callable[[bool], None] | None] = queue.Queue()
        self._subscribers: dict[str, Callable[[Event], None]] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="forkserve-engine", daemon=True)
        self._started = False
        self._stopped = False

    def start(self) -> None:
        """Start the owner once; a stopped owner cannot be restarted."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("engine thread is stopped")
            if not self._started:
                self._started = True
                self._thread.start()

    def stop(self) -> None:
        """Stop accepting work and wait for the owner to fail pending work."""
        with self._lock:
            if not self._stopped:
                self._stopped = True
                if not self._started:
                    self._started = True
                    self._thread.start()
                self._queue.put(None)
        if threading.current_thread() is not self._thread:
            self._thread.join()

    def call(self, fn: Callable[[Engine], T]) -> Future[T]:
        """Run a closure at a step boundary and return its result asynchronously."""
        return self._enqueue(fn, None)

    def submit(self, fn: Callable[[Engine], T], on_event: Callable[[Event], None]) -> Future[T]:
        """Register the callback before exposing the submitted request ID."""
        return self._enqueue(fn, on_event)

    def cancel(self, request_id: str) -> Future[bool]:
        """Queue cancellation; its events follow normal event routing."""
        return self.call(lambda engine: engine.cancel(request_id))

    def _enqueue(
        self, fn: Callable[[Engine], T], callback: Callable[[Event], None] | None
    ) -> Future[T]:
        future: Future[T] = Future()

        def execute(stopping: bool) -> None:
            if not future.set_running_or_notify_cancel():
                return
            if stopping:
                future.set_exception(RuntimeError("engine thread is stopped"))
                return
            try:
                result = fn(self._engine)
                if callback is not None:
                    rid = result[0] if isinstance(result, tuple) and result else result
                    if not isinstance(rid, str) or not rid or rid in self._subscribers:
                        raise ValueError("submit must return a unique request ID")
                    self._subscribers[rid] = callback
                self._observe()  # before the reply, so a caller always sees current metrics
                future.set_result(result)
            except ForkserveError as error:
                future.set_exception(error)
            except Exception as error:
                future.set_exception(error)
                self._unexpected(error)

        with self._lock:
            if self._stopped:
                future.set_exception(RuntimeError("engine thread is stopped"))
            else:
                self._queue.put(execute)
        return future

    def _deliver(self, event: Event) -> None:
        callback = self._subscribers.get(event.request_id)
        if callback is not None:
            try:
                callback(event)
            except Exception:
                _LOG.exception("request subscriber failed")
                self._subscribers.pop(event.request_id, None)

    def _unexpected(self, error: Exception) -> None:
        _LOG.error("engine thread operation failed", exc_info=error)
        for rid in list(self._subscribers):
            self._deliver(ErrorEvent(rid, "internal engine error"))
            self._subscribers.pop(rid, None)

    def _step(self) -> None:
        events = self._engine.step()
        for event in events:
            self._deliver(event)
        active = {turn.request_id for turn in self._engine._turns.values()}
        for event in events:
            if isinstance(event, ErrorEvent) or event.request_id not in active:
                self._subscribers.pop(event.request_id, None)
        self._observe()

    def _observe(self) -> None:
        """Report the engine's state after anything that may have changed it, not only steps."""
        if self._on_step is not None:
            try:
                self._on_step(self._engine.stats())
            except Exception:
                _LOG.exception("engine observer failed")

    def _run(self) -> None:
        while not self._stopped:
            try:
                self._iteration()
            except Exception as error:
                self._unexpected(error)
        for rid in list(self._subscribers):
            self._deliver(ErrorEvent(rid, "engine thread stopped"))
        self._subscribers.clear()
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item(True)

    def _iteration(self) -> None:
        while not self._stopped:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                return
            item(False)
        if self._stopped:
            return
        if self._engine.has_work():
            self._step()
            return
        timeout = 0.1 if self._engine.stats().sessions else None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            self._engine.expire_sessions()
            self._observe()
            return
        if item is not None:
            item(self._stopped)
