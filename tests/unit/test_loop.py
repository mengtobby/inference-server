import threading

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.engine.errors import InvalidRequestError
from forkserve.engine.factory import build_engine
from forkserve.engine.loop import EngineThread
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, ErrorEvent, TokenEvent


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.set_num_threads(1)
    return make_tiny_hf_checkpoint(tmp_path_factory.mktemp("thread"), 17)


def test_owner_thread_n_choices_and_errors(checkpoint):
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32))
    owner_ids = []
    events = []
    done = threading.Event()
    stats = []
    thread = EngineThread(engine, lambda s: stats.append((threading.get_ident(), s)))
    thread.start()
    try:

        def submit(e):
            owner_ids.append(threading.get_ident())
            return e.submit([1, 4, 7], SamplingParams(max_tokens=2), n=3)

        def receive(event):
            owner_ids.append(threading.get_ident())
            events.append(event)
            if len([e for e in events if isinstance(e, TokenEvent) and e.finish_reason]) == 3:
                done.set()

        rid = thread.submit(submit, receive).result(timeout=10)
        assert done.wait(10)
        assert all(event.request_id == rid for event in events)
        assert {e.index for e in events if isinstance(e, TokenEvent) and e.finish_reason} == {
            0,
            1,
            2,
        }
        assert len(set(owner_ids + [ident for ident, _ in stats])) == 1
        assert owner_ids[0] != threading.get_ident()
        with pytest.raises(InvalidRequestError):
            thread.call(lambda e: e.submit([], SamplingParams())).result(timeout=10)
        with pytest.raises(ZeroDivisionError):
            thread.call(lambda e: 1 / 0).result(timeout=10)
        assert thread.call(lambda e: e.stats().steps).result(timeout=10) > 0
    finally:
        thread.stop()
    thread.stop()
    with pytest.raises(RuntimeError):
        thread.call(lambda e: None).result(timeout=1)


def test_stop_fails_queued_and_subscriber(checkpoint):
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32))
    thread = EngineThread(engine)
    received = []
    entered, release = threading.Event(), threading.Event()
    thread.start()
    try:

        def block(e):
            entered.set()
            release.wait(10)

        thread.call(block)
        assert entered.wait(10)
        future = thread.submit(lambda e: e.submit([1], SamplingParams()), received.append)
        stopper = threading.Thread(target=thread.stop)
        stopper.start()
        release.set()
        stopper.join(10)
        with pytest.raises(RuntimeError):
            future.result(timeout=1)
        assert not received
    finally:
        release.set()
        thread.stop()


def test_unexpected_step_failure_notifies_and_recovers(checkpoint):
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32))
    thread = EngineThread(engine)
    finished = threading.Event()
    events = []
    thread.start()
    try:

        def submit(e):
            rid = e.submit([1, 4], SamplingParams(max_tokens=2))
            original = e.step

            def fail_once():
                e.step = original
                raise RuntimeError("failure")

            e.step = fail_once
            return rid

        def callback(event):
            events.append(event)
            finished.set()

        thread.submit(submit, callback).result(timeout=10)
        assert finished.wait(10)
        assert isinstance(events[0], ErrorEvent)
        assert thread.call(lambda e: 42).result(timeout=10) == 42
    finally:
        thread.stop()


def test_cancel_and_subscriber_failure(checkpoint):
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32))
    thread = EngineThread(engine)
    cancelled, other = [], []
    finished = threading.Event()
    thread.start()
    try:

        def submit_cancel(e):
            rid = e.submit([1, 4], SamplingParams(max_tokens=3), n=3)
            e.cancel(rid)
            return rid

        rid = thread.submit(submit_cancel, cancelled.append).result(timeout=10)
        thread.call(lambda e: None).result(timeout=10)
        assert len(cancelled) == 3
        assert all(e.request_id == rid and e.finish_reason == "cancelled" for e in cancelled)

        def broken(event):
            raise ValueError("subscriber failure")

        thread.submit(lambda e: e.submit([1], SamplingParams(max_tokens=2)), broken).result(10)

        def receive(event):
            other.append(event)
            if isinstance(event, TokenEvent) and event.finish_reason:
                finished.set()

        thread.submit(lambda e: e.submit([2], SamplingParams(max_tokens=1)), receive).result(10)
        assert finished.wait(10)
        assert len(other) == 1
    finally:
        thread.stop()
