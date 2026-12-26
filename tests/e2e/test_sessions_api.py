"""Exercise session persistence, forking, and validation."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from forkserve.api.completions import EngineFailedError
from forkserve.engine.core import Engine
from forkserve.engine.sequence import SamplingParams
from forkserve.sched.batch import Batch
from tests.e2e.helpers import client_at

pytest_plugins = ("tests.e2e.helpers",)


def test_session_lifecycle(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        made = client.post("/v1/sessions", json={"prompt": "hello"})
        assert made.status_code == 200, made.text
        sid = made.json()["session_id"]
        turn = client.post(f"/v1/sessions/{sid}/generate", json={"max_tokens": 3})
        assert turn.status_code == 200, turn.text
        assert len(turn.json()["token_ids"]) == 3
        baseline = client.post(
            "/v1/completions", json={"prompt": "hello", "max_tokens": 6, "temperature": 0}
        ).json()
        baseline_ids = baseline["choices"][0]["token_ids"]
        tokenizer = client.app.state.tokenizer
        stop = tokenizer.decode(baseline_ids[:2])
        stopped = client.post("/v1/sessions", json={"prompt": "hello"}).json()["session_id"]
        stopped_turn = client.post(
            f"/v1/sessions/{stopped}/generate", json={"max_tokens": 6, "stop": stop}
        ).json()
        assert stopped_turn["finish_reason"] == "stop"
        assert len(stopped_turn["token_ids"]) == 2
        assert client.get(f"/v1/sessions/{stopped}").json()["length"] == stopped_turn["num_tokens"]
        children = client.post(f"/v1/sessions/{sid}/fork", json={"n": 2}).json()["children"]
        results = [
            client.post(f"/v1/sessions/{child}/generate", json={"max_tokens": 2}).json()
            for child in children
        ]
        assert results[0]["token_ids"] == results[1]["token_ids"]
        streaming = client.post(
            f"/v1/sessions/{children[0]}/generate", json={"max_tokens": 2, "stream": True}
        )
        assert "data: [DONE]" in streaming.text
        assert '"usage"' in streaming.text
        assert (
            client.post(f"/v1/sessions/{children[0]}/truncate", json={"to_token": 1}).json()[
                "num_tokens"
            ]
            == 1
        )
        full_prompt = tokenizer.encode("hello") + turn.json()["token_ids"]
        full = client.post(
            "/v1/completions", json={"prompt": full_prompt, "max_tokens": 2, "temperature": 0}
        ).json()
        assert results[0]["token_ids"] == full["choices"][0]["token_ids"]
        owner = client.app.state.owner
        rid = owner.call(
            lambda engine: engine.generate(sid, [], SamplingParams(max_tokens=100))
        ).result(timeout=10)
        try:
            conflict = client.post(f"/v1/sessions/{sid}/truncate", json={"to_token": 1})
            assert conflict.status_code == 409
            assert "error" in conflict.json()
        finally:
            owner.cancel(rid).result(timeout=10)
        assert (
            client.post(f"/v1/sessions/{sid}/generate", json={"ignore_eos": True}).status_code
            == 400
        )
        assert client.post(f"/v1/sessions/{sid}/truncate", json={"to_token": 0}).status_code == 400
        assert client.delete(f"/v1/sessions/{sid}").status_code == 200
        assert client.get(f"/v1/sessions/{sid}").status_code == 404
        owner = client.app.state.owner

        def limit_sessions(engine: object) -> None:
            engine.config = replace(engine.config, max_sessions=1)

        owner.call(limit_sessions).result(timeout=10)
        rejected = client.post("/v1/sessions", json={"prompt": "hello"})
        assert rejected.status_code == 503
        assert "error" in rejected.json()


def stream_events(text: str) -> list[dict[str, object]]:
    lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


def test_creating_a_session_can_also_generate(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        sid = client.post("/v1/sessions", json={"prompt": "hello"}).json()["session_id"]
        expected = client.post(f"/v1/sessions/{sid}/generate", json={"max_tokens": 3}).json()

        made = client.post("/v1/sessions", json={"prompt": "hello", "generate": {"max_tokens": 3}})
        assert made.status_code == 200, made.text
        result = made.json()
        assert result["token_ids"] == expected["token_ids"]
        assert result["num_tokens"] == expected["num_tokens"]
        assert result["finish_reason"] == "length"
        info = client.get(f"/v1/sessions/{result['session_id']}").json()
        assert info["length"] == expected["num_tokens"]

        streamed = client.post(
            "/v1/sessions",
            json={"prompt": "hello", "generate": {"max_tokens": 3, "stream": True}},
        )
        assert streamed.status_code == 200, streamed.text
        events = stream_events(streamed.text)
        prompt = len(client.app.state.tokenizer.encode("hello"))
        assert set(events[0]) == {"session_id", "num_tokens"}
        assert events[0]["num_tokens"] == prompt
        ids = [token for event in events[1:] for token in event["token_ids"]]
        assert ids == expected["token_ids"]
        assert events[-1]["num_tokens"] == expected["num_tokens"]
        assert client.get(f"/v1/sessions/{events[0]['session_id']}").status_code == 200


def test_a_rejected_create_and_generate_leaves_no_session(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        for settings in ({"max_tokens": 0}, {"ignore_eos": True}, {"append": "x"}, {"n": 2}):
            response = client.post("/v1/sessions", json={"prompt": "hello", "generate": settings})
            assert response.status_code == 400, settings
        too_long = client.post(
            "/v1/sessions", json={"prompt": "hello", "generate": {"max_tokens": 131072}}
        )
        assert too_long.status_code == 400
        stats = client.app.state.owner.call(lambda engine: engine.stats()).result(timeout=10)
        assert stats.sessions == 0


def fail_second_step(client: TestClient) -> None:
    """Let one model step run, then make the next one crash, on the engine thread."""

    def arm(engine: Engine) -> None:
        original = engine.runner.forward
        steps = 0

        def crash_later(batch: Batch) -> Any:
            nonlocal steps
            steps += 1
            if steps == 1:
                return original(batch)
            engine.runner.forward = original  # type: ignore[method-assign]
            raise RuntimeError("injected failure")

        engine.runner.forward = crash_later  # type: ignore[method-assign]

    client.app.state.owner.call(arm).result(timeout=30)  # type: ignore[attr-defined]


def test_a_create_and_generate_that_fails_after_ready_leaves_no_session(
    tiny_checkpoint: Path,
) -> None:
    with client_at(tiny_checkpoint) as client:
        fail_second_step(client)
        with pytest.raises(EngineFailedError):  # TestClient re-raises; users get 500
            client.post("/v1/sessions", json={"prompt": "hello", "generate": {"max_tokens": 4}})
        stats = client.app.state.owner.call(lambda engine: engine.stats()).result(timeout=10)
        assert stats.sessions == 0, "the caller never learned this session's id"
