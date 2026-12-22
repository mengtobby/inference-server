"""Exercise completions, validation, metrics, and streaming."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from forkserve.api.completions import EngineFailedError
from forkserve.engine.core import Engine
from forkserve.sched.batch import Batch
from tests.e2e.helpers import client_at

pytest_plugins = ("tests.e2e.helpers",)


def test_completions_and_stream(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        payload = {"prompt": "hello", "max_tokens": 3, "temperature": 0}
        result = client.post("/v1/completions", json=payload)
        assert result.status_code == 200, result.text
        data = result.json()
        assert len(data["choices"][0]["token_ids"]) == 3
        stream = client.post("/v1/completions", json={**payload, "stream": True})
        lines = stream.text.splitlines()
        assert "data: [DONE]" in lines
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        assert "".join(c["choices"][0]["text"] for c in chunks) == data["choices"][0]["text"]
        assert (
            client.post("/v1/completions", json={**payload, "stop": ["a"] * 5}).status_code == 400
        )
        metrics = list(text_string_to_metric_families(client.get("/metrics").text))
        assert any(metric.name == "forkserve_steps" for metric in metrics)
        assert any(metric.name == "forkserve_ttft_seconds" for metric in metrics)
        assert client.post("/debug/check_invariants").status_code == 200

        async def asgi_request() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=client.app), base_url="http://test"
            ) as async_client:
                reply = await async_client.post("/v1/completions", json=payload)
                assert reply.status_code == 200

        asyncio.run(asgi_request())

        # Different prompts, so a token delivered to the wrong request would be noticed.
        prompts = [[i + 5, 2 * i + 7, *range(10, 10 + i % 9)] for i in range(32)]

        def token_ids(prompt: list[int], stream: bool) -> list[int]:
            body = {"prompt": prompt, "max_tokens": 4, "temperature": 0, "stream": stream}
            response = client.post("/v1/completions", json=body)
            if not stream:
                return list(response.json()["choices"][0]["token_ids"])
            frames = [json.loads(x[6:]) for x in response.text.splitlines() if x[:7] == "data: {"]
            return [token for frame in frames for token in frame["choices"][0]["token_ids"]]

        expected = [token_ids(prompt, False) for prompt in prompts]
        assert len({tuple(tokens) for tokens in expected}) > 5
        with ThreadPoolExecutor(max_workers=32) as pool:
            assert list(pool.map(lambda prompt: token_ids(prompt, True), prompts)) == expected


def test_a_failed_step_ends_streams_with_an_error_event(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        session = client.post("/v1/sessions", json={"prompt": [5, 6, 7]}).json()["session_id"]
        body = {"prompt": [5, 6], "max_tokens": 4}
        for path in ("/v1/completions", f"/v1/sessions/{session}/generate"):
            for stream in (True, False):
                fail_next_step(client)
                if stream:
                    text = client.post(path, json={**body, "stream": True}).text
                    assert json.loads(text.split("data: ")[-1])["error"]["type"] == "server_error"
                else:
                    with pytest.raises(EngineFailedError):  # TestClient re-raises; users get 500
                        client.post(path, json=body)
        assert client.post("/v1/completions", json=body).status_code == 200, "the server goes on"


def fail_next_step(client: TestClient) -> None:
    """Make the model crash once, on the engine thread."""

    def arm(engine: Engine) -> None:
        original = engine.runner.forward

        def crash(batch: Batch) -> Any:
            engine.runner.forward = original  # type: ignore[method-assign]
            raise RuntimeError("injected failure")

        engine.runner.forward = crash  # type: ignore[method-assign]

    client.app.state.owner.call(arm).result(timeout=30)  # type: ignore[attr-defined]


def test_metrics_are_current_on_an_idle_server(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        session = client.post("/v1/sessions", json={"prompt": [5, 6, 7]}).json()["session_id"]
        assert "forkserve_sessions 1.0" in client.get("/metrics").text
        assert client.delete(f"/v1/sessions/{session}").status_code == 200
        text = client.get("/metrics").text
        assert "forkserve_sessions 0.0" in text and "forkserve_referenced_blocks 0.0" in text


def test_errors_name_the_bad_field(tiny_checkpoint: Path) -> None:
    with client_at(tiny_checkpoint) as client:
        reply = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": -1})
        assert reply.status_code == 400 and "max_tokens" in reply.json()["error"]["message"]
        for role in ("robot", "tool"):
            chat = {"messages": [{"role": role, "content": "hi"}]}
            assert client.post("/v1/chat/completions", json=chat).status_code == 400
