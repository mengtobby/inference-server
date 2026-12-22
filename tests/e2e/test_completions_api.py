"""Exercise completions, validation, metrics, and streaming."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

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

        def stream_text(_: int) -> str:
            response = client.post("/v1/completions", json={**payload, "stream": True})
            chunks = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: {")
            ]
            return "".join(chunk["choices"][0]["text"] for chunk in chunks)

        with ThreadPoolExecutor(max_workers=32) as pool:
            assert all(
                value == data["choices"][0]["text"] for value in pool.map(stream_text, range(32))
            )
