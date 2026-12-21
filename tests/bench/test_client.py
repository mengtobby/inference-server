"""Check client latency accounting with a deterministic fake HTTP transport."""

import asyncio
import json
from types import SimpleNamespace

import httpx

from bench.client import Client


def test_session_create_latency_is_inherited_and_charged_once(monkeypatch):
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr("bench.client.time", SimpleNamespace(perf_counter=lambda: clock.value))

    def handler(request):
        if request.url.path == "/v1/sessions":
            clock.value += 2.0
            return httpx.Response(200, json={"session_id": "root"})
        if request.url.path.endswith("/fork"):
            return httpx.Response(200, json={"children": ["child", "sibling"]})
        if request.url.path.endswith("/generate"):
            clock.value += 0.25
            event = {"token_ids": [7], "finish_reason": "length"}
            return httpx.Response(200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
        raise ValueError(f"unexpected request: {request.url}")

    async def exercise():
        client = Client("http://test", "sessions")
        await client.http.aclose()
        client.http = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        try:
            root = await client.create([1, 2, 3])
            child, sibling = await client.fork(root, 2)
            await client.generate(child, [4], 1)
            await client.generate(child, [], 1)
            await client.generate(sibling, [], 1)
            assert client.measurements.ttft == [2.25, 0.25, 2.25]
            assert client.measurements.prompt_tokens == 4 + 5 + 3
            grandchild = (await client.fork(child, 1))[0]
            assert grandchild.pending_latency == 0
        finally:
            await client.close()

    asyncio.run(exercise())
