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


def test_keys_seeds_and_usage_only_events():
    """Outputs and seeds are named by position, whatever order the answers arrive in."""
    seeds = []

    def handler(request):
        seeds.append(json.loads(request.content)["seed"])
        events = [
            {"choices": [{"token_ids": [7]}], "usage": None},
            {"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 5}}},
        ]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    async def exercise(reverse):
        client = Client("http://test", "resend", temperature=0.8)
        await client.http.aclose()
        client.http = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        root = await client.create([1, 2])
        children = await client.fork(root, 2)
        for child in reversed(children) if reverse else children:
            await client.generate(child, [], 1)
        await client.generate(children[0], [], 1)
        await client.close()
        return client.measurements

    forward, backward = asyncio.run(exercise(False)), asyncio.run(exercise(True))
    assert forward.outputs == backward.outputs == {"0.0:0": [7], "0.0:1": [7], "0.1:0": [7]}
    assert forward.cached_tokens == 15
    assert seeds[:3] == [seeds[4], seeds[3], seeds[5]]
    assert len(set(seeds)) == 3


def test_start_creates_and_generates_in_one_call(monkeypatch):
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr("bench.client.time", SimpleNamespace(perf_counter=lambda: clock.value))
    bodies = []

    def handler(request):
        bodies.append((request.url.path, json.loads(request.content)))
        clock.value += 0.5
        events = [
            {"session_id": "root", "num_tokens": 3},
            {"token_ids": [7], "finish_reason": None},
            {"token_ids": [8], "finish_reason": "length"},
        ]
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text)

    async def exercise():
        client = Client("http://test", "sessions")
        await client.http.aclose()
        client.http = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        try:
            branch, ids = await client.start([1, 2, 3], 2)
        finally:
            await client.close()
        return client.measurements, branch, ids

    measurements, branch, ids = asyncio.run(exercise())
    assert [path for path, _ in bodies] == ["/v1/sessions"]
    assert bodies[0][1]["prompt"] == [1, 2, 3]
    assert bodies[0][1]["generate"]["max_tokens"] == 2
    assert bodies[0][1]["generate"]["stream"] is True
    assert (branch.session_id, branch.tokens, ids) == ("root", [1, 2, 3, 7, 8], [7, 8])
    assert measurements.ttft == [0.5] and measurements.outputs == {"0:0": [7, 8]}
    assert measurements.prompt_tokens == 3


def test_start_in_resend_mode_is_one_completion():
    paths = []

    def handler(request):
        paths.append(request.url.path)
        event = {"choices": [{"token_ids": [7], "finish_reason": "length"}]}
        return httpx.Response(200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

    async def exercise():
        client = Client("http://test", "resend")
        await client.http.aclose()
        client.http = httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        )
        try:
            return await client.start([1, 2], 1)
        finally:
            await client.close()

    branch, ids = asyncio.run(exercise())
    assert paths == ["/v1/completions"]
    assert (branch.tokens, ids) == ([1, 2, 7], [7])
