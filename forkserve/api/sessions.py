"""Persistent session endpoints."""

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from forkserve.api.bridge import Bridge, invoke, params, stops, tokens
from forkserve.api.completions import EngineFailedError, events, sse, sse_failure, usage
from forkserve.api.detokenize import IncrementalDetokenizer
from forkserve.api.schemas import Fork, SessionCreate, SessionGenerate, Truncate
from forkserve.engine.types import ErrorEvent, SessionReady

router = APIRouter()


@router.post("/v1/sessions")
async def create(request: Request, body: SessionCreate) -> dict[str, Any]:
    bridge = Bridge(request.app.state.owner, request.app.state.metrics)
    prompt = tokens(request.app.state.tokenizer, body.prompt)
    _, sid = await bridge.submit(lambda engine: engine.create_session(prompt, body.ttl_seconds))
    try:
        event = await bridge.next(request)
        if isinstance(event, ErrorEvent):
            raise RuntimeError("session prefill failed")
        if not isinstance(event, SessionReady):
            raise RuntimeError("unexpected session event")
        return {"session_id": sid, "num_tokens": event.num_tokens}
    except BaseException:
        await asyncio.shield(bridge.cancel())
        await asyncio.shield(
            invoke(request.app.state.owner.call(lambda engine: engine.delete_session(sid)))
        )
        raise


@router.get("/v1/sessions/{session_id}")
async def get_session(request: Request, session_id: str) -> dict[str, Any]:
    return asdict(
        await invoke(request.app.state.owner.call(lambda engine: engine.session_info(session_id)))
    )


@router.delete("/v1/sessions/{session_id}")
async def delete(request: Request, session_id: str) -> dict[str, bool]:
    await invoke(request.app.state.owner.call(lambda engine: engine.delete_session(session_id)))
    return {"deleted": True}


@router.post("/v1/sessions/{session_id}/fork")
async def fork(request: Request, session_id: str, body: Fork) -> dict[str, Any]:
    children = await invoke(
        request.app.state.owner.call(lambda engine: engine.fork(session_id, body.at_token, body.n))
    )
    return {"children": children}


@router.post("/v1/sessions/{session_id}/truncate")
async def truncate(request: Request, session_id: str, body: Truncate) -> dict[str, int]:
    await invoke(
        request.app.state.owner.call(lambda engine: engine.truncate(session_id, body.to_token))
    )
    return {"num_tokens": body.to_token}


@router.post("/v1/sessions/{session_id}/generate")
async def generate(request: Request, session_id: str, body: SessionGenerate) -> Any:
    bridge = Bridge(request.app.state.owner, request.app.state.metrics)
    append = tokens(request.app.state.tokenizer, body.append)
    if stops(body):
        bridge.stop_decoder = IncrementalDetokenizer(request.app.state.tokenizer, stops(body))
    await bridge.submit(lambda engine: engine.generate(session_id, append, params(body)))

    async def output() -> AsyncIterator[str]:
        text = ""
        ids: list[int] = []
        try:
            async for item in events(request, bridge, body, 1, session=True):
                text += item["text"]
                ids.extend(item["token_ids"])
                final = item["finish_reason"] is not None
                chunk = {
                    "text": item["text"],
                    "token_ids": item["token_ids"],
                    "finish_reason": item["finish_reason"],
                }
                if final:
                    chunk["num_tokens"] = item["prompt"] + len(ids)
                    chunk["usage"] = usage(item["prompt"], len(ids), item["cached"])
                if body.stream:
                    yield sse(chunk)
                elif final:
                    chunk.update({"text": text, "token_ids": ids})
                    yield json.dumps(chunk)
            if body.stream:
                yield "data: [DONE]\n\n"
        except EngineFailedError:
            if not body.stream:
                raise
            yield sse_failure()
        finally:
            await asyncio.shield(bridge.cancel())

    if body.stream:
        return StreamingResponse(output(), media_type="text/event-stream")
    async for result in output():
        return json.loads(result)
    raise RuntimeError("generation ended without a response")
