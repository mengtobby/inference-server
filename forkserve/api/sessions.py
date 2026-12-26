"""Persistent session endpoints."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from forkserve.api.bridge import Bridge, invoke, params, stops, tokens
from forkserve.api.completions import EngineFailedError, events, sse, sse_failure, usage
from forkserve.api.detokenize import IncrementalDetokenizer
from forkserve.api.schemas import Fork, SessionCreate, SessionGenerate, Truncate, Turn
from forkserve.engine.types import ErrorEvent, SessionReady

router = APIRouter()
_LOG = logging.getLogger(__name__)


def bridge_for(request: Request, turn: Turn | None) -> Bridge:
    """A bridge that cancels the turn once one of its stop strings appears."""
    bridge = Bridge(request.app.state.owner, request.app.state.metrics)
    if turn is not None and stops(turn):
        bridge.stop_decoder = IncrementalDetokenizer(request.app.state.tokenizer, stops(turn))
    return bridge


@router.post("/v1/sessions")
async def create(request: Request, body: SessionCreate) -> Any:
    """Read the prompt into a new session and, with `generate`, go on to the first turn.

    The reply waits until the session exists, so a failed prompt still gets an error status
    and leaves no session. With `generate` the first token comes from that same step. A
    collected (not streamed) reply names the session only once the turn ends, so if the turn
    fails, the session is deleted too; a stream names it first and keeps it.
    """
    turn = body.generate
    bridge = bridge_for(request, turn)
    prompt = tokens(request.app.state.tokenizer, body.prompt)
    settings = None if turn is None else params(turn)
    _, sid = await bridge.submit(
        lambda engine: engine.create_session(prompt, body.ttl_seconds, params=settings)
    )
    ready = await wait_ready(request, bridge, sid)
    if turn is None or turn.stream:
        return ready if turn is None else await respond(request, bridge, turn, ready)
    try:
        return await respond(request, bridge, turn, ready)
    except BaseException:
        await asyncio.shield(drop(request, sid))
        raise


async def wait_ready(request: Request, bridge: Bridge, sid: str) -> dict[str, Any]:
    """Wait for the session's prompt, deleting the session if that fails or is abandoned."""
    try:
        event = await bridge.next(request)
        if isinstance(event, ErrorEvent):
            raise RuntimeError("session prefill failed")
        if not isinstance(event, SessionReady):
            raise RuntimeError("unexpected session event")
        return {"session_id": sid, "num_tokens": event.num_tokens}
    except BaseException:
        await asyncio.shield(bridge.cancel())
        await asyncio.shield(drop(request, sid))
        raise


async def drop(request: Request, sid: str) -> None:
    """Delete a session this request created but could not hand to its caller.

    Called while another error is on its way out, so a failure here is logged, not raised.
    """
    try:
        await invoke(request.app.state.owner.call(lambda engine: engine.delete_session(sid)))
    except Exception:
        _LOG.warning("could not delete abandoned session %s", sid, exc_info=True)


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
    bridge = bridge_for(request, body)
    append = tokens(request.app.state.tokenizer, body.append)
    await bridge.submit(lambda engine: engine.generate(session_id, append, params(body)))
    return await respond(request, bridge, body)


async def respond(
    request: Request, bridge: Bridge, body: Turn, ready: dict[str, Any] | None = None
) -> Any:
    """Stream or collect one turn. `ready` describes a session created by this request: a
    stream starts with it, and a collected reply carries its session ID."""

    async def output() -> AsyncIterator[str]:
        text = ""
        ids: list[int] = []
        try:
            if body.stream and ready is not None:
                yield sse(ready)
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
                    if ready is not None:
                        chunk["session_id"] = ready["session_id"]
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
