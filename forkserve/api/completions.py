"""OpenAI completion and chat endpoints."""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from forkserve.api.bridge import Bridge, params, stops, tokens
from forkserve.api.detokenize import IncrementalDetokenizer
from forkserve.api.schemas import Chat, Completion, Sampling
from forkserve.engine.types import ErrorEvent, FinishedEvent, TokenEvent
from forkserve.model.tokenizer import format_chat

router = APIRouter()
_LOG = logging.getLogger(__name__)


def usage(prompt: int, output: int, cached: int) -> dict[str, Any]:
    """Report token counts in the OpenAI usage format."""
    return {
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "total_tokens": prompt + output,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def sse(value: object) -> str:
    """Encode one server-sent event."""
    # Plain ASCII: some clients treat characters like U+2028 as the end of the line.
    return "data: " + json.dumps(value) + "\n\n"


class EngineFailedError(Exception):
    """The engine dropped this request because of an internal failure."""


def sse_failure() -> str:
    """The last event of a stream that broke. The 200 status is already sent by then."""
    _LOG.error("a streaming request failed inside the engine")
    return sse({"error": {"message": "Internal server error", "type": "server_error"}})


async def events(
    request: Request, bridge: Bridge, body: Sampling, count: int, session: bool = False
) -> AsyncIterator[dict[str, Any]]:
    """Decode choices while retaining token IDs and finishing each choice once."""
    decoders = [
        IncrementalDetokenizer(request.app.state.tokenizer, stops(body)) for _ in range(count)
    ]
    done: set[int] = set()
    while len(done) < count:
        event = await bridge.next(request, monitor_disconnect=not body.stream)
        if isinstance(event, ErrorEvent):
            raise EngineFailedError("engine request failed")
        if isinstance(event, (TokenEvent, FinishedEvent)):
            index = event.index
            if index in done:
                continue
            decoder = decoders[index]
            text = (
                decoder.push(event.token)
                if isinstance(event, TokenEvent) and event.token not in request.app.state.stop_ids
                else ""
            )
            reason = event.finish_reason
            if decoder.stopped:
                reason = "stop"
                if session:
                    await bridge.cancel()
            if reason:
                text += decoder.finish()
                done.add(index)
            yield {
                "index": index,
                "text": text,
                "token_ids": [event.token] if isinstance(event, TokenEvent) else [],
                "finish_reason": reason,
                "prompt": event.num_prompt_tokens if isinstance(event, TokenEvent) else 0,
                "cached": event.num_cached_tokens if isinstance(event, TokenEvent) else 0,
            }


def stream_choice(item: dict[str, Any], chat: bool) -> dict[str, Any]:
    """Shape one incremental choice for the chosen OpenAI endpoint."""
    choice = {
        "index": item["index"],
        "finish_reason": item["finish_reason"],
        "token_ids": item["token_ids"],
    }
    if chat:
        choice["delta"] = {"content": item["text"], "role": "assistant"}
    else:
        choice.update({"text": item["text"], "logprobs": None})
    return choice


def full_choices(
    outputs: list[str], ids: list[list[int]], reasons: list[str | None], chat: bool
) -> list[dict[str, Any]]:
    """Shape completed choices while preserving the generated token IDs."""
    choices: list[dict[str, Any]] = []
    for i, text in enumerate(outputs):
        choice: dict[str, Any] = {"index": i, "finish_reason": reasons[i], "token_ids": ids[i]}
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice.update({"text": text, "logprobs": None})
        choices.append(choice)
    return choices


async def generate(
    request: Request,
    body: Sampling,
    bridge: Bridge,
    prompt: list[int],
    n: int,
    chat: bool,
    identity: str,
    created: int,
    kind: str,
) -> AsyncIterator[str]:
    outputs = ["" for _ in range(n)]
    ids: list[list[int]] = [[] for _ in range(n)]
    reasons: list[str | None] = [None] * n
    cached = 0
    try:
        async for item in events(request, bridge, body, n):
            index = item["index"]
            outputs[index] += item["text"]
            ids[index].extend(item["token_ids"])
            reasons[index] = item["finish_reason"]
            cached = item["cached"]
            if body.stream:
                choice = stream_choice(item, chat)
                yield sse(
                    {
                        "id": identity,
                        "object": kind + (".chunk" if chat else ""),
                        "created": created,
                        "model": request.app.state.model_name,
                        "choices": [choice],
                    }
                )
        if body.stream:
            yield "data: [DONE]\n\n"
        else:
            choices = full_choices(outputs, ids, reasons, chat)
            yield json.dumps(
                {
                    "id": identity,
                    "object": kind,
                    "created": created,
                    "model": request.app.state.model_name,
                    "choices": choices,
                    "usage": usage(len(prompt), sum(map(len, ids)), cached),
                }
            )
    except EngineFailedError:
        if not body.stream:
            raise
        yield sse_failure()
    finally:
        await asyncio.shield(bridge.cancel())


async def response(request: Request, body: Sampling, prompt: list[int], n: int, chat: bool) -> Any:
    bridge = Bridge(request.app.state.owner, request.app.state.metrics)
    await bridge.submit(lambda engine: engine.submit(prompt, params(body), n))
    identity, created = "cmpl-" + uuid.uuid4().hex, int(time.time())
    kind = "chat.completion" if chat else "text_completion"

    output = generate(request, body, bridge, prompt, n, chat, identity, created, kind)
    if body.stream:
        return StreamingResponse(output, media_type="text/event-stream")
    async for result in output:
        return json.loads(result)
    raise RuntimeError("completion ended without a response")


@router.post("/v1/completions")
async def complete(request: Request, body: Completion) -> Any:
    return await response(
        request, body, tokens(request.app.state.tokenizer, body.prompt), body.n, False
    )


@router.post("/v1/chat/completions")
async def chat_completion(request: Request, body: Chat) -> Any:
    prompt = format_chat([(message.role, message.content) for message in body.messages])
    return await response(request, body, tokens(request.app.state.tokenizer, prompt), body.n, True)
