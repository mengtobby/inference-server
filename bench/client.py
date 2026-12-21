"""HTTP client for token-ID benchmark workloads."""

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Branch:
    """Keep the full history so stateless servers can reproduce a session."""

    tokens: list[int]
    session_id: str | None = None
    pending_latency: float = 0.0


@dataclass
class Measurements:
    ttft: list[float] = field(default_factory=list)
    itl: list[float] = field(default_factory=list)
    outputs: list[list[int]] = field(default_factory=list)
    cached_tokens: int = 0
    prompt_tokens: int = 0


class Client:
    """Drive either sessions or full-prompt completions with the same histories."""

    def __init__(self, base_url: str, mode: str, model: str = "forkserve") -> None:
        if mode not in ("sessions", "resend"):
            raise ValueError("mode must be sessions or resend")
        self.http = httpx.AsyncClient(base_url=base_url, timeout=120)
        self.mode, self.model = mode, model
        self.measurements = Measurements()

    async def close(self) -> None:
        await self.http.aclose()

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def create(self, tokens: list[int]) -> Branch:
        if self.mode == "resend":
            return Branch(tokens.copy())
        start = time.perf_counter()
        data = await self.request("POST", "/v1/sessions", json={"prompt": tokens})
        return Branch(tokens.copy(), data["session_id"], time.perf_counter() - start)

    async def fork(self, parent: Branch, count: int, at: int | None = None) -> list[Branch]:
        point = len(parent.tokens) if at is None else at
        if not 1 <= point <= len(parent.tokens):
            raise ValueError("invalid fork point")
        ids: list[str | None] = [None] * count
        if self.mode == "sessions":
            data = await self.request(
                "POST",
                f"/v1/sessions/{parent.session_id}/fork",
                json={"n": count, "at_token": point},
            )
            ids = data["children"]
        return [Branch(parent.tokens[:point], sid, parent.pending_latency) for sid in ids]

    async def delete(self, branch: Branch) -> None:
        if branch.session_id is not None:
            await self.request("DELETE", f"/v1/sessions/{branch.session_id}")

    async def generate(self, branch: Branch, append: list[int], count: int) -> list[int]:
        body: dict[str, Any] = {"max_tokens": count, "temperature": 0, "stream": True}
        if self.mode == "sessions":
            path = f"/v1/sessions/{branch.session_id}/generate"
            body["append"] = append
        else:
            path = "/v1/completions"
            body.update(model=self.model, prompt=branch.tokens + append)
        self.measurements.prompt_tokens += len(branch.tokens) + len(append)
        pending_latency = branch.pending_latency
        branch.pending_latency = 0.0
        index = len(self.measurements.outputs)
        self.measurements.outputs.append([])
        ids = await self._stream(path, body, pending_latency)
        self.measurements.outputs[index] = ids
        branch.tokens.extend(append + ids)
        return ids

    async def _stream(self, path: str, body: dict[str, Any], pending_latency: float) -> list[int]:
        start = time.perf_counter()
        previous: float | None = None
        result: list[int] = []
        async with self.http.stream("POST", path, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                event = json.loads(line[5:])
                chunk = event if self.mode == "sessions" else event["choices"][0]
                ids = chunk.get("token_ids")
                if ids is None:
                    raise ValueError("server must return token_ids in streaming choices")
                now = time.perf_counter()
                for token in ids:
                    if previous is None:
                        self.measurements.ttft.append(now - start + pending_latency)
                    else:
                        self.measurements.itl.append(now - previous)
                    previous = now
                    result.append(token)
                usage = event.get("usage", {})
                self.measurements.cached_tokens += usage.get("prompt_tokens_details", {}).get(
                    "cached_tokens", 0
                )
        return result
