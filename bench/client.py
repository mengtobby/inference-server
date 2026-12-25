"""HTTP client for token-ID benchmark workloads."""

import json
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Branch:
    """Keep the full history so stateless servers can reproduce a session.

    `key` is the branch's position in the workload ("0.2" is the third fork of the
    first prompt). It does not depend on timing, so outputs and seeds line up across systems.
    """

    tokens: list[int]
    session_id: str | None = None
    pending_latency: float = 0.0
    key: str = ""
    forks: int = 0
    turns: int = 0


@dataclass
class Measurements:
    ttft: list[float] = field(default_factory=list)
    itl: list[float] = field(default_factory=list)
    outputs: dict[str, list[int]] = field(default_factory=dict)
    cached_tokens: int = 0
    prompt_tokens: int = 0


class Client:
    """Drive either sessions or full-prompt completions with the same histories."""

    def __init__(
        self, base_url: str, mode: str, model: str = "forkserve", temperature: float = 0.0
    ) -> None:
        if mode not in ("sessions", "resend"):
            raise ValueError("mode must be sessions or resend")
        self.http = httpx.AsyncClient(base_url=base_url, timeout=120)
        self.base_url = base_url
        self.mode, self.model = mode, model
        self.temperature = temperature
        self.measurements = Measurements()
        self._roots = 0

    def sibling(self) -> "Client":
        """A client for background load on the same server, measured apart from this one."""
        return Client(self.base_url, self.mode, self.model, self.temperature)

    async def close(self) -> None:
        await self.http.aclose()

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def create(self, tokens: list[int]) -> Branch:
        key = str(self._roots)
        self._roots += 1
        if self.mode == "resend":
            return Branch(tokens.copy(), key=key)
        start = time.perf_counter()
        data = await self.request("POST", "/v1/sessions", json={"prompt": tokens})
        return Branch(tokens.copy(), data["session_id"], time.perf_counter() - start, key)

    async def start(self, tokens: list[int], count: int) -> tuple[Branch, list[int]]:
        """Create a branch and generate its first turn; a session server does both in one call."""
        if self.mode == "resend":
            branch = await self.create(tokens)
            return branch, await self.generate(branch, [], count)
        branch = Branch(tokens.copy(), key=str(self._roots))
        self._roots += 1
        output, sampling = self._turn(branch, count)
        self.measurements.prompt_tokens += len(tokens)
        ids, branch.session_id = await self._stream(
            "/v1/sessions", {"prompt": tokens, "generate": sampling}, 0.0
        )
        if branch.session_id is None:
            raise ValueError("server did not report the new session")
        self.measurements.outputs[output] = ids
        branch.tokens.extend(ids)
        return branch, ids

    async def fork(self, parent: Branch, count: int, at: int | None = None) -> list[Branch]:
        point = len(parent.tokens) if at is None else at
        if not 1 <= point <= len(parent.tokens):
            raise ValueError("invalid fork point")
        first = parent.forks
        parent.forks += count
        ids: list[str | None] = [None] * count
        if self.mode == "sessions":
            data = await self.request(
                "POST",
                f"/v1/sessions/{parent.session_id}/fork",
                json={"n": count, "at_token": point},
            )
            ids = data["children"]
        return [
            Branch(parent.tokens[:point], sid, parent.pending_latency, f"{parent.key}.{first + i}")
            for i, sid in enumerate(ids)
        ]

    async def delete(self, branch: Branch) -> None:
        if branch.session_id is not None:
            await self.request("DELETE", f"/v1/sessions/{branch.session_id}")

    def _turn(self, branch: Branch, count: int) -> tuple[str, dict[str, Any]]:
        """Name the branch's next output and choose its sampling settings."""
        output = f"{branch.key}:{branch.turns}"
        branch.turns += 1
        return output, {
            "max_tokens": count,
            "temperature": self.temperature,
            "seed": zlib.crc32(output.encode()),
            "stream": True,
        }

    async def generate(self, branch: Branch, append: list[int], count: int) -> list[int]:
        output, body = self._turn(branch, count)
        if self.mode == "sessions":
            path = f"/v1/sessions/{branch.session_id}/generate"
            body["append"] = append
        else:
            path = "/v1/completions"
            body.update(model=self.model, prompt=branch.tokens + append)
        self.measurements.prompt_tokens += len(branch.tokens) + len(append)
        pending_latency = branch.pending_latency
        branch.pending_latency = 0.0
        ids, _ = await self._stream(path, body, pending_latency)
        self.measurements.outputs[output] = ids
        branch.tokens.extend(append + ids)
        return ids

    async def _stream(
        self, path: str, body: dict[str, Any], pending_latency: float
    ) -> tuple[list[int], str | None]:
        """Read the streamed tokens, and the session ID if the stream starts by creating one."""
        start = time.perf_counter()
        previous: float | None = None
        result: list[int] = []
        session_id: str | None = None
        async with self.http.stream("POST", path, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                event = json.loads(line[5:])
                self._count_cached(event)
                if self.mode == "resend" and not event.get("choices"):
                    continue  # A usage-only event, which OpenAI-style servers may send last.
                if self.mode == "sessions" and "session_id" in event and "token_ids" not in event:
                    session_id = event["session_id"]  # the session this stream just created
                    continue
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
        return result, session_id

    def _count_cached(self, event: dict[str, Any]) -> None:
        details = (event.get("usage") or {}).get("prompt_tokens_details") or {}
        self.measurements.cached_tokens += details.get("cached_tokens") or 0
