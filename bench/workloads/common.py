"""Shared deterministic token generation and bounded asynchronous execution."""

import asyncio
import random
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def tokens(rng: random.Random, size: int, vocab: int) -> list[int]:
    """Generate IDs in the configured model vocabulary."""
    if size < 0 or vocab < 2:
        raise ValueError("size must be nonnegative and vocab must be at least two")
    return [rng.randrange(vocab) for _ in range(size)]


async def gather_all(calls: Sequence[Awaitable[T]]) -> list[T]:
    """Wait for every operation before propagating an error, so cleanup is safe."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return list(results)  # type: ignore[return-value]


async def limited(semaphore: asyncio.Semaphore, call: Callable[[], Awaitable[T]]) -> T:
    """Limit active operations without creating unawaited coroutine objects."""
    async with semaphore:
        return await call()
