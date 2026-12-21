"""Independent single-turn requests."""

import asyncio
import random
from typing import Any

from bench.client import Client
from bench.workloads.common import gather_all, tokens


async def request(client: Client, prompt: list[int], count: int, limit: asyncio.Semaphore) -> None:
    async with limit:
        branch = await client.create(prompt)
        try:
            await client.generate(branch, [], count)
        finally:
            await client.delete(branch)


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    limit = asyncio.Semaphore(config.get("concurrency", 64))
    prompts = [
        tokens(rng, config["prefix_length"], config["vocab_size"])
        for _ in range(config["requests"])
    ]
    await gather_all(
        [request(client, prompt, config["output_tokens"], limit) for prompt in prompts]
    )
    return len(prompts)
