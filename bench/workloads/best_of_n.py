"""Best-of-N rollouts share each prompt."""

import asyncio
import random
from typing import Any

from bench.client import Client
from bench.workloads.common import gather_all, limited, tokens


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    limit = asyncio.Semaphore(config.get("concurrency", 64))
    for _ in range(config["requests"]):
        root = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
        try:
            children = await client.fork(root, config["samples"])
            try:
                await gather_all(
                    [
                        limited(
                            limit,
                            lambda child=child: client.generate(child, [], config["output_tokens"]),
                        )
                        for child in children
                    ]
                )
            finally:
                for child in children:
                    await client.delete(child)
        finally:
            await client.delete(root)
    return config["requests"] * config["samples"]
