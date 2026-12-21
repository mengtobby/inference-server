"""Best-of-N rollouts share each prompt."""

import random
from typing import Any

from bench.client import Client
from bench.workloads.common import tokens


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    for _ in range(config["requests"]):
        root = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
        try:
            children = await client.fork(root, config["samples"])
            try:
                for child in children:
                    await client.generate(child, [], config["output_tokens"])
            finally:
                for child in children:
                    await client.delete(child)
        finally:
            await client.delete(root)
    return config["requests"] * config["samples"]
