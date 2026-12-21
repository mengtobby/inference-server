"""Independent single-turn requests."""

import random
from typing import Any

from bench.client import Client
from bench.workloads.common import tokens


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    for _ in range(config["requests"]):
        branch = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
        try:
            await client.generate(branch, [], config["output_tokens"])
        finally:
            await client.delete(branch)
    return config["requests"]
