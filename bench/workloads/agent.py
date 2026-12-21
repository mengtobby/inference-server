"""Multi-turn agents with a shared prefix and synthetic tool results."""

import asyncio
import random
from typing import Any

from bench.client import Client
from bench.workloads.common import tokens


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    prefix = tokens(rng, config["prefix_length"], config["vocab_size"])
    root = await client.create(prefix)
    try:
        agents = await client.fork(root, config["agents"])
        try:
            for step in range(config["steps"]):
                extras = [
                    tokens(rng, config["tool_tokens"] if step else 1, config["vocab_size"])
                    for _ in agents
                ]
                await asyncio.gather(
                    *(
                        client.generate(agent, extra, config["output_tokens"])
                        for agent, extra in zip(agents, extras, strict=True)
                    )
                )
                await asyncio.sleep(config.get("tool_wait", 0))
        finally:
            for agent in agents:
                await client.delete(agent)
    finally:
        await client.delete(root)
    return config["agents"] * config["steps"]
