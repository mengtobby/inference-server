"""Multi-turn agents with a shared prefix and synthetic tool results."""

import asyncio
import random
from typing import Any

from bench.client import Branch, Client
from bench.workloads.common import gather_all, limited, tokens


async def run_agent(
    client: Client,
    agent: Branch,
    config: dict[str, Any],
    rng: random.Random,
    limit: asyncio.Semaphore,
) -> None:
    """Alternate model calls and tool calls, independently of the other agents."""
    low, high = wait_range(config)
    for step in range(config["steps"]):
        extra = tokens(rng, config["tool_tokens"] if step else 1, config["vocab_size"])
        if step:
            await asyncio.sleep(rng.uniform(low, high))
        await limited(
            limit, lambda extra=extra: client.generate(agent, extra, config["output_tokens"])
        )


def wait_range(config: dict[str, Any]) -> tuple[float, float]:
    """Read `tool_wait`, which is a fixed number of seconds or a [low, high] pair."""
    wait = config.get("tool_wait", 0)
    low, high = wait if isinstance(wait, list) else (wait, wait)
    return low, high


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    limit = asyncio.Semaphore(config.get("concurrency", 64))
    root = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
    try:
        agents = await client.fork(root, config["agents"])
        try:
            await gather_all(
                [
                    run_agent(client, agent, config, random.Random(rng.getrandbits(64)), limit)
                    for agent in agents
                ]
            )
        finally:
            for agent in agents:
                await client.delete(agent)
    finally:
        await client.delete(root)
    return config["agents"] * config["steps"]
