"""Pruned branching search with reproducible random scores."""

import random
from typing import Any

from bench.client import Branch, Client
from bench.workloads.common import tokens


async def run_tree(client: Client, config: dict[str, Any], rng: random.Random) -> int:
    root = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
    live: list[Branch] = [root]
    nodes = 0
    try:
        await client.generate(root, [], config["output_tokens"])
        nodes += 1
        for _ in range(config["depth"]):
            children: list[Branch] = []
            for parent in live:
                at = len(parent.tokens) - config.get("fork_offset", 0)
                children.extend(await client.fork(parent, config["branching"], at))
            for parent in live:
                await client.delete(parent)
            live = children
            for i, child in enumerate(live):
                await client.generate(child, [i % config["branching"]], config["output_tokens"])
                nodes += 1
            ranked = sorted(range(len(live)), key=lambda _: rng.random(), reverse=True)
            selected = set(ranked[: config["keep"]])
            survivors = []
            for i, child in enumerate(live):
                if i in selected:
                    survivors.append(child)
                else:
                    await client.delete(child)
            live = survivors
    finally:
        for branch in live:
            await client.delete(branch)
    return nodes


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    total = 0
    for _ in range(config["trees"]):
        total += await run_tree(client, config, rng)
    return total
