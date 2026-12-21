"""Pruned branching search with reproducible random scores."""

import asyncio
import random
from typing import Any

from bench.client import Branch, Client
from bench.workloads.common import gather_all, limited, tokens


async def run_tree(
    client: Client, config: dict[str, Any], rng: random.Random, limit: asyncio.Semaphore
) -> int:
    root = await client.create(tokens(rng, config["prefix_length"], config["vocab_size"]))
    live: list[Branch] = [root]
    owned = [root]
    nodes = 0
    try:
        await limited(limit, lambda: client.generate(root, [], config["output_tokens"]))
        nodes += 1
        for _ in range(config["depth"]):
            children: list[Branch] = []
            for parent in live:
                at = len(parent.tokens) - config.get("fork_offset", 0)
                siblings = await client.fork(parent, config["branching"], at)
                children.extend(siblings)
                owned.extend(siblings)
            for parent in live:
                await client.delete(parent)
                owned = [branch for branch in owned if branch is not parent]
            live = children
            await gather_all(
                [
                    limited(
                        limit,
                        lambda child=child, i=i: client.generate(
                            child, [i % config["branching"]], config["output_tokens"]
                        ),
                    )
                    for i, child in enumerate(live)
                ]
            )
            nodes += len(live)
            ranked = sorted(range(len(live)), key=lambda _: rng.random(), reverse=True)
            selected = set(ranked[: config["keep"]])
            survivors = []
            for i, child in enumerate(live):
                if i in selected:
                    survivors.append(child)
                else:
                    await client.delete(child)
                    owned = [branch for branch in owned if branch is not child]
            live = survivors
    finally:
        for branch in owned:
            await client.delete(branch)
    return nodes


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    seeds = [rng.getrandbits(64) for _ in range(config["trees"])]
    limit = asyncio.Semaphore(config.get("concurrency", 64))
    counts = await gather_all(
        [run_tree(client, config, random.Random(tree_seed), limit) for tree_seed in seeds]
    )
    return sum(counts)
