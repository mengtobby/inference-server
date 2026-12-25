"""Long generations, measured, with or without fork traffic running beside them.

`streams` requests each generate `stream_tokens` from their own prompt; only these are measured.
Every prompt is read before any stream starts, so the streams only decode. With `fork_load`, a
separate client keeps forking a parent session `branching` ways while they run: each child
appends `tool_tokens`, generates `output_tokens`, and is deleted. Running the same config with
`fork_load` on and off shows what forking costs everyone else.
"""

import asyncio
import random
from typing import Any

from bench.client import Branch, Client
from bench.workloads.common import gather_all, tokens


async def stream(client: Client, branch: Branch, count: int) -> None:
    try:
        await client.generate(branch, [], count)
    finally:
        await client.delete(branch)


async def read_prompts(client: Client, load: Client, prompts: list[list[int]]) -> list[Branch]:
    """Put every prompt in the cache before the streams start. A one-token warm-up on the
    background client does it for sessions and resending alike; the sessions then made from
    the same prompts find them cached."""
    warm = await gather_all([load.start(prompt, 1) for prompt in prompts])
    for branch, _ in warm:
        await load.delete(branch)
    return [await client.create(prompt) for prompt in prompts]


async def child_turn(load: Client, child: Branch, extra: list[int], count: int) -> None:
    try:
        await load.generate(child, extra, count)
    finally:
        await load.delete(child)


async def fork_rounds(
    load: Client, parent: Branch, config: dict[str, Any], rng: random.Random, done: asyncio.Event
) -> int:
    """Fork rounds until the streams finish, at least one. Returns the children generated."""
    children = 0
    while True:
        await asyncio.sleep(0)  # let the streams run even if the server answers at once
        branches = await load.fork(parent, config["branching"])
        extras = [tokens(rng, config["tool_tokens"], config["vocab_size"]) for _ in branches]
        await gather_all(
            [
                child_turn(load, child, extra, config["output_tokens"])
                for child, extra in zip(branches, extras, strict=True)
            ]
        )
        children += len(branches)
        if done.is_set():
            return children


async def run(client: Client, config: dict[str, Any], seed: int) -> int:
    rng = random.Random(seed)
    load = client.sibling()
    try:
        # The parent's prompt is read before the streams start, so only forking overlaps them.
        parent, _ = await load.start(tokens(rng, config["prefix_length"], config["vocab_size"]), 1)
        prompts = [
            tokens(rng, config["prefix_length"], config["vocab_size"])
            for _ in range(config["streams"])
        ]
        branches = await read_prompts(client, load, prompts)
        done = asyncio.Event()
        rounds = None
        if config["fork_load"]:
            rounds = asyncio.ensure_future(fork_rounds(load, parent, config, rng, done))
        try:
            await gather_all([stream(client, b, config["stream_tokens"]) for b in branches])
        finally:
            done.set()
            children = await rounds if rounds is not None else 0
        await load.delete(parent)
        return len(prompts) + children
    finally:
        await load.close()
