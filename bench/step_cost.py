"""Time engine steps as prompt tokens join a batch of decodes, on the real model.

Each measurement starts `decodes` sequences with `context`-token prompts and lets them reach
decoding. It then times `steps` decode-only steps, and then steps in which new `context`-token
prompts, one after another, join `chunk` tokens at a time, for at least one whole prompt. The
difference is what a running generation pays, per step, for that much prompt work. Results go to
a JSON file; the median and the slowest of each set are printed.

    python -m bench.step_cost --output bench/results/cpu-step-cost.json
"""

import argparse
import json
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from bench.environment import environment
from forkserve.engine.core import Engine
from forkserve.engine.factory import build_engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig
from forkserve.model.hub import resolve_model_dir
from forkserve.sched.batch import Batch

VOCAB = 151936


class StepTimer:
    """Record how long each model forward takes and how many tokens it ran."""

    def __init__(self, engine: Engine) -> None:
        self.records: list[tuple[int, int, float]] = []  # sequences, tokens, seconds
        forward: Callable[[Batch], Any] = engine.runner.forward

        def timed(batch: Batch) -> Any:
            start = time.perf_counter()
            result = forward(batch)
            took = time.perf_counter() - start
            self.records.append((len(batch.items), batch.total_tokens, took))
            return result

        engine.runner.forward = timed  # type: ignore[method-assign]


def prompt(rng: random.Random, size: int) -> list[int]:
    return [rng.randrange(VOCAB) for _ in range(size)]


def run_steps(
    engine: Engine, timer: StepTimer, count: int, feed: Callable[[], None] = lambda: None
) -> list[tuple[int, int, float]]:
    timer.records.clear()
    for _ in range(count):
        feed()
        engine.step()
    return timer.records.copy()


def busy(engine: Engine, rid: str) -> bool:
    return any(turn.request_id == rid for turn in engine._turns.values())


def measure(
    engine: Engine, timer: StepTimer, args: argparse.Namespace, chunk: int
) -> dict[str, Any]:
    """One fresh set of decodes, timed alone and then with prompts joining `chunk` at a time."""
    rng = random.Random(chunk)
    scheduler = engine.scheduler
    scheduler.config = replace(scheduler.config, prefill_chunk=max(chunk, 1))
    joined_steps = max(args.steps, -(-args.context // chunk)) if chunk else 0
    budget = args.steps + joined_steps + 8
    rids = [
        engine.submit(prompt(rng, args.context), SamplingParams(max_tokens=budget))
        for _ in range(args.decodes)
    ]
    while any(seq.num_computed < args.context for seq in engine._seqs.values()):
        engine.step()
    engine.step()  # every sequence now decodes one token a step
    alone = run_steps(engine, timer, args.steps)
    joined: list[tuple[int, int, float]] = []
    if chunk:
        joiner = [""]

        def feed() -> None:
            if not busy(engine, joiner[0]):
                joiner[0] = engine.submit(prompt(rng, args.context), SamplingParams(max_tokens=1))

        joined = run_steps(engine, timer, joined_steps, feed)
    for rid in rids:
        engine.cancel(rid)
    while engine.has_work():
        engine.step()
    return {"chunk": chunk, "alone": alone, "joined": joined}


def summary(records: list[tuple[int, int, float]]) -> str:
    times = [r[2] for r in records]
    return f"median {statistics.median(times):.3f} s, slowest {max(times):.3f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decodes", type=int, default=4)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--chunks", default="0,16,32,64,128,256,512")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    chunks = [int(part) for part in args.chunks.split(",")]
    blocks = (args.decodes + 1) * (args.context + max(chunks) * (args.steps + 2)) // 16 + 256
    engine = build_engine(
        resolve_model_dir(local_only=True),
        EngineConfig(num_blocks=blocks, enable_prefix_cache=False, debug=False),
    )
    timer = StepTimer(engine)
    measure(engine, timer, args, 0)  # warm up
    results = [measure(engine, timer, args, chunk) for chunk in chunks]
    for result in results:
        joined = f"; with prompt tokens {summary(result['joined'])}" if result["joined"] else ""
        print(f"chunk {result['chunk']:4d}: decode only {summary(result['alone'])}{joined}")
    output = {"arguments": vars(args) | {"output": str(args.output)}, "results": results}
    output["environment"] = environment("float32")
    args.output.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
