"""Run reproducible HTTP workloads against local or existing servers."""

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import httpx

from bench.client import Client
from bench.environment import environment
from bench.workloads import agent, best_of_n, chat, fork_load, tree

SYSTEMS = ("forkserve", "forkserve-nofork", "forkserve-noprefix")
LOG_TAIL = 2000
SCHEDULER_FLAGS = {
    "max_batch_tokens": "--max-batch-tokens",
    "prefill_chunk": "--prefill-chunk",
    "prefill_budget_while_decoding": "--prefill-budget-while-decoding",
}
WORKLOADS = {
    "chat": chat.run,
    "agent": agent.run,
    "tree": tree.run,
    "best_of_n": best_of_n.run,
    "fork_load": fork_load.run,
}


def percentile(values: list[float], percent: float) -> float | None:
    """Interpolate between adjacent observations; empty samples have no percentile."""
    if not 0 <= percent <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def metrics(text: str) -> dict[str, float]:
    result = {}
    for line in text.splitlines():
        if line.startswith("forkserve_") and "{" not in line:
            parts = line.split()
            if len(parts) == 2:
                result[parts[0]] = float(parts[1])
    return result


def port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def wait_ready(url: str, process: subprocess.Popen[Any], log: Path) -> None:
    async with httpx.AsyncClient(timeout=1) as client:
        for _ in range(600):
            if process.poll() is not None:
                tail = log.read_text(encoding="utf-8", errors="replace")[-LOG_TAIL:]
                raise RuntimeError(f"server exited with status {process.returncode}:\n{tail}")
            try:
                response = await client.get(url + "/healthz")
                if response.status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.1)
    raise TimeoutError("server did not become ready")


async def scrape(client: Client) -> dict[str, float]:
    response = await client.http.get("/metrics")
    if response.status_code == 404:
        return {}
    response.raise_for_status()
    return metrics(response.text)


async def measure(url: str, system: str, config: dict[str, Any], repeat: int) -> dict[str, Any]:
    client = Client(
        url,
        "sessions" if system == "forkserve" else "resend",
        config.get("model", "forkserve"),
        config.get("temperature", 0.0),
    )
    try:
        before = await scrape(client)
        start = time.perf_counter()
        seed = config.get("seed", 0) + repeat
        nodes = await WORKLOADS[config["workload"]](client, config, seed)
        wall = time.perf_counter() - start
        after = await scrape(client)
        counters = {key: after[key] - before.get(key, 0) for key in after if key.endswith("_total")}
        m = client.measurements
        computed = counters.get("forkserve_computed_prefill_tokens_total")
        cached = counters.get("forkserve_cached_prompt_tokens_total")
        output = sum(map(len, m.outputs.values()))
        return {
            "system": system,
            "repeat": repeat,
            "seed": seed,
            "wall_seconds": wall,
            "nodes": nodes,
            "output_tokens": output,
            "output_tokens_per_second": output / wall,
            "tree_nodes_per_minute": nodes * 60 / wall if config["workload"] == "tree" else None,
            "ttft_p50": percentile(m.ttft, 50),
            "ttft_p99": percentile(m.ttft, 99),
            "itl_p50": percentile(m.itl, 50),
            "itl_p99": percentile(m.itl, 99),
            "cached_tokens": cached,
            "cache_hit_rate": (
                1 - computed / m.prompt_tokens if computed is not None and m.prompt_tokens else None
            ),
            "prompt_tokens": m.prompt_tokens,
            "prefill_tokens": computed,
            "counters": counters,
            "peak_referenced_blocks": after.get("forkserve_peak_referenced_blocks"),
            "generated_tokens": dict(sorted(m.outputs.items())),
        }
    finally:
        await client.close()


@contextmanager
def server(
    config: dict[str, Any], system: str, log: Path
) -> Iterator[tuple[str, subprocess.Popen[Any]]]:
    """Stop every process this context starts, including after startup failures."""
    chosen_port = port()
    url = f"http://127.0.0.1:{chosen_port}"
    command = server_command(config, system, chosen_port)
    with log.open("wb") as errors:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors)
    try:
        yield url, process
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def server_command(config: dict[str, Any], system: str, chosen_port: int) -> list[str]:
    """The command that starts one local system with the config's settings."""
    command = [
        sys.executable,
        "-m",
        "forkserve",
        "--port",
        str(chosen_port),
        "--ignore-eos",
        "--dtype",
        config.get("dtype", "float32"),
    ]
    if config.get("model_dir"):
        command += ["--model-dir", config["model_dir"]]
    if system == "forkserve-noprefix":
        command.append("--no-prefix-cache")
    for key, value in config.get("scheduler", {}).items():
        command += [SCHEDULER_FLAGS[key], str(value)]
    return command


def validate_scheduler(settings: object) -> None:
    """Scheduler settings must be known names with positive integer values."""
    if not isinstance(settings, dict):
        raise ValueError("scheduler must be an object")
    for key, value in settings.items():
        if key not in SCHEDULER_FLAGS:
            raise ValueError(f"unknown scheduler setting {key}")
        if type(value) is not int or value < 1:
            raise ValueError(f"scheduler setting {key} must be a positive integer")


def validate(config: dict[str, Any]) -> None:
    """Reject invalid sizes before starting any server processes."""
    workload = config.get("workload")
    if workload not in WORKLOADS:
        raise ValueError("unknown workload")
    required = {
        "chat": ("requests",),
        "agent": ("agents", "steps"),
        "tree": ("branching", "keep", "trees"),
        "best_of_n": ("requests", "samples"),
        "fork_load": ("streams", "stream_tokens", "branching"),
    }[workload]
    for key in ("prefix_length", "vocab_size", "output_tokens", "repeats", *required):
        value = config.get(key, 3 if key == "repeats" else None)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    validate_scheduler(config.get("scheduler", {}))
    if type(config.get("seed", 0)) is not int:
        raise ValueError("seed must be an integer")
    if type(config.get("concurrency", 64)) is not int or config.get("concurrency", 64) < 1:
        raise ValueError("concurrency must be a positive integer")
    if config["vocab_size"] < 2:
        raise ValueError("vocab_size must be at least two")
    temperature = config.get("temperature", 0.0)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    if workload == "tree":
        depth, offset = config.get("depth"), config.get("fork_offset", 0)
        if type(depth) is not int or depth < 0 or type(offset) is not int or offset < 0:
            raise ValueError("depth and fork_offset must be nonnegative integers")
        if config["branching"] > min(64, config["vocab_size"]):
            raise ValueError("branching exceeds server or vocabulary limits")
        if offset >= config["prefix_length"]:
            raise ValueError("fork_offset must be less than prefix_length")
    tool_tokens = config.get("tool_tokens")
    if workload in ("agent", "fork_load") and (type(tool_tokens) is not int or tool_tokens < 0):
        raise ValueError("tool_tokens must be a nonnegative integer")
    if workload == "fork_load" and type(config.get("fork_load")) is not bool:
        raise ValueError("fork_load must be true or false")
    if workload == "agent":
        wait = config.get("tool_wait", 0)
        pair = wait if isinstance(wait, list) else [wait, wait]
        if len(pair) != 2 or any(type(value) not in (int, float) for value in pair):
            raise ValueError("tool_wait must be a number or a [low, high] pair")
        if not 0 <= pair[0] <= pair[1]:
            raise ValueError("tool_wait must be nonnegative and ordered")
    if max(config.get(key, 1) for key in ("agents", "samples", "branching")) > 64:
        raise ValueError("fork count exceeds server limit")


async def run(
    config: dict[str, Any], base_url: str | None = None, system: str | None = None
) -> dict[str, Any]:
    validate(config)
    systems = [system] if system else list(SYSTEMS)
    if not base_url and any(name not in SYSTEMS for name in systems):
        raise ValueError("unknown local system")
    if base_url and system is None:
        raise ValueError("--system is required with --base-url")
    if base_url and config.get("scheduler"):
        raise ValueError(
            "scheduler settings reach only servers this script starts; start the server at "
            "--base-url with those flags and leave scheduler out of the config"
        )
    repeats = []
    with ExitStack() as stack:
        # Windows may hold a stopped server's log open for a moment, which must not fail the run.
        folder = tempfile.TemporaryDirectory(prefix="forkserve-bench-", ignore_cleanup_errors=True)
        logs = Path(stack.enter_context(folder))
        urls = {}
        for name in systems:
            if base_url:
                urls[name] = base_url
            else:
                log = logs / f"{name}.log"
                url, process = stack.enter_context(server(config, name, log))
                await wait_ready(url, process, log)
                urls[name] = url
        for repeat in range(config.get("repeats", 3)):
            order = systems[repeat % len(systems) :] + systems[: repeat % len(systems)]
            for name in order:
                repeats.append(await measure(urls[name], name, config, repeat))
    summaries = {}
    for name in systems:
        rows = [row for row in repeats if row["system"] == name]
        summaries[name] = {
            key: {
                "median": percentile([float(r[key]) for r in rows], 50),
                "min": min(r[key] for r in rows),
                "max": max(r[key] for r in rows),
            }
            for key in (
                "wall_seconds",
                "output_tokens_per_second",
                "tree_nodes_per_minute",
                "prefill_tokens",
                "cache_hit_rate",
                "output_tokens",
                "ttft_p50",
                "ttft_p99",
                "itl_p50",
                "itl_p99",
                "peak_referenced_blocks",
            )
            if all(r[key] is not None for r in rows)
        }
    return {
        "config": {k: (Path(v).name if k == "model_dir" else v) for k, v in config.items()},
        "environment": environment(config.get("dtype", "float32")),
        "repeats": repeats,
        "summary": summaries,
    }


def with_scheduler(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """A copy of `config` with NAME=VALUE scheduler overrides applied."""
    settings = dict(config.get("scheduler", {}))
    for override in overrides:
        name, sep, value = override.partition("=")
        if not sep or not value.isdigit():
            raise ValueError(f"scheduler override must be NAME=INTEGER, not {override!r}")
        settings[name] = int(value)
    return config | {"scheduler": settings} if settings else config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--system")
    parser.add_argument("--output", type=Path, default=Path("bench-results.json"))
    parser.add_argument(
        "--scheduler",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override one scheduler setting of the config; saved with the results",
    )
    args = parser.parse_args()
    config = with_scheduler(json.loads(args.config.read_text(encoding="utf-8")), args.scheduler)
    result = asyncio.run(run(config, args.base_url, args.system))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
