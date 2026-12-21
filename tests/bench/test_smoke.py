"""Exercise all local systems against a tiny deterministic checkpoint."""

import asyncio
import json
from pathlib import Path

from bench.run_bench import run
from scripts.make_tiny_model import make_model


def test_smoke(tmp_path: Path):
    model = tmp_path / "model"
    make_model(model)
    config = json.loads(Path("bench/configs/tiny-smoke.json").read_text())
    config.update(model_dir=str(model), repeats=2)
    result = asyncio.run(run(config))
    for repeat in range(2):
        rows = {row["system"]: row for row in result["repeats"] if row["repeat"] == repeat}
        assert {row["seed"] for row in rows.values()} == {config["seed"] + repeat}
        assert rows["forkserve"]["prefill_tokens"] < rows["forkserve-noprefix"]["prefill_tokens"]
        assert (
            rows["forkserve"]["generated_tokens"] == rows["forkserve-noprefix"]["generated_tokens"]
        )
        assert (
            rows["forkserve-nofork"]["generated_tokens"]
            == rows["forkserve-noprefix"]["generated_tokens"]
        )
    sessions = [row for row in result["repeats"] if row["system"] == "forkserve"]
    assert sessions[1]["prefill_tokens"] >= sessions[0]["prefill_tokens"]

    # Independent prompts have no useful prefix reuse, including in sessions mode.
    chat_config = {
        "workload": "chat",
        "model_dir": str(model),
        "vocab_size": 256,
        "prefix_length": 32,
        "requests": 2,
        "output_tokens": 2,
        "seed": 17,
        "repeats": 1,
    }
    chat_result = asyncio.run(run(chat_config, system="forkserve"))
    chat_row = chat_result["repeats"][0]
    assert chat_row["prefill_tokens"] == chat_row["prompt_tokens"] == 64
    assert chat_row["cache_hit_rate"] == 0
