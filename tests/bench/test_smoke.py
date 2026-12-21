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
    config.update(model_dir=str(model), repeats=1)
    result = asyncio.run(run(config))
    rows = {row["system"]: row for row in result["repeats"]}
    assert rows["forkserve"]["prefill_tokens"] < rows["forkserve-noprefix"]["prefill_tokens"]
    assert rows["forkserve"]["generated_tokens"] == rows["forkserve-noprefix"]["generated_tokens"]
    assert (
        rows["forkserve-nofork"]["generated_tokens"]
        == rows["forkserve-noprefix"]["generated_tokens"]
    )
