"""Command line defaults and options."""

import subprocess
import sys


def test_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "forkserve", "--help"], capture_output=True, text=True, check=True
    )
    for option in ("--model-dir", "--host", "--no-prefix-cache", "--ignore-eos", "--trace-file"):
        assert option in result.stdout
    assert "no authentication" in result.stdout
