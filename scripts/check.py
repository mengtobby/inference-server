"""Run every merge check at the same time: lint, format, types and tests.

Usage: python scripts/check.py [number of test processes, default 2]
Exits 1 if any check fails, and prints the output of the ones that did.
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

TESTS = "-m pytest -q -p no:cacheprovider --cov --cov-fail-under=80 -n"


def run(name: str, arguments: list[str]) -> tuple[str, int, str, float]:
    """Run one check and capture everything it prints."""
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    return name, result.returncode, result.stdout, time.monotonic() - start


def main() -> int:
    """Start all checks together and report each one."""
    processes = sys.argv[1] if len(sys.argv) > 1 else "2"
    checks = {
        "lint": ["-m", "ruff", "check", "."],
        "format": ["-m", "ruff", "format", "--check", "."],
        "types": ["-m", "mypy", "forkserve"],
        "tests": [*TESTS.split(), processes, "-m", "not gpu and not model"],
    }
    with ThreadPoolExecutor(len(checks)) as pool:
        results = list(pool.map(run, checks.keys(), checks.values()))
    for name, code, output, seconds in results:
        print(f"{'ok  ' if code == 0 else 'FAIL'} {name} ({seconds:.0f}s)")
        if code != 0:
            print(output)
    return int(any(code != 0 for _, code, _, _ in results))


if __name__ == "__main__":
    raise SystemExit(main())
