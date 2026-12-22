"""Turn benchmark result files into Markdown tables."""

import argparse
import json
from pathlib import Path
from typing import Any


def agreement(result: dict[str, Any], name: str) -> str:
    """Count generations whose tokens equal the first system's, over all repeats."""
    rows = result.get("repeats", [])
    reference = next(iter(result["summary"]))
    expected = {r["repeat"]: r["generated_tokens"] for r in rows if r["system"] == reference}
    same = total = 0
    for row in rows:
        if row["system"] == name:
            for key, ids in expected[row["repeat"]].items():
                total += 1
                same += row["generated_tokens"].get(key) == ids
    return f"{same}/{total}" if total else "n/a"


def render(result: dict[str, Any]) -> str:
    """Compare systems only within this result's shared configuration."""
    lines = [
        "| System | Output tokens/s median (range) | Prefill tokens median (range) "
        "| Ratio | Same output |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    summary = result["summary"]
    baseline = (
        summary.get("forkserve-noprefix", {}).get("output_tokens_per_second", {}).get("median")
    )
    for name, data in summary.items():
        rate = data["output_tokens_per_second"]
        prefill = data.get("prefill_tokens")
        formatted = (
            "n/a"
            if prefill is None
            else (f"{prefill['median']:.0f} ({prefill['min']:.0f}-{prefill['max']:.0f})")
        )
        ratio = f"{rate['median'] / baseline:.2f}x" if baseline else "n/a"
        lines.append(
            f"| {name} | {rate['median']:.2f} ({rate['min']:.2f}-{rate['max']:.2f}) "
            f"| {formatted} | {ratio} | {agreement(result, name)} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        print(f"## {path.name}\n\n{render(json.loads(path.read_text(encoding='utf-8')))}\n")


if __name__ == "__main__":
    main()
