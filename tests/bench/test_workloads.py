"""Deterministic workloads and reporting do not require model dependencies."""

import asyncio

from bench.client import Branch
from bench.report import render
from bench.run_bench import percentile
from bench.workloads import agent, best_of_n, chat, tree


class FakeClient:
    def __init__(self):
        self.calls = []

    async def create(self, tokens):
        self.calls.append(("create", tokens.copy()))
        return Branch(tokens.copy())

    async def fork(self, parent, count, at=None):
        point = len(parent.tokens) if at is None else at
        self.calls.append(("fork", count, point))
        return [Branch(parent.tokens[:point]) for _ in range(count)]

    async def generate(self, branch, append, count):
        self.calls.append(("generate", branch.tokens.copy(), append.copy(), count))
        branch.tokens.extend(append + [4] * count)
        return [4] * count

    async def delete(self, branch):
        self.calls.append(("delete", branch.tokens.copy()))


def test_workloads_deterministic_and_counts():
    config = {
        "prefix_length": 16,
        "vocab_size": 32,
        "output_tokens": 2,
        "requests": 2,
        "samples": 3,
        "agents": 2,
        "steps": 3,
        "tool_tokens": 2,
        "tool_wait": 0,
        "branching": 3,
        "depth": 3,
        "keep": 2,
        "trees": 2,
        "fork_offset": 1,
    }
    for module, expected in [(chat, 2), (agent, 6), (best_of_n, 6), (tree, 32)]:
        first, second = FakeClient(), FakeClient()
        assert asyncio.run(module.run(first, config, 7)) == expected
        assert asyncio.run(module.run(second, config, 7)) == expected
        assert first.calls == second.calls
        assert sum(call[0] == "generate" for call in first.calls) == expected


def test_percentile_and_report():
    assert percentile([], 50) is None
    assert percentile([0, 10], 99) == 9.9
    sample = {"median": 2, "min": 1, "max": 3}
    result = {
        "summary": {
            "forkserve-noprefix": {"output_tokens_per_second": sample, "prefill_tokens": sample},
            "forkserve": {"output_tokens_per_second": sample, "prefill_tokens": sample},
        }
    }
    output = render(result)
    assert "forkserve-noprefix" in output
    assert "1.00x" in output
