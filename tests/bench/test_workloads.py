"""Deterministic workloads and reporting do not require model dependencies."""

import asyncio
import json
from pathlib import Path

import pytest

from bench.client import Branch
from bench.report import render
from bench.run_bench import WORKLOADS, percentile, server, validate, wait_ready
from bench.workloads import agent, best_of_n, chat, fork_load, tree


class FakeClient:
    def __init__(self):
        self.calls = []
        self.siblings = []

    def sibling(self):
        client = type(self)()
        self.siblings.append(client)
        return client

    async def close(self):
        pass

    async def create(self, tokens):
        self.calls.append(("create", tokens.copy()))
        return Branch(tokens.copy())

    async def start(self, tokens, count):
        branch = await self.create(tokens)
        return branch, await self.generate(branch, [], count)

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


class OverlapClient(FakeClient):
    def __init__(self, fail=False):
        super().__init__()
        self.active = 0
        self.peak = 0
        self.open_branches = set()
        self.fail = fail

    async def create(self, tokens):
        branch = await super().create(tokens)
        self.open_branches.add(id(branch))
        return branch

    async def fork(self, parent, count, at=None):
        children = await super().fork(parent, count, at)
        self.open_branches.update(map(id, children))
        return children

    async def generate(self, branch, append, count):
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await asyncio.sleep(0.001)
            if self.fail:
                raise RuntimeError("generation failed")
            return await super().generate(branch, append, count)
        finally:
            self.active -= 1

    async def delete(self, branch):
        assert self.active == 0 or not self.fail
        self.open_branches.remove(id(branch))
        await super().delete(branch)


def test_concurrent_workloads_and_limit():
    config = {
        "prefix_length": 16,
        "vocab_size": 32,
        "output_tokens": 2,
        "requests": 4,
        "samples": 4,
        "branching": 3,
        "depth": 2,
        "keep": 2,
        "trees": 2,
        "concurrency": 2,
    }
    for module in (chat, best_of_n, tree):
        client = OverlapClient()
        asyncio.run(module.run(client, config, 7))
        assert client.peak == 2
        assert not client.open_branches


def test_failed_generation_cleans_up_after_siblings_finish():
    config = {
        "prefix_length": 16,
        "vocab_size": 32,
        "output_tokens": 2,
        "requests": 1,
        "samples": 3,
        "concurrency": 3,
    }
    client = OverlapClient(fail=True)
    with pytest.raises(RuntimeError, match="generation failed"):
        asyncio.run(best_of_n.run(client, config, 7))
    assert not client.open_branches
    assert client.active == 0


def test_tree_roots_overlap():
    config = {
        "prefix_length": 16,
        "vocab_size": 32,
        "output_tokens": 2,
        "branching": 2,
        "depth": 0,
        "keep": 1,
        "trees": 3,
        "concurrency": 2,
    }
    client = OverlapClient()
    assert asyncio.run(tree.run(client, config, 7)) == 3
    assert client.peak == 2
    assert not client.open_branches


def test_agents_do_not_wait_for_each_other(monkeypatch):
    """A slow tool call delays its own agent only."""
    finished = []

    class Slow(FakeClient):
        async def fork(self, parent, count, at=None):
            branches = await super().fork(parent, count, at)
            for i, branch in enumerate(branches):
                branch.key = str(i)
            return branches

        async def generate(self, branch, append, count):
            finished.append(branch.key)
            return await super().generate(branch, append, count)

    waits = iter([0.2, 0.0, 0.0, 0.0])
    monkeypatch.setattr(agent.random.Random, "uniform", lambda self, low, high: next(waits))
    config = {
        "prefix_length": 4,
        "vocab_size": 32,
        "output_tokens": 1,
        "agents": 2,
        "steps": 3,
        "tool_tokens": 2,
        "tool_wait": [0, 1],
    }
    assert asyncio.run(agent.run(Slow(), config, 7)) == 6
    assert finished == ["0", "1", "1", "1", "0", "0"]


@pytest.mark.parametrize("wait", [-1, [2, 1], [1], "1", True, [0, None]])
def test_bad_tool_wait_is_rejected(wait):
    config = json.loads(Path("bench/configs/cpu-agent.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="tool_wait"):
        validate({**config, "tool_wait": wait})


def test_committed_configs_are_valid_and_cover_every_workload():
    seen = set()
    for path in Path("bench/configs").glob("*.json"):
        config = json.loads(path.read_text(encoding="utf-8"))
        validate(config)
        seen.add(config["workload"])
    assert seen == set(WORKLOADS)


def test_report_counts_equal_outputs():
    rate = {"median": 2, "min": 1, "max": 3}
    rows = [
        {"system": "a", "repeat": 0, "generated_tokens": {"0:0": [1], "0:1": [2]}},
        {"system": "b", "repeat": 0, "generated_tokens": {"0:0": [1], "0:1": [3]}},
    ]
    summary = {name: {"output_tokens_per_second": rate} for name in "ab"}
    output = render({"summary": summary, "repeats": rows})
    assert "2/2" in output and "1/2" in output


def test_startup_failure_shows_the_servers_error(tmp_path):
    log = tmp_path / "server.log"
    config = {"model_dir": str(tmp_path / "missing")}
    with (
        server(config, "forkserve", log) as (url, process),
        pytest.raises(RuntimeError, match="(?s)exited with status .*missing"),
    ):
        asyncio.run(wait_ready(url, process, log))


def test_scheduler_settings_reach_the_server_command():
    from bench.run_bench import server_command

    config = {"scheduler": {"prefill_budget_while_decoding": 64, "prefill_chunk": 256}}
    command = server_command(config, "forkserve", 9000)
    assert command[command.index("--prefill-budget-while-decoding") + 1] == "64"
    assert command[command.index("--prefill-chunk") + 1] == "256"
    assert "--max-batch-tokens" not in command
    assert "--prefill-chunk" not in server_command({}, "forkserve", 9000)


@pytest.mark.parametrize(
    "scheduler", [{"prefill_chunk": 0}, {"unknown": 1}, {"max_batch_tokens": "8"}, []]
)
def test_bad_scheduler_settings_are_rejected(scheduler):
    config = {"workload": "chat", "prefix_length": 4, "vocab_size": 8, "output_tokens": 1}
    with pytest.raises(ValueError, match="scheduler"):
        validate(config | {"requests": 1, "scheduler": scheduler})


FORK_LOAD = {
    "prefix_length": 16,
    "vocab_size": 32,
    "output_tokens": 2,
    "streams": 3,
    "stream_tokens": 5,
    "branching": 2,
    "tool_tokens": 3,
}


@pytest.mark.parametrize("load", [False, True])
def test_fork_load_measures_only_the_streams(load):
    client = FakeClient()
    asyncio.run(fork_load.run(client, FORK_LOAD | {"fork_load": load}, 7))
    generated = [call for call in client.calls if call[0] == "generate"]
    assert [call[3] for call in generated] == [5, 5, 5]
    assert not any(call[0] == "fork" for call in client.calls)
    (background,) = client.siblings
    forks = [call for call in background.calls if call[0] == "fork"]
    assert bool(forks) == load
    children = [call for call in background.calls if call[0] == "generate" and call[3] == 2]
    assert len(children) == 2 * len(forks)
    assert all(len(call[2]) == 3 for call in children), "each child adds a tool result"
    deleted = sum(call[0] == "delete" for call in background.calls)
    assert deleted == len(children) + 1 + 3, "every child, the parent and each warm-up go"
    created = [call for call in client.calls if call[0] == "create"]
    first_generate = next(i for i, call in enumerate(client.calls) if call[0] == "generate")
    assert len(created) == 3 and client.calls.index(created[-1]) < first_generate, (
        "every stream's prompt is read before any stream generates"
    )
    assert sum(call[0] == "delete" for call in client.calls) == 3


def test_fork_load_streams_are_deterministic():
    first, second = FakeClient(), FakeClient()
    config = FORK_LOAD | {"fork_load": True}
    asyncio.run(fork_load.run(first, config, 7))
    asyncio.run(fork_load.run(second, config, 7))
    assert first.calls == second.calls


def test_scheduler_overrides_make_a_new_config():
    from bench.run_bench import with_scheduler

    config = {"workload": "chat", "scheduler": {"prefill_chunk": 256}}
    changed = with_scheduler(config, ["prefill_budget_while_decoding=64"])
    assert changed["scheduler"] == {"prefill_chunk": 256, "prefill_budget_while_decoding": 64}
    assert config["scheduler"] == {"prefill_chunk": 256}
    assert with_scheduler({"workload": "chat"}, []) == {"workload": "chat"}
    with pytest.raises(ValueError):
        with_scheduler(config, ["prefill_chunk"])


def test_scheduler_settings_are_refused_for_a_server_the_script_did_not_start():
    from bench.run_bench import run

    config = {"workload": "chat", "prefix_length": 4, "vocab_size": 8, "output_tokens": 1}
    config |= {"requests": 1, "scheduler": {"prefill_chunk": 256}}
    with pytest.raises(ValueError, match="scheduler settings"):
        asyncio.run(run(config, base_url="http://127.0.0.1:9", system="forkserve"))
