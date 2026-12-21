from types import SimpleNamespace

import torch

from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.model.runner import ModelRunner
from forkserve.sched.batch import Batch, ScheduledSeq


class FakeKV:
    num_blocks = 3
    block_size = 1

    def pending_copies(self) -> list[tuple[int, int, int]]:
        return [(0, 1, 1), (1, 2, 1)]

    def is_writable(self, block_id: int) -> bool:
        return True


def test_copy_reads_all_sources_first() -> None:
    class Model:
        config = SimpleNamespace(num_layers=1, num_kv_heads=1, head_dim=2)
        weights = SimpleNamespace(embed=torch.zeros(4, 2))

        def forward(self, ids, positions, cache, meta):
            return torch.zeros(len(ids), 2)

        def logits(self, hidden):
            return hidden

    runner = ModelRunner(Model(), FakeKV())
    runner.kv_cache[:, 0] = 1
    runner.kv_cache[:, 1] = 2
    seq = Sequence("a", [1], 1, [0], SamplingParams())
    runner.forward(Batch([ScheduledSeq(seq, 1, False)], 1))
    assert torch.all(runner.kv_cache[:, 1] == 1)
    assert torch.all(runner.kv_cache[:, 2] == 2)


def test_runner_validation_and_debug(monkeypatch) -> None:
    import pytest

    class Model:
        config = SimpleNamespace(num_layers=1, num_kv_heads=1, head_dim=2)
        weights = SimpleNamespace(embed=torch.zeros(4, 2))

    class SharedKV(FakeKV):
        def is_writable(self, block_id: int) -> bool:
            return False

    monkeypatch.setenv("FORKSERVE_DEBUG", "1")
    runner = ModelRunner(Model(), SharedKV())
    with pytest.raises(ValueError, match="empty"):
        runner.forward(Batch([], 0))
    seq = Sequence("a", [1], 0, [], SamplingParams())
    with pytest.raises(ValueError, match="too short"):
        runner.forward(Batch([ScheduledSeq(seq, 1, True)], 1))
    seq.block_table = [0]
    with pytest.raises(RuntimeError, match="shared or sealed"):
        runner.forward(Batch([ScheduledSeq(seq, 1, True)], 1))
