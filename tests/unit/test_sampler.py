import math
from collections import Counter

import pytest
import torch

from forkserve.engine.errors import InvalidRequestError
from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.sample.sampler import Sampler, sample_token, uniform, validate_params
from forkserve.sched.batch import Batch, ScheduledSeq


def test_uniform_distribution() -> None:
    draws = [uniform(123, position) for position in range(4000)]
    assert all(0 <= value < 1 for value in draws)
    assert abs(sum(draws) / len(draws) - 0.5) < 0.02
    assert len({uniform(seed, 42) for seed in range(100)}) == 100
    assert len(set(draws)) == len(draws)


def test_sampling_distribution_and_reproducibility() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0])
    params = SamplingParams(temperature=1, seed=123)
    samples = [sample_token(logits, params, position) for position in range(4000)]
    assert samples[:30] == [sample_token(logits, params, position) for position in range(30)]
    counts = Counter(samples)
    expected = torch.softmax(logits, 0).tolist()
    for token, probability in enumerate(expected):
        assert abs(counts[token] / len(samples) - probability) < 0.025
    assert (
        len({sample_token(logits, SamplingParams(temperature=1, seed=i), 9) for i in range(30)}) > 1
    )


def test_filters_greedy_and_small_temperature() -> None:
    logits = torch.tensor([1000.0, 1001.0, -float("inf")])
    assert sample_token(logits, SamplingParams(), 0) == 1
    for params in (
        SamplingParams(temperature=1, top_k=1, seed=1),
        SamplingParams(temperature=1, top_p=0.00001, seed=1),
        SamplingParams(temperature=1e-300, seed=1),
    ):
        assert sample_token(logits, params, 10) == 1
    assert sample_token(torch.tensor([2.0, 2.0]), SamplingParams(), 0) == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_tokens", 0),
        ("max_tokens", True),
        ("max_tokens", 1.5),
        ("temperature", -1),
        ("temperature", math.inf),
        ("temperature", math.nan),
        ("temperature", True),
        ("temperature", "bad"),
        ("top_p", 0),
        ("top_p", 1.1),
        ("top_p", math.nan),
        ("top_p", False),
        ("top_k", -1),
        ("top_k", True),
        ("top_k", 1.5),
        ("seed", -1),
        ("seed", 2**63),
        ("seed", True),
        ("seed", 1.5),
        ("stop_token_ids", [-1]),
        ("stop_token_ids", [True]),
        ("stop_token_ids", [1.5]),
        ("stop_token_ids", None),
    ],
)
def test_invalid_params(field: str, value: object) -> None:
    params = SamplingParams()
    setattr(params, field, value)
    with pytest.raises(InvalidRequestError, match=field):
        validate_params(params)


@pytest.mark.parametrize("values", [[float("nan"), 1], [float("inf"), 1], [-float("inf")]])
@pytest.mark.parametrize("temperature", [0, 1])
def test_invalid_logits(values: list[float], temperature: float) -> None:
    with pytest.raises(ValueError):
        sample_token(torch.tensor(values), SamplingParams(temperature=temperature, seed=1), 0)


def test_batch_and_missing_seed() -> None:
    seq = Sequence("one", [1, 2], 0, [], SamplingParams())
    batch = Batch([ScheduledSeq(seq, 1, False)], 1)
    assert Sampler().sample(torch.tensor([[0.0, 1.0]]), batch) == [1]
    with pytest.raises(ValueError, match="rows"):
        Sampler().sample(torch.empty((0, 2)), batch)
    with pytest.raises(ValueError, match="seed"):
        sample_token(torch.tensor([1.0]), SamplingParams(temperature=1), 0)
