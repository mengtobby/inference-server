"""Stateless token sampling for reproducible forks and preemption.

There is no generator object: nothing needs copying at a fork or rewinding after preemption.
"""

import math
from numbers import Real

import torch

from forkserve.engine.errors import InvalidRequestError
from forkserve.engine.sequence import SamplingParams
from forkserve.sched.batch import Batch

_MASK = (1 << 64) - 1


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_params(params: SamplingParams) -> None:
    """Reject invalid request parameters before they reach the engine."""
    if isinstance(params.max_tokens, bool) or not isinstance(params.max_tokens, int):
        raise InvalidRequestError("max_tokens must be an integer of at least 1")
    if params.max_tokens < 1:
        raise InvalidRequestError("max_tokens must be an integer of at least 1")
    if not _finite_number(params.temperature) or params.temperature < 0:
        raise InvalidRequestError("temperature must be finite and nonnegative")
    if not _finite_number(params.top_p) or not 0 < params.top_p <= 1:
        raise InvalidRequestError("top_p must be finite and in (0, 1]")
    if isinstance(params.top_k, bool) or not isinstance(params.top_k, int) or params.top_k < 0:
        raise InvalidRequestError("top_k must be a nonnegative integer")
    if params.seed is not None and (
        isinstance(params.seed, bool)
        or not isinstance(params.seed, int)
        or not 0 <= params.seed < 2**63
    ):
        raise InvalidRequestError("seed must be an integer in [0, 2**63)")
    if not isinstance(params.stop_token_ids, list) or any(
        isinstance(token, bool) or not isinstance(token, int) or token < 0
        for token in params.stop_token_ids
    ):
        raise InvalidRequestError("stop_token_ids must be a list of nonnegative integers")


def _mix(value: int) -> int:
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return (value ^ (value >> 31)) & _MASK


def uniform(seed: int, position: int) -> float:
    """Return a reproducible uniform value in [0, 1) for a seed and position."""
    mixed = _mix((_mix(seed & _MASK) + (position & _MASK)) & _MASK)
    return (mixed >> 11) * (1.0 / (1 << 53))


def _probabilities(
    logits: torch.Tensor, params: SamplingParams
) -> tuple[torch.Tensor, torch.Tensor]:
    values = logits.detach().to(device="cpu", dtype=torch.float64)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("logits must be a nonempty one-dimensional tensor")
    if torch.isnan(values).any().item() or torch.isposinf(values).any().item():
        raise ValueError("logits must not contain NaN or positive infinity")
    if not torch.isfinite(values).any().item():
        raise ValueError("logits must contain a finite entry")
    order = torch.argsort(values, descending=True, stable=True)
    values = values[order]
    if params.top_k:
        values = values[: params.top_k]
        order = order[: params.top_k]
    values = (values - values[0]) / params.temperature
    probabilities = torch.softmax(values, dim=0)
    if params.top_p < 1:
        cumulative = torch.cumsum(probabilities, dim=0)
        keep = (cumulative - probabilities) < params.top_p
        probabilities = probabilities[keep]
        order = order[keep]
    return order, probabilities


def sample_token(logits: torch.Tensor, params: SamplingParams, position: int) -> int:
    """Choose one token; a fixed seed and position always give the same result."""
    validate_params(params)
    if params.temperature == 0:
        values = logits.detach().to(device="cpu", dtype=torch.float64)
        if values.ndim != 1 or values.numel() == 0:
            raise ValueError("logits must be a nonempty one-dimensional tensor")
        if torch.isnan(values).any().item() or torch.isposinf(values).any().item():
            raise ValueError("logits must not contain NaN or positive infinity")
        if not torch.isfinite(values).any().item():
            raise ValueError("logits must contain a finite entry")
        return int(torch.argmax(values).item())
    if params.seed is None:
        raise ValueError("seed must be set for non-greedy sampling")
    order, probabilities = _probabilities(logits, params)
    cumulative = torch.cumsum(probabilities, dim=0)
    threshold = uniform(params.seed, position) * float(cumulative[-1].item())
    index = int(torch.searchsorted(cumulative, threshold, right=True).item())
    if index >= probabilities.numel():
        index = int(torch.nonzero(probabilities > 0, as_tuple=False)[-1].item())
    return int(order[index].item())


class Sampler:
    """Sample each batch row using its sequence's seed and current token count."""

    def sample(self, logits: torch.Tensor, batch: Batch) -> list[int]:
        """Return one token per item; rows must match the batch exactly."""
        if logits.ndim != 2 or logits.shape[0] != len(batch.items):
            raise ValueError("logit rows must match batch items")
        return [
            sample_token(row, item.seq.params, len(item.seq.tokens))
            for row, item in zip(logits, batch.items, strict=True)
        ]
