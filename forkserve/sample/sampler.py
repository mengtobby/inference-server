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
NUCLEUS_GUESS = 1024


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


def _nucleus(values: torch.Tensor, top_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Smallest set of best tokens whose probability reaches top_p, best first.

    Sorting a 150,000-token vocabulary is slow and the set is usually tiny, so look at the best
    few first and sort everything only if they are not enough.
    """
    probabilities = torch.softmax(values, dim=0)
    for size in (min(NUCLEUS_GUESS, values.numel()), values.numel()):
        best, order = torch.topk(probabilities, size)
        before = torch.cumsum(best, dim=0) - best
        keep = before < top_p
        if not bool(keep[-1].item()) or size == values.numel():
            return order[keep], best[keep]
    raise RuntimeError("unreachable")


def _distribution(
    logits: torch.Tensor, params: SamplingParams
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Candidate token ids (None means all, in id order) and their cumulative probabilities."""
    values = logits.detach().to(device="cpu", dtype=torch.float64)
    # The best score becomes 0 before dividing, so a tiny temperature cannot overflow.
    values = (values - values.max()) / params.temperature
    order: torch.Tensor | None = None
    if 0 < params.top_k < values.numel():
        values, order = torch.topk(values, params.top_k)
    if params.top_p < 1:
        kept, probabilities = _nucleus(values, params.top_p)
        order = kept if order is None else order[kept]
    else:
        probabilities = torch.softmax(values, dim=0)
    return order, torch.cumsum(probabilities, dim=0)


def _draw(order: torch.Tensor | None, cumulative: torch.Tensor, chance: float) -> int:
    """Pick the first candidate whose cumulative probability passes chance (0 to 1)."""
    total = cumulative[-1]
    index = int(torch.searchsorted(cumulative, chance * float(total.item()), right=True).item())
    if index >= cumulative.numel():  # rounding pushed it past the end: use the last real one
        index = int(torch.searchsorted(cumulative, total).item())
    return index if order is None else int(order[index].item())


def usable_rows(logits: torch.Tensor) -> list[bool]:
    """For each row: no NaN, no positive infinity, and at least one finite score."""
    broken = (torch.isnan(logits) | torch.isposinf(logits)).any(dim=1)
    return (~broken & torch.isfinite(logits).any(dim=1)).tolist()


def sample_token(logits: torch.Tensor, params: SamplingParams, position: int) -> int:
    """Choose one token; a fixed seed and position always give the same result."""
    validate_params(params)
    if logits.ndim != 1 or logits.numel() == 0 or not usable_rows(logits[None])[0]:
        raise ValueError("logits must be one row with a finite entry and no NaN or +infinity")
    if params.temperature == 0:
        return int(torch.argmax(logits).item())
    if params.seed is None:
        raise ValueError("seed must be set for non-greedy sampling")
    return _draw(*_distribution(logits, params), uniform(params.seed, position))


class Sampler:
    """Sample each batch row using its sequence's seed and current token count."""

    def sample(self, logits: torch.Tensor, batch: Batch) -> list[int]:
        """Return one token per item; rows must match the batch exactly."""
        if logits.ndim != 2 or logits.shape[0] != len(batch.items):
            raise ValueError("logit rows must match batch items")
        if not all(usable_rows(logits)):
            raise ValueError("logits must have a finite entry and no NaN or +infinity")
        return self.sample_rows(logits, list(range(len(batch.items))), batch)

    def sample_rows(self, logits: torch.Tensor, rows: list[int], batch: Batch) -> list[int]:
        """Like sample, but item i reads row rows[i], so forked choices can share one row.

        The caller has checked the rows with usable_rows. Work is shared where it can be: one
        argmax serves all greedy items, and neighbours with the same row and settings (the choices
        of one request) share one distribution. Only the latest is kept, since each is large.
        """
        best: list[int] | None = None
        latest: tuple[object, tuple[torch.Tensor | None, torch.Tensor]] | None = None
        tokens = []
        for row, item in zip(rows, batch.items, strict=True):
            params = item.seq.params
            if params.temperature == 0:
                best = best if best is not None else torch.argmax(logits, dim=1).tolist()
                tokens.append(best[row])
                continue
            if params.seed is None:
                raise ValueError("seed must be set for non-greedy sampling")
            key = (row, params.temperature, params.top_k, params.top_p)
            if latest is None or latest[0] != key:
                latest = (key, _distribution(logits[row], params))
            chance = uniform(params.seed, len(item.seq.tokens))
            tokens.append(_draw(*latest[1], chance))
        return tokens
