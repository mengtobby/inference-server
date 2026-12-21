"""Shared deterministic synthetic token generation."""

import random


def tokens(rng: random.Random, size: int, vocab: int) -> list[int]:
    """Generate IDs in the configured model vocabulary."""
    if size < 0 or vocab < 2:
        raise ValueError("size must be nonnegative and vocab must be at least two")
    return [rng.randrange(vocab) for _ in range(size)]
