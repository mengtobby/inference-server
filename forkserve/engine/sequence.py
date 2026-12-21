"""The one mutable object every engine component shares: a sequence of tokens and its blocks.

Only the engine thread may touch a Sequence. The API layer sees copies of what it needs.
"""

from dataclasses import dataclass, field
from enum import Enum, auto


class SeqState(Enum):
    """Where a sequence is in its life. Idle sessions are FINISHED until their next turn."""

    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED = auto()


@dataclass
class SamplingParams:
    """How to choose tokens. temperature 0 means greedy; top_k 0 means no top-k limit."""

    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class Sequence:
    """Tokens plus the blocks that hold their K/V.

    Between engine steps:
    - 0 <= num_computed <= len(tokens)
    - len(block_table) == ceil(num_computed / block_size)

    A freshly sampled token is in `tokens` but not yet computed, so a decoding sequence normally
    has num_computed == len(tokens) - 1.
    """

    seq_id: str
    tokens: list[int]
    num_computed: int
    block_table: list[int]
    params: SamplingParams
    state: SeqState = SeqState.WAITING
    parent_id: str | None = None
    fork_group_id: str | None = None
    is_session: bool = False
    last_access: float = 0.0

    @property
    def is_replay(self) -> bool:
        """True when all K/V is cached, so only the last token's logits are missing.

        Happens after a fork or a full prompt-cache hit. The last token is run again as a query,
        but its K/V is not written: the cache already holds it, possibly in a shared block.
        """
        return bool(self.tokens) and self.num_computed == len(self.tokens)

    @property
    def next_position(self) -> int:
        """Position of the first token the next step must run."""
        return len(self.tokens) - 1 if self.is_replay else self.num_computed
