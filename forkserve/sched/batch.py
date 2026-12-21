"""What the scheduler hands to the model runner: the work for one step."""

from dataclasses import dataclass

from forkserve.engine.sequence import Sequence


@dataclass(frozen=True)
class ScheduledSeq:
    """Run num_tokens tokens of seq, starting at seq.next_position."""

    seq: Sequence
    num_tokens: int
    is_prefill: bool


@dataclass(frozen=True)
class Batch:
    """One step's work. No sequence appears twice."""

    items: list[ScheduledSeq]
    total_tokens: int
