"""Queue ordering and starvation behavior."""

from forkserve.engine.sequence import SamplingParams, SeqState, Sequence
from forkserve.kvcache.manager import KVCacheManager
from forkserve.sched.policies import FCFSPolicy, ForkAffinityPolicy


def make(name: str, group: str | None = None) -> Sequence:
    return Sequence(name, [1, 2], 0, [], SamplingParams(), fork_group_id=group)


def test_fcfs_and_fork_affinity() -> None:
    kv = KVCacheManager(8, 2)
    a, b, c = make("a"), make("b", "g"), make("c", "g")
    assert FCFSPolicy().order([a, b, c], [], kv) == [a, b, c]
    assert ForkAffinityPolicy().order([a, b, c], [make("r", "g")], kv) == [b, c, a]
    a.state = SeqState.PREEMPTED
    assert ForkAffinityPolicy().order([a, b, c], [make("r", "g")], kv)[0] is a


def test_starvation_bound() -> None:
    kv = KVCacheManager(8, 2)
    policy = ForkAffinityPolicy(max_overtakes=2)
    a, b = make("a"), make("b", "g")
    orders = [policy.order([a, b], [make("r", "g")], kv) for _ in range(5)]
    assert any(order[0] is a for order in orders)
