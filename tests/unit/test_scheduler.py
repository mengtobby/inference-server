"""Behavioral tests for scheduling against the real block manager."""

import pytest

from forkserve.engine.sequence import SamplingParams, SeqState, Sequence
from forkserve.kvcache.manager import KVCacheManager
from forkserve.sched.batch import Batch
from forkserve.sched.scheduler import Scheduler, SchedulerConfig, fits_alone


def seq(name: str, tokens: list[int]) -> Sequence:
    return Sequence(name, tokens, 0, [], SamplingParams())


def finish_step(scheduler: Scheduler, batch: object) -> None:
    scheduler.on_step_done(batch, [])  # type: ignore[arg-type]
    scheduler.kv.pending_copies()
    scheduler.kv.check_invariants()


def test_config_and_fit() -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(max_num_seqs=0)
    kv = KVCacheManager(3, 4)
    assert fits_alone(8, kv)
    assert not fits_alone(9, kv)


def test_budget_cap_decode_and_chunks() -> None:
    kv = KVCacheManager(32, 4)
    scheduler = Scheduler(kv, SchedulerConfig(6, 2, 5))
    first, second, third = (seq(str(i), list(range(9))) for i in range(3))
    scheduler.add(first)
    batch = scheduler.schedule()
    assert batch.items[0].num_tokens == 4
    finish_step(scheduler, batch)
    scheduler.add(second)
    scheduler.add(third)
    batch = scheduler.schedule()
    assert batch.total_tokens <= 6 and len(batch.items) <= 2
    finish_step(scheduler, batch)
    while first.num_computed < len(first.tokens):
        batch = scheduler.schedule()
        finish_step(scheduler, batch)
    first.tokens.append(99)
    batch = scheduler.schedule()
    assert batch.items[0].seq is first and batch.items[0].num_tokens == 1
    finish_step(scheduler, batch)


def test_identical_followers_and_replay_before_append() -> None:
    kv = KVCacheManager(40, 4)
    scheduler = Scheduler(kv, SchedulerConfig(32, 8, 8))
    requests = [seq(str(i), list(range(16))) for i in range(8)]
    for request in requests:
        scheduler.add(request)
    total = 0
    while scheduler.has_work():
        batch = scheduler.schedule()
        total += batch.total_tokens
        finished = [
            item.seq.seq_id
            for item in batch.items
            if item.seq.next_position + item.num_tokens == len(item.seq.tokens)
        ]
        for item in batch.items:
            if item.seq.seq_id in finished and item.seq.is_replay:
                item.seq.tokens.append(100)
        scheduler.on_step_done(batch, finished)
        kv.pending_copies()
        kv.check_invariants()
    assert total <= 16 + 8
    assert scheduler.stats().follower_skips > 0


def test_preemption_and_waiting_holder_first() -> None:
    kv = KVCacheManager(4, 2, enable_prefix_cache=False)
    scheduler = Scheduler(kv, SchedulerConfig(8, 2, 8))
    a, b = seq("a", [1, 2]), seq("b", [3, 4])
    scheduler.add(a)
    scheduler.add(b)
    batch = scheduler.schedule()
    finish_step(scheduler, batch)
    holder = seq("holder", [5, 6, 7, 8])
    assert kv.reserve(holder, 4)
    holder.num_computed = 4
    scheduler.add(holder)
    a.tokens.append(9)
    b.tokens.append(12)
    batch = scheduler.schedule()
    finish_step(scheduler, batch)
    assert not holder.block_table
    assert scheduler.stats().preemptions == 0


def test_all_siblings_can_be_preempted() -> None:
    kv = KVCacheManager(3, 2, enable_prefix_cache=False)
    scheduler = Scheduler(kv, SchedulerConfig(8, 2, 8))
    a, b = seq("a", [1, 2]), seq("b", [3, 4])
    a.fork_group_id = b.fork_group_id = "group"
    scheduler.add(a)
    scheduler.add(b)
    finish_step(scheduler, scheduler.schedule())
    a.tokens.append(5)
    b.tokens.append(8)
    finish_step(scheduler, scheduler.schedule())
    finish_step(scheduler, scheduler.schedule())
    assert scheduler.stats().preemptions >= 1


def test_remove_and_queue_copies() -> None:
    scheduler = Scheduler(KVCacheManager(4, 2))
    item = seq("a", [1])
    scheduler.add(item)
    scheduler.waiting.clear()
    assert scheduler.has_work()
    scheduler.remove(item)
    assert not scheduler.has_work()
    assert item.state == SeqState.WAITING


def test_latest_running_is_preempted_first() -> None:
    kv = KVCacheManager(4, 2, enable_prefix_cache=False)
    scheduler = Scheduler(kv, SchedulerConfig(8, 3, 8))
    requests = [seq(str(i), [i, i]) for i in range(3)]
    for item in requests:
        scheduler.add(item)
    finish_step(scheduler, scheduler.schedule())
    for item in requests:
        item.tokens.append(9)
    batch = scheduler.schedule()
    assert [item.seq.seq_id for item in batch.items] == ["0", "1"]
    assert requests[2].state == SeqState.PREEMPTED
    finish_step(scheduler, batch)


def test_waiting_memory_failure_does_not_overtake() -> None:
    kv = KVCacheManager(1, 2, enable_prefix_cache=False)
    scheduler = Scheduler(kv, SchedulerConfig(8, 3, 8))
    leader = seq("leader", [1, 2])
    scheduler.add(leader)
    finish_step(scheduler, scheduler.schedule())
    blocked = seq("blocked", [3, 4])
    follower = kv.fork(leader, 2, 1, "g")[0]
    scheduler.add(blocked)
    scheduler.add(follower)
    batch = scheduler.schedule()
    assert [item.seq for item in batch.items] == [leader]
    assert scheduler.waiting == [blocked, follower]
    finish_step(scheduler, batch)


def test_idle_is_reclaimed_before_preemption() -> None:
    kv = KVCacheManager(2, 2, enable_prefix_cache=False)
    idle = seq("idle", [8, 9])
    assert kv.reserve(idle, 2)
    idle.num_computed = 2
    calls = []

    def reclaim(shortage: int) -> bool:
        assert shortage == 1
        calls.append(True)
        if idle.block_table:
            kv.release(idle)
            return True
        return False

    scheduler = Scheduler(kv, SchedulerConfig(8, 2, 8), reclaim_idle=reclaim)
    active = seq("active", [1, 2])
    scheduler.add(active)
    finish_step(scheduler, scheduler.schedule())
    active.tokens.append(3)
    finish_step(scheduler, scheduler.schedule())
    assert calls and not idle.block_table
    assert scheduler.stats().preemptions == 0


def run_step(scheduler: Scheduler, decoders: list[Sequence]) -> Batch:
    """One step in which every decoder that finished its tokens gets a new one."""
    batch = scheduler.schedule()
    finish_step(scheduler, batch)
    for item in batch.items:
        if item.seq in decoders and item.seq.num_computed == len(item.seq.tokens):
            item.seq.tokens.append(0)
    return batch


@pytest.mark.parametrize(("budget", "most_steps"), [(8, 46), (10, 20)])
def test_a_prompt_short_of_budget_keeps_moving_once_it_has_waited(
    budget: int, most_steps: int
) -> None:
    """7 decoders leave 1 or 3 tokens a step: a 40-token prompt needs 4 waits plus 40 or 14 steps.

    Before, it waited again after every piece (about 200 steps), and with 3 tokens left it
    alternated 3 tokens and 1 to stop at block boundaries (about 24 steps).
    """
    kv = KVCacheManager(200, 4)
    scheduler = Scheduler(kv, SchedulerConfig(max_batch_tokens=budget, max_num_seqs=16))
    decoders = [seq(f"d{i}", [i]) for i in range(7)]
    for decoder in decoders:
        scheduler.add(decoder)
    run_step(scheduler, decoders)
    prompt = seq("long", list(range(40)))
    scheduler.add(prompt)
    steps = 0
    while prompt.num_computed < 40 and steps < 60:
        run_step(scheduler, decoders)
        steps += 1
    assert prompt.num_computed == 40 and steps <= most_steps, f"took {steps} steps"


def test_idle_sessions_are_scanned_again_only_after_something_changes() -> None:
    calls: list[int] = []

    def reclaim(shortage: int) -> bool:
        calls.append(shortage)
        return False

    kv = KVCacheManager(3, 4)  # every block is in use, and nobody crosses a block boundary
    scheduler = Scheduler(kv, SchedulerConfig(max_batch_tokens=64), reclaim_idle=reclaim)
    running = seq("r", list(range(5)))
    other = seq("o", [9])
    scheduler.add(running)
    scheduler.add(other)
    run_step(scheduler, [running, other])
    scheduler.add(seq("w", list(range(20))))
    for _ in range(3):
        run_step(scheduler, [running, other])
    assert len(calls) == 1, "nothing changed, so one scan is enough"
    assert scheduler.stats().preemptions == 0
    scheduler.remove(other)
    kv.release(other)
    run_step(scheduler, [running])
    assert len(calls) == 2, "a released block may let an idle session go"


def decode_ready(scheduler: Scheduler, sequence: Sequence) -> None:
    """Run `sequence`'s prompt, then give it one new token to decode."""
    scheduler.add(sequence)
    while sequence.num_computed < len(sequence.tokens):
        finish_step(scheduler, scheduler.schedule())
    sequence.tokens.append(99)


def test_prompts_take_a_smaller_budget_while_anything_decodes() -> None:
    config = SchedulerConfig(64, 8, 32, prefill_budget_while_decoding=8)
    scheduler = Scheduler(KVCacheManager(64, 4), config)
    first = seq("first", list(range(32)))
    scheduler.add(first)
    batch = scheduler.schedule()
    assert [item.num_tokens for item in batch.items] == [32], "nobody decodes: no cap"
    finish_step(scheduler, batch)
    first.tokens.append(99)
    prompts = [
        seq(name, list(range(start, start + 32))) for name, start in (("a", 100), ("b", 200))
    ]
    for prompt in prompts:
        scheduler.add(prompt)
    steps = 0
    while any(prompt.num_computed < len(prompt.tokens) for prompt in prompts):
        batch = scheduler.schedule()
        decodes = [item for item in batch.items if item.seq is first]
        assert len(decodes) == 1 and decodes[0].num_tokens == 1, "the decode runs every step"
        assert sum(item.num_tokens for item in batch.items if item.is_prefill) <= 8
        finish_step(scheduler, batch)
        first.tokens.append(99)
        steps += 1
    assert steps == 8, "the budget is used in full"


def test_the_decoding_budget_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(prefill_budget_while_decoding=0)
