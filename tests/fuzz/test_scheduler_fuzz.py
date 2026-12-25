"""Model-free randomized scheduling with tiny pools and real cache ownership."""

import random

import pytest

from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.kvcache.manager import KVCacheManager
from forkserve.sched.scheduler import Scheduler, SchedulerConfig


@pytest.mark.parametrize("seed", range(10))
def test_scheduler_random_workload(seed: int) -> None:
    rng = random.Random(seed)
    kv = KVCacheManager(12, 4)
    cap = None if seed < 5 else rng.choice([1, 4, 6])  # also cap prompts while decoding
    scheduler = Scheduler(kv, SchedulerConfig(12, 4, 8, prefill_budget_while_decoding=cap))
    goals: dict[str, int] = {}
    counter = 0
    for step in range(2000):
        if step < 1800 and rng.random() < 0.25 and len(goals) < 12:
            name = str(counter)
            counter += 1
            item = Sequence(
                name,
                [rng.randrange(8) for _ in range(rng.randrange(1, 13))],
                0,
                [],
                SamplingParams(),
            )
            scheduler.add(item)
            goals[name] = rng.randrange(1, 4)
        if step < 1800 and scheduler.running and len(goals) < 12 and rng.random() < 0.035:
            parent = rng.choice(scheduler.running)
            child = kv.fork(
                parent, rng.randrange(1, len(parent.tokens) + 1), 1, f"group-{parent.seq_id}"
            )[0]
            scheduler.add(child)
            goals[child.seq_id] = rng.randrange(1, 4)
        if goals and rng.random() < 0.015:
            item = rng.choice(scheduler.running + scheduler.waiting)
            scheduler.remove(item)
            kv.release(item)
            del goals[item.seq_id]
        if scheduler.has_work():
            batch = scheduler.schedule()
            completed = []
            for item in batch.items:
                if item.seq.next_position + item.num_tokens == len(item.seq.tokens):
                    goals[item.seq.seq_id] -= 1
                    if goals[item.seq.seq_id] == 0:
                        completed.append(item.seq.seq_id)
            scheduler.on_step_done(batch, completed)
            kv.pending_copies()
            for item in batch.items:
                if item.seq.seq_id in completed:
                    kv.release(item.seq)
                    del goals[item.seq.seq_id]
                elif item.seq.num_computed == len(item.seq.tokens):
                    item.seq.tokens.append(rng.randrange(8))
        kv.check_invariants()
    assert not goals
