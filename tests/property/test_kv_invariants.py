from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.kvcache.manager import KVCacheManager


class CacheMachine(RuleBasedStateMachine):
    @initialize(size=st.sampled_from([1, 2, 4]), blocks=st.integers(8, 24))
    def setup_cache(self, size: int, blocks: int) -> None:
        self.size = size
        self.kv = KVCacheManager(blocks, size)
        self.seqs: list[Sequence] = []
        self.slots: dict[tuple[int, int], int] = {}
        self.serial = 0

    def pick(self, index: int) -> Sequence | None:
        return self.seqs[index % len(self.seqs)] if self.seqs else None

    @rule(tokens=st.lists(st.integers(0, 3), min_size=1, max_size=8))
    def create(self, tokens: list[int]) -> None:
        self.serial += 1
        self.seqs.append(Sequence(f"s{self.serial}", tokens, 0, [], SamplingParams()))

    @rule(index=st.integers(0, 100), token=st.integers(0, 3))
    def append(self, index: int, token: int) -> None:
        seq = self.pick(index)
        if seq is not None and len(seq.tokens) < 20:
            seq.tokens.append(token)

    @rule(index=st.integers(0, 100), count=st.integers(1, 8))
    def compute(self, index: int, count: int) -> None:
        seq = self.pick(index)
        if seq is None or seq.is_replay:
            return
        count = min(count, len(seq.tokens) - seq.num_computed)
        if not count:
            return
        before = (
            self.kv.stats(),
            list(seq.block_table),
            seq.num_computed,
            [(n.block, n.tokens, n.last_access) for n in self.kv.tree.nodes()],
        )
        if not self.kv.reserve(seq, count):
            after = (
                self.kv.stats(),
                list(seq.block_table),
                seq.num_computed,
                [(n.block, n.tokens, n.last_access) for n in self.kv.tree.nodes()],
            )
            assert before == after
            return
        copies = self.kv.pending_copies()
        assert len({dst for _, dst, _ in copies}) == len(copies)
        sources = [(src, dst, [self.slots[src, i] for i in range(n)]) for src, dst, n in copies]
        for _, dst, values in sources:
            for i, value in enumerate(values):
                self.slots[dst, i] = value
        for pos in range(seq.num_computed, seq.num_computed + count):
            block = seq.block_table[pos // self.size]
            assert self.kv.refcount(block) == 1, "write to shared block"
            assert self.kv.tree.node_for_block(block) is None, "write to sealed block"
            self.slots[block, pos % self.size] = seq.tokens[pos]
        seq.num_computed += count
        self.kv.commit_full_blocks(seq)

    @rule(token=st.integers(0, 3))
    def rewrite_sealed_tail(self, token: int) -> None:
        if self.size == 1:
            return
        self.create([token] * self.size)
        index = len(self.seqs) - 1
        seq = self.seqs[index]
        self.compute(index, self.size)
        if seq.num_computed != self.size:
            return
        self.kv.truncate(seq, self.size - 1)
        seq.tokens.append((token + 1) % 4)
        self.compute(index, 1)

    @rule(index=st.integers(0, 100), pos=st.integers(1, 20))
    def fork(self, index: int, pos: int) -> None:
        seq = self.pick(index)
        if seq is not None and len(self.seqs) < 30:
            free = self.kv.num_free_blocks()
            child = self.kv.fork(seq, min(pos, len(seq.tokens)), 1, "g")[0]
            assert self.kv.num_free_blocks() == free
            self.seqs.append(child)

    @rule(index=st.integers(0, 100), pos=st.integers(1, 20))
    def truncate(self, index: int, pos: int) -> None:
        seq = self.pick(index)
        if seq is not None:
            self.kv.truncate(seq, min(pos, len(seq.tokens)))

    @rule(index=st.integers(0, 100), cold=st.booleans())
    def release(self, index: int, cold: bool) -> None:
        seq = self.pick(index)
        if seq is not None:
            self.kv.release(seq)
            if cold:
                self.kv.mark_cold(seq.tokens, keep=len(seq.tokens) // 2)

    @rule(index=st.integers(0, 100))
    def attach(self, index: int) -> None:
        seq = self.pick(index)
        if seq is not None:
            self.kv.attach_prefix(seq)

    @invariant()
    def contents_and_bookkeeping(self) -> None:
        self.kv.check_invariants()
        for seq in self.seqs:
            for pos in range(seq.num_computed):
                block = seq.block_table[pos // self.size]
                assert self.slots[block, pos % self.size] == seq.tokens[pos]
        for node in self.kv.tree.nodes():
            assert tuple(self.slots[node.block, i] for i in range(self.size)) == node.tokens


TestCacheMachine = CacheMachine.TestCase
TestCacheMachine.settings = settings(max_examples=50, stateful_step_count=50, deadline=None)
