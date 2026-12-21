from forkserve.engine.sequence import SamplingParams, Sequence
from forkserve.kvcache.manager import KVCacheManager


def test_fork_sealed_tail_is_copied() -> None:
    manager = KVCacheManager(4, 2)
    parent = Sequence("p", [1, 2], 0, [], SamplingParams())
    assert manager.reserve(parent, 2)
    parent.num_computed = 2
    manager.commit_full_blocks(parent)
    child = manager.fork(parent, 1, 1, "g")[0]
    manager.release(parent)
    child.tokens.append(3)
    assert manager.reserve(child, 1)
    assert manager.pending_copies() == [(0, 1, 1)]
    assert manager.peek_prefix([1, 2]) == 2


def make_computed(manager: KVCacheManager, name: str, tokens: list[int]) -> Sequence:
    seq = Sequence(name, tokens.copy(), 0, [], SamplingParams())
    assert manager.reserve(seq, len(tokens))
    seq.num_computed = len(tokens)
    manager.commit_full_blocks(seq)
    return seq


def test_truncated_sealed_tail_and_invariant() -> None:
    manager = KVCacheManager(4, 2)
    seq = make_computed(manager, "s", [1, 2])
    manager.truncate(seq, 1)
    seq.tokens.append(9)
    manager.check_invariants()
    assert manager.reserve(seq, 1)
    assert manager.pending_copies() == [(0, 1, 1)]
    seq.num_computed += 1
    manager.commit_full_blocks(seq)
    assert manager.peek_prefix([1, 2]) == 2
    manager.check_invariants()


def test_dedupe_attach_and_key() -> None:
    manager = KVCacheManager(8, 2)
    a = Sequence("a", [1, 2, 3, 4], 0, [], SamplingParams())
    b = Sequence("b", a.tokens.copy(), 0, [], SamplingParams())
    assert manager.next_block_key(a) == manager.next_block_key(b)
    assert manager.reserve(a, 2)
    assert manager.reserve(b, 2)
    a.num_computed = b.num_computed = 2
    manager.commit_full_blocks(a)
    manager.commit_full_blocks(b)
    assert a.block_table == b.block_table
    assert manager.stats().dedupes == 1
    assert manager.reserve(a, 2)
    a.num_computed = 4
    manager.commit_full_blocks(a)
    assert manager.attach_prefix(b) == 2
    assert b.is_replay
    manager.check_invariants()


def test_failure_does_not_evict_or_change_sequence() -> None:
    manager = KVCacheManager(2, 2)
    cached = make_computed(manager, "a", [1, 2])
    manager.release(cached)
    held = make_computed(manager, "b", [3, 4])
    held.tokens.extend([5, 6, 7, 8])
    before = (manager.stats(), held.block_table.copy(), manager.peek_prefix([1, 2]))
    assert not manager.reserve(held, 4)
    assert (manager.stats(), held.block_table, manager.peek_prefix([1, 2])) == before
    manager.check_invariants()


def test_disabled_cache_and_copy() -> None:
    manager = KVCacheManager(4, 2, False)
    parent = make_computed(manager, "p", [1, 2])
    child = manager.fork(parent, 1, 1, "g")[0]
    child.tokens.append(3)
    assert manager.next_block_key(child) is None
    assert manager.reserve(child, 1)
    assert len(manager.pending_copies()) == 1
    child.num_computed += 1
    manager.commit_full_blocks(child)
    assert manager.peek_prefix([1, 2]) == 0
    manager.release(parent)
    manager.release(child)
    assert manager.num_free_blocks() == 4
    manager.check_invariants()


def test_release_and_fork_refresh_recency_and_cold_first() -> None:
    now = [1.0]
    manager = KVCacheManager(5, 1, clock=lambda: now[0])
    a = make_computed(manager, "a", [1])
    b = make_computed(manager, "b", [2])
    a_block, b_block = a.block_table[0], b.block_table[0]
    manager.release(b)
    now[0] = 5
    child = manager.fork(a, 1, 1, "g")[0]
    manager.release(a)
    manager.release(child)
    c = make_computed(manager, "c", [3])
    c_block = c.block_table[0]
    tokens = c.tokens.copy()
    manager.release(c)
    manager.mark_cold(tokens)
    assert manager.tree.evict() == c_block
    assert manager.tree.evict() == b_block
    assert manager.tree.evict() == a_block


def test_pending_copy_chain_has_original_source() -> None:
    manager = KVCacheManager(8, 4)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    child = manager.fork(parent, 2, 1, "g")[0]
    child.tokens.append(9)
    assert manager.reserve(child, 1)
    grandchild = manager.fork(child, 2, 1, "g")[0]
    grandchild.tokens.append(8)
    assert manager.reserve(grandchild, 1)
    copies = manager.pending_copies()
    assert len(copies) == 2
    assert copies[0][0] == copies[1][0] == parent.block_table[0]
    assert copies[0][1] != copies[1][1]


def test_fork_ids_survive_release() -> None:
    manager = KVCacheManager(4, 2)
    parent = make_computed(manager, "p", [1, 2])
    first = manager.fork(parent, 1, 1, "g")[0]
    manager.release(parent)
    second = manager.fork(parent, 1, 1, "g")[0]
    assert (first.seq_id, second.seq_id) == ("p.1", "p.2")
    manager.release(first)
    manager.check_invariants()


def test_mark_cold_keeps_the_part_shared_with_family() -> None:
    manager = KVCacheManager(8, 2)
    seq = make_computed(manager, "a", [1, 2, 3, 4, 5, 6])
    manager.release(seq)
    manager.mark_cold([1, 2, 3, 4, 5, 6], keep=3)
    cold = {node.tokens for node in manager.tree.nodes() if node.last_access == float("-inf")}
    assert cold == {(5, 6)}, "block (3, 4) holds token 3, which the family still uses"
    manager.check_invariants()
