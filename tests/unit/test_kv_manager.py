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
    manager.release(c)
    manager.mark_cold("c")
    assert manager._evict_one() == c_block
    assert manager._evict_one() == b_block
    assert manager._evict_one() == a_block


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


def cold_tokens(manager: KVCacheManager) -> set[tuple[int, ...]]:
    return {node.tokens for node in manager.tree.nodes() if node.last_access == float("-inf")}


def test_mark_cold_marks_only_blocks_the_sequence_made_alone() -> None:
    manager = KVCacheManager(8, 2)
    seq = make_computed(manager, "a", [1, 2, 3, 4, 5, 6])
    manager.release(seq)
    manager.mark_cold("a")
    assert cold_tokens(manager) == {(1, 2), (3, 4), (5, 6)}
    manager.check_invariants()


def test_a_prompt_cached_by_others_never_goes_cold() -> None:
    """A system prompt left by finished requests stays warm when a session on it is deleted."""
    manager = KVCacheManager(8, 2)
    manager.release(make_computed(manager, "request", [1, 2, 3, 4]))
    session = Sequence("s", [1, 2, 3, 4, 5, 6], 0, [], SamplingParams())
    assert manager.attach_prefix(session) == 4
    assert manager.reserve(session, 2)
    session.num_computed = 6
    manager.commit_full_blocks(session)
    manager.release(session)
    manager.mark_cold("s")
    assert cold_tokens(manager) == {(5, 6)}
    manager.check_invariants()


def test_a_sibling_with_identical_tokens_keeps_its_blocks_warm() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2])
    children = manager.fork(parent, 2, 2, "g")
    for child in children:
        child.tokens += [3, 4]
        assert manager.reserve(child, 2)
        child.num_computed = 4
        manager.commit_full_blocks(child)
    for seq in (parent, *children):
        manager.release(seq)  # all parked
    manager.mark_cold(children[0].seq_id)
    assert cold_tokens(manager) == set(), "the other child computed the same block"
    manager.check_invariants()


def test_a_parked_child_keeps_the_prefix_it_was_forked_from() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    child = manager.fork(parent, 4, 1, "g")[0]
    manager.release(child)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == set()


def test_reattaching_its_own_blocks_keeps_them_private() -> None:
    manager = KVCacheManager(8, 2)
    seq = make_computed(manager, "s", [1, 2, 3, 4])
    manager.release(seq)  # parked
    assert manager.attach_prefix(seq) == 4
    manager.release(seq)
    manager.mark_cold("s")
    assert cold_tokens(manager) == {(1, 2), (3, 4)}


def test_a_child_forked_from_a_parked_parent_keeps_the_prefix_warm() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4, 5, 6])
    manager.release(parent)  # parked: it holds no blocks, so the child receives none
    manager.fork(parent, 6, 1, "g")
    manager.mark_cold("p")
    assert cold_tokens(manager) == set(), "the child will need these blocks"


def test_a_branch_left_behind_by_truncation_does_not_stop_the_marking() -> None:
    manager = KVCacheManager(8, 2)
    seq = make_computed(manager, "s", [1, 2, 3, 4, 5, 6])
    manager.truncate(seq, 2)
    seq.tokens += [7, 8]
    assert manager.reserve(seq, 2)
    seq.num_computed = 4
    manager.commit_full_blocks(seq)
    manager.release(seq)
    manager.mark_cold("s")
    assert cold_tokens(manager) == {(1, 2), (3, 4), (5, 6), (7, 8)}
    manager.check_invariants()


def test_blocks_a_parent_seals_after_a_fork_are_shared_with_the_child() -> None:
    """Forked mid-prefill: the parent seals the rest of the shared prefix later."""
    manager = KVCacheManager(8, 2)
    parent = Sequence("p", [1, 2, 3, 4, 5, 6], 0, [], SamplingParams())
    assert manager.reserve(parent, 2)
    parent.num_computed = 2
    manager.commit_full_blocks(parent)
    manager.fork(parent, 6, 1, "g")  # the child shares all 6 tokens, of which 2 are computed
    assert manager.reserve(parent, 4)
    parent.num_computed = 6
    manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == set(), "the child will attach (3, 4) and (5, 6)"


def test_blocks_a_child_computes_inside_the_forked_prefix_are_shared() -> None:
    """Forked before anything was computed: whoever computes the prefix computes it for all."""
    manager = KVCacheManager(8, 2)
    parent = Sequence("p", [1, 2, 3, 4, 5, 6], 0, [], SamplingParams())
    child = manager.fork(parent, 6, 2, "g")[0]
    assert manager.reserve(child, 6)
    child.num_computed = 6
    manager.commit_full_blocks(child)
    manager.release(child)
    manager.mark_cold(child.seq_id)
    assert cold_tokens(manager) == set(), "the parent and the other child need them"


def test_truncating_below_the_fork_point_makes_new_blocks_private_again() -> None:
    manager = KVCacheManager(10, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4, 5, 6])
    manager.fork(parent, 6, 1, "g")  # the child holds all three blocks
    manager.truncate(parent, 4)
    parent.tokens += [9, 9]
    assert manager.reserve(parent, 2)
    parent.num_computed = 6
    manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == {(9, 9)}


def test_a_branch_abandoned_below_a_shared_block_goes_cold() -> None:
    """Tree search: fork, try a continuation, truncate back to the fork point, try another."""
    manager = KVCacheManager(10, 2)
    parent = make_computed(manager, "p", [1, 2])
    manager.fork(parent, 2, 1, "g")
    for tail in ([3, 4], [5, 6]):
        manager.truncate(parent, 2)
        parent.tokens += tail
        assert manager.reserve(parent, 2)
        parent.num_computed = 4
        manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == {(3, 4), (5, 6)}
    manager.check_invariants()


def test_marking_a_long_session_cold_takes_linear_time() -> None:
    import time

    manager = KVCacheManager(4100, 1)
    seq = make_computed(manager, "s", list(range(4000)))
    manager.release(seq)
    start = time.perf_counter()
    manager.mark_cold("s")
    assert time.perf_counter() - start < 0.2, "4,000 blocks; a quadratic walk takes seconds"
    assert len(cold_tokens(manager)) == 4000


def test_a_rebuilt_cache_remembers_fork_points() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    child = manager.fork(parent, 4, 1, "g")[0]
    rebuilt = KVCacheManager(8, 2)
    rebuilt.adopt_fork_points(manager, keep={"p", child.seq_id})  # both outlive the rebuild
    redone = Sequence(child.seq_id, child.tokens.copy(), 0, [], SamplingParams())
    assert rebuilt.reserve(redone, 4)
    redone.num_computed = 4
    rebuilt.commit_full_blocks(redone)
    rebuilt.release(redone)
    rebuilt.mark_cold(child.seq_id)
    assert cold_tokens(rebuilt) == set(), "the parent shares these tokens"


def test_a_rebuilt_cache_forgets_fork_points_of_sequences_that_ended() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    manager.fork(parent, 4, 3, "g", ["c1", "c2", "c3"])
    rebuilt = KVCacheManager(8, 2)
    rebuilt.adopt_fork_points(manager, keep={"c1", "c2"})
    assert rebuilt.families.members() == {"c1", "c2"}
    rebuilt.forget("c2")
    assert not rebuilt.families, "c1 alone has nobody to share the fork with"


def test_regrowing_the_forked_tokens_after_truncating_keeps_them_shared() -> None:
    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    child = manager.fork(parent, 4, 1, "g")[0]
    manager.release(child)  # parked: it holds no blocks and will need these tokens again
    manager.truncate(parent, 2)
    while manager.num_evictable_blocks():
        manager._evict_one()
    parent.tokens.extend([3, 4])  # the same tokens again, as greedy decoding would give
    assert manager.reserve(parent, 2)
    parent.num_computed = 4
    manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == set(), "the parked child continues from (3, 4)"


def test_blocks_stop_being_recorded_as_private_once_shared_evicted_or_removed() -> None:
    manager = KVCacheManager(12, 2)
    seq = make_computed(manager, "a", [1, 2, 3, 4, 5, 6, 7, 8])
    other = Sequence("b", [1, 2, 9, 9], 0, [], SamplingParams())
    manager.attach_prefix(other)  # shares (1, 2)
    manager.check_invariants()
    manager.release(seq)
    big = Sequence("c", list(range(100, 118)), 0, [], SamplingParams())
    assert manager.reserve(big, 18)  # 9 blocks, one more than are free: evicts (7, 8)
    manager.release(big)
    manager.check_invariants()
    manager.discard({_block(manager, (5, 6))})
    manager.check_invariants()
    assert {node.tokens for node in manager._sealed.get("a", ())} == {(3, 4)}


def _block(manager: KVCacheManager, tokens: tuple[int, ...]) -> int:
    return next(node.block for node in manager.tree.nodes() if node.tokens == tokens)


def test_private_records_stay_bounded_for_a_session_that_keeps_truncating() -> None:
    manager = KVCacheManager(24, 2)
    seq = make_computed(manager, "s", [1, 2])
    for round_ in range(200):
        grown = [round_ * 100 + i for i in range(16)]
        seq.tokens.extend(grown)
        assert manager.reserve(seq, len(grown))
        seq.num_computed = len(seq.tokens)
        manager.commit_full_blocks(seq)
        manager.truncate(seq, 2)
    assert len(manager._sealed["s"]) <= len(manager.tree.nodes())
    manager.check_invariants()


def test_a_block_is_shared_only_when_its_whole_path_was_forked() -> None:
    manager = KVCacheManager(16, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4, 5, 6, 7, 8])
    manager.release(manager.fork(parent, 8, 1, "g")[0])
    manager.truncate(parent, 2)
    parent.tokens.extend([9, 9, 5, 6, 7, 8])  # differs in one block, then the same tokens again
    assert manager.reserve(parent, 6)
    parent.num_computed = 8
    manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == {(9, 9), (5, 6), (7, 8)}, "no fork reaches (5, 6) after (9, 9)"


def test_an_earlier_fork_stays_shared_after_a_later_one() -> None:
    manager = KVCacheManager(6, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    manager.release(manager.fork(parent, 4, 1, "g", ["c1"])[0])  # parked; needs (3, 4) again
    manager.truncate(parent, 2)
    parent.tokens.extend([7, 8])
    assert manager.reserve(parent, 2)
    parent.num_computed = 4
    manager.commit_full_blocks(parent)
    manager.fork(parent, 4, 1, "g", ["c2"])
    manager.truncate(parent, 2)
    big = Sequence("big", list(range(100, 108)), 0, [], SamplingParams())
    assert manager.reserve(big, 8)  # evicts c1's (3, 4)
    manager.release(big)
    parent.tokens.extend([3, 4])
    assert manager.reserve(parent, 2)
    parent.num_computed = 4
    manager.commit_full_blocks(parent)
    manager.release(parent)
    manager.mark_cold("p")
    assert cold_tokens(manager) == set(), "c1 continues from (3, 4)"
    manager.check_invariants()


def test_a_fork_family_shares_one_record() -> None:
    manager = KVCacheManager(260, 2)
    parent = make_computed(manager, "p", list(range(400)))
    children = [manager.fork(parent, 400, 1, "g")[0] for _ in range(50)]
    assert manager.families.size("p") == 200, "one path per forked block in the family"
    assert all(manager.families.size(child.seq_id) == 200 for child in children)


def test_a_sequence_can_go_on_after_being_marked_cold() -> None:
    manager = KVCacheManager(8, 2)
    seq = make_computed(manager, "s", [1, 2, 3, 4])
    manager.release(seq)
    manager.mark_cold("s")
    seq.tokens.extend([5, 6])  # what the property test found: the same id computes again
    assert manager.reserve(seq, 6)
    seq.num_computed = 6
    manager.commit_full_blocks(seq)
    manager.check_invariants()
    manager.release(seq)
    manager.mark_cold("s")
    assert cold_tokens(manager) == {(1, 2), (3, 4), (5, 6)}


def test_fork_records_end_with_the_forks() -> None:
    """A long-lived session forked again and again must not keep every fork's paths."""
    manager = KVCacheManager(64, 2)
    base = make_computed(manager, "base", list(range(32)))
    for round_ in range(100):
        child = manager.fork(base, 32, 1, "g")[0]
        child.tokens.extend([1000 + round_] * 8)
        grandchild = manager.fork(child, len(child.tokens), 1, "g")[0]
        assert manager.families.size("base") > 16
        for seq in (grandchild, child):
            manager.release(seq)
            manager.forget(seq.seq_id)
    assert manager.families.size("base") == 0
    manager.check_invariants()


def test_a_name_can_be_used_again_after_it_is_forgotten() -> None:
    manager = KVCacheManager(8, 2)
    manager.release(make_computed(manager, "a", [1, 2]))
    manager.forget("a")
    make_computed(manager, "a", [3, 4])
    manager.check_invariants()


def test_forks_record_nothing_without_a_prefix_cache() -> None:
    manager = KVCacheManager(8, 2, enable_prefix_cache=False)
    manager.fork(make_computed(manager, "p", [1, 2, 3, 4]), 4, 2, "g")
    assert not manager.families


def test_siblings_keep_sharing_after_their_parent_ends() -> None:
    manager = KVCacheManager(16, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4, 5, 6, 7, 8])
    first = manager.fork(parent, 8, 1, "g", ["c1"])[0]
    first.tokens.extend([9, 9])
    manager.fork(parent, 8, 1, "g", ["c2"])
    manager.release(parent)
    manager.forget("p")
    assert manager.families.members() == {"c1", "c2"}
    assert manager.families.size("c1") == 4, "the prefix they both hold, not c1's own (9, 9)"
    manager.check_invariants()


def test_a_grandparent_and_grandchild_keep_sharing_when_the_middle_ends() -> None:
    manager = KVCacheManager(16, 2)
    base = make_computed(manager, "b", [1, 2, 3, 4])
    middle = manager.fork(base, 4, 1, "g", ["m"])[0]
    middle.tokens.extend([5, 6])
    manager.fork(middle, 6, 1, "g", ["gc"])
    manager.release(middle)
    manager.forget("m")
    assert manager.families.members() == {"b", "gc"}
    assert manager.families.size("b") == 2, "(1, 2) and (3, 4); only gc has (5, 6)"
    manager.check_invariants()


def test_a_lone_sibling_keeps_sharing_with_a_fork_that_outlives_their_parent() -> None:
    manager = KVCacheManager(16, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    manager.fork(parent, 4, 1, "g", ["c1"])
    manager.fork(parent, 4, 2, "g", ["c2", "c3"])
    manager.release(parent)
    manager.forget("p")
    assert manager.families.members() == {"c1", "c2", "c3"}
    assert manager.families.size("c1") == 2, "c1 still shares the prefix with c2 and c3"
    manager.check_invariants()


def test_a_grandparent_keeps_sharing_when_the_middle_forked_several_at_once() -> None:
    manager = KVCacheManager(16, 2)
    base = make_computed(manager, "b", [1, 2, 3, 4])
    middle = manager.fork(base, 4, 1, "g", ["m"])[0]
    middle.tokens.extend([5, 6])
    manager.fork(middle, 6, 2, "g", ["gc1", "gc2"])
    manager.release(middle)
    manager.forget("m")
    assert manager.families.members() == {"b", "gc1", "gc2"}
    assert manager.families.size("b") == 3, "(1, 2), (3, 4) with b; (5, 6) between gc1 and gc2"
    manager.check_invariants()


def test_fork_rejects_names_that_are_still_remembered() -> None:
    import pytest

    manager = KVCacheManager(16, 2)
    parent = make_computed(manager, "p", [1, 2, 3, 4])
    manager.release(manager.fork(parent, 4, 1, "g", ["c1"])[0])  # parked: not live, still known
    for taken in ("c1", "p"):
        with pytest.raises(ValueError, match="child ids"):
            manager.fork(parent, 4, 1, "g", [taken])
    manager.check_invariants()


def test_forgetting_a_parent_of_many_live_forks_is_fast() -> None:
    import time

    manager = KVCacheManager(8, 2)
    parent = make_computed(manager, "p", [1, 2])
    children = [manager.fork(parent, 2, 1, "g")[0] for _ in range(20_000)]
    start = time.perf_counter()
    for child in reversed(children):  # newest first: the worst order for a list
        manager.release(child)
        manager.forget(child.seq_id)
    assert time.perf_counter() - start < 1.0, "each forget scanned every fork of the parent"
    assert not manager.families.members() - {"p"}
