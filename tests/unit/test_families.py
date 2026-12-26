"""Fork records: who still shares which paths after sequences end."""

from forkserve.kvcache.families import ForkFamilies


def test_a_grandparent_keeps_sharing_when_the_middle_ends_with_every_fork_alive() -> None:
    families = ForkFamilies()
    families.record("b", ["m", "x"], [1, 2])
    families.record("m", ["g1", "g2"], [1, 2, 3])
    families.forget("m")
    families.forget("x")
    assert families.members() == {"b", "g1", "g2"}
    assert families.shares("b", 1) and families.shares("b", 2)
    families.check()


def test_rewinding_a_session_again_and_again_keeps_the_records_small() -> None:
    families = ForkFamilies()
    families.record("t0", ["b", "c"], range(8))
    sizes = []
    for step in range(50):
        families.record(f"t{step}", [f"t{step + 1}"], range(8))
        families.forget(f"t{step}")
        families.check()
        sizes.append((families.records("b"), families.stored_paths()))
    assert families.members() == {"b", "c", "t50"}
    assert sizes[-1] == sizes[0] == (2, 16), "b's own fork and one link, 8 paths each"


def test_a_sequence_with_one_fork_still_alive_leaves_it_alone() -> None:
    families = ForkFamilies()
    families.record("p", ["a", "b"], [1, 2])
    families.forget("p")
    assert families.members() == {"a", "b"}
    assert families.records("a") == 1 and families.stored_paths() == 2
    families.check()


def test_a_lone_survivor_with_nothing_in_common_is_dropped() -> None:
    families = ForkFamilies()
    families.record("p", ["a"], [1, 2])
    families.record("p", ["b", "c"], [3])
    families.forget("p")
    assert families.members() == {"b", "c"}
    assert not families.shares("b", 1)
    families.check()


def test_paths_only_one_survivor_holds_are_not_kept() -> None:
    families = ForkFamilies()
    families.record("p", ["a"], [1, 2])
    families.record("p", ["b"], [1])
    families.forget("p")
    assert families.members() == {"a", "b"}
    assert families.size("a") == 1, "only path 1 is held by both"
    families.check()


def test_a_rolling_tree_of_rewound_forks_keeps_the_records_small() -> None:
    families = ForkFamilies()
    fresh = iter(range(1000, 10**6))
    base = list(range(8))
    paths = {name: base + [next(fresh) for _ in range(4)] for name in ("a", "b")}
    families.record("r", ["a", "b"], base)
    families.forget("r")
    order = ["a", "b"]
    for step in range(200):
        parent = order.pop(0)
        children = [f"k{step}a", f"k{step}b"]
        families.record(parent, children, paths.pop(parent))
        for child in children:  # each child rewinds to the shared base and writes its own tokens
            paths[child] = base + [next(fresh) for _ in range(4)]
        families.forget(parent)
        order += children
        if len(order) > 3:
            families.forget(order.pop(0))
        families.check()
    assert families.stored_paths() <= 3 * 12, "a few forks of at most 12 paths each"


def test_a_link_survives_when_the_member_it_was_made_through_ends() -> None:
    families = ForkFamilies()
    families.record("p", ["a", "b"], [1, 2])
    families.record("p", ["c", "d"], [1, 2])
    families.forget("p")  # links a (for a, b) with c (for c, d)
    families.forget("a")
    assert families.members() == {"b", "c", "d"}
    assert all(families.shares(name, 1) for name in ("b", "c", "d"))
    families.check()
