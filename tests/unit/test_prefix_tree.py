from forkserve.kvcache.prefix_tree import PrefixTree


def test_cached_parent_becomes_evictable() -> None:
    tree = PrefixTree()
    parent = tree.insert(tree.root, (1,), 0, 1)
    child = tree.insert(parent, (2,), 1, 2)
    tree.set_cached(parent, True)
    tree.set_cached(child, True)
    assert tree.evict_node().block == 1
    assert tree.evict_node().block == 0


def test_lru_touch_and_stale_entries() -> None:
    tree = PrefixTree()
    first = tree.insert(tree.root, (1,), 0, 1)
    second = tree.insert(tree.root, (2,), 1, 2)
    tree.set_cached(first, True)
    tree.set_cached(second, True)
    for i in range(200):
        tree.touch(first, 3 + i)
    assert tree.queued_leaves() == {0, 1}
    assert tree.evict_node().block == 1
    assert tree.evict_node().block == 0


def test_child_invalidates_cached_parent_leaf() -> None:
    tree = PrefixTree()
    parent = tree.insert(tree.root, (1,), 0, 0)
    tree.set_cached(parent, True)
    child = tree.insert(parent, (2,), 1, 1)
    tree.set_cached(child, True)
    assert tree.queued_leaves() == {1}
    assert tree.evict_node().block == 1
    assert tree.queued_leaves() == {0}
