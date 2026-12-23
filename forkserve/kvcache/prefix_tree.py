"""Exact-token prefix tree with an LRU heap of reclaimable leaves."""

import heapq
from dataclasses import dataclass, field


def chain_hash(parent: int, tokens: tuple[int, ...]) -> int:
    """Name a block by its whole path: its parent's chain and its own tokens."""
    return hash((parent, tokens))


@dataclass(eq=False)
class PrefixNode:
    """A sealed block and its exact edge from its parent.

    `owner` is the sequence that sealed it, until any other sequence uses it; then it is None.
    Only blocks a sequence made and used alone are its private blocks. `chain` names the whole
    path to the block (see chain_hash), so equal tokens on different paths have different chains.
    """

    block: int
    tokens: tuple[int, ...]
    parent: "PrefixNode | None"
    last_access: float
    children: dict[tuple[int, ...], "PrefixNode"] = field(default_factory=dict)
    version: int = 0
    owner: str | None = None
    chain: int = 0


class PrefixTree:
    """Index sealed blocks in both directions and queue only unclaimed leaves."""

    def __init__(self) -> None:
        self.root = PrefixNode(-1, (), None, 0.0)
        self._blocks: dict[int, PrefixNode] = {}
        self._heap: list[tuple[float, int, int, PrefixNode]] = []
        self._serial = 0
        self._cached: set[int] = set()

    def touch(self, node: PrefixNode, when: float) -> None:
        """Refresh recency and invalidate older heap entries."""
        node.last_access = when
        self.update(node)

    def update(self, node: PrefixNode) -> None:
        """Refresh leaf eligibility after a claim or child change."""
        node.version += 1
        if node.block in self._cached and not node.children:
            self._serial += 1
            heapq.heappush(self._heap, (node.last_access, self._serial, node.version, node))
        if len(self._heap) > 4 * len(self._blocks) + 32:
            self.rebuild()

    def rebuild(self) -> None:
        """Bound stale heap entries without changing LRU order."""
        self._heap.clear()
        for node in self._blocks.values():
            if node.block in self._cached and not node.children:
                self._serial += 1
                self._heap.append((node.last_access, self._serial, node.version, node))
        heapq.heapify(self._heap)

    def insert(
        self,
        parent: PrefixNode,
        tokens: tuple[int, ...],
        block: int,
        when: float,
        owner: str | None = None,
    ) -> PrefixNode:
        """Seal a new edge; callers handle an existing edge as a deduplication."""
        if tokens in parent.children or block in self._blocks:
            raise ValueError("duplicate edge or block")
        node = PrefixNode(block, tokens, parent, when, owner=owner)
        node.chain = chain_hash(parent.chain, tokens)
        parent.children[tokens] = node
        self._blocks[block] = node
        self.update(parent)
        return node

    def set_cached(self, node: PrefixNode, cached: bool) -> None:
        """Track whether a sealed block has no claims."""
        if cached:
            self._cached.add(node.block)
        else:
            self._cached.discard(node.block)
        self.update(node)

    def evict_node(self) -> PrefixNode:
        """Remove the oldest eligible leaf, expose its parent when appropriate, and return it."""
        while self._heap:
            _, _, version, node = heapq.heappop(self._heap)
            if (
                self._blocks.get(node.block) is node
                and node.block in self._cached
                and not node.children
                and node.version == version
            ):
                parent = node.parent
                if parent is None:
                    raise RuntimeError("cannot evict root")
                del parent.children[node.tokens]
                del self._blocks[node.block]
                self._cached.remove(node.block)
                self.update(parent)
                return node
        raise RuntimeError("no evictable leaf")

    def remove(self, node: PrefixNode) -> list[PrefixNode]:
        """Remove a node and everything below it, and return them. All must be cached."""
        subtree, stack = [], [node]
        while stack:
            current = stack.pop()
            subtree.append(current)
            stack.extend(current.children.values())
        if any(n.block not in self._cached for n in subtree):
            raise ValueError("cannot remove a block that is in use")
        parent = node.parent
        if parent is None:
            raise ValueError("cannot remove the root")
        del parent.children[node.tokens]
        for current in subtree:
            del self._blocks[current.block]
            self._cached.remove(current.block)
        self.update(parent)
        return subtree

    def node_for_block(self, block: int) -> PrefixNode | None:
        """Find a sealed block in constant time."""
        return self._blocks.get(block)

    def num_cached(self) -> int:
        """Count cached nodes at all depths."""
        return len(self._cached)

    def is_cached(self, block: int) -> bool:
        """Check whether a block is cached."""
        return block in self._cached

    def nodes(self) -> tuple[PrefixNode, ...]:
        """Snapshot nodes for invariant checks."""
        return tuple(self._blocks.values())

    def queued_leaves(self) -> set[int]:
        """Return the valid heap entries for invariant checks."""
        return {
            node.block
            for _, _, version, node in self._heap
            if self._blocks.get(node.block) is node
            and node.version == version
            and node.block in self._cached
            and not node.children
        }
