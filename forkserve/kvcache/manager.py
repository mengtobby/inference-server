"""Sequence claims, copy-on-write, and exact-token prefix reuse."""

import math
import time
import weakref
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, replace
from functools import partial

from forkserve.engine.sequence import SeqState, Sequence
from forkserve.kvcache.allocator import BlockAllocator
from forkserve.kvcache.prefix_tree import PrefixNode, PrefixTree


@dataclass(frozen=True)
class KVStats:
    """A snapshot of block ownership and cumulative cache operations."""

    num_blocks: int
    free: int
    cached: int
    referenced: int
    cow_copies: int
    evictions: int
    dedupes: int


class KVCacheManager:
    """Own cache bookkeeping; only the engine thread may mutate it."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_prefix_cache: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self.enable_prefix_cache, self.clock = enable_prefix_cache, clock
        self.allocator = BlockAllocator(num_blocks)
        self.tree = PrefixTree()
        self.live: dict[str, Sequence] = {}
        self._copies: list[tuple[int, int, int]] = []
        self._fork_ids: dict[str, tuple[int, list[weakref.ReferenceType[Sequence]]]] = {}
        self._cow = self._evictions = self._dedupes = 0

    def num_free_blocks(self) -> int:
        """Count blocks available without eviction."""
        return self.allocator.num_free()

    def num_evictable_blocks(self) -> int:
        """Count all cached blocks, including internal nodes."""
        return self.tree.num_cached()

    def refcount(self, block_id: int) -> int:
        """Return the number of claims on a block."""
        if block_id < 0 or block_id >= self.num_blocks:
            raise ValueError("invalid block")
        return self.allocator.refcount(block_id)

    def is_writable(self, block_id: int) -> bool:
        """Only an exclusively claimed, unsealed block may be written."""
        return self.refcount(block_id) == 1 and self.tree.node_for_block(block_id) is None

    def _claim(self, block: int) -> None:
        self.allocator.incref(block)
        node = self.tree.node_for_block(block)
        if node is not None:
            self.tree.set_cached(node, False)

    def _drop(self, block: int, cold: bool = False) -> None:
        node = self.tree.node_for_block(block)
        if node is not None and not cold:
            self.tree.touch(node, self.clock())
        if self.allocator.decref(block):
            return
        self._copies = [copy for copy in self._copies if copy[1] != block]
        node = self.tree.node_for_block(block)
        if node is None:
            self.allocator.release(block)
        else:
            if cold:
                node.last_access = -math.inf
            self.tree.set_cached(node, True)

    def _register(self, seq: Sequence) -> None:
        old = self.live.get(seq.seq_id)
        if old is not None and old is not seq:
            raise ValueError("duplicate sequence id")
        if seq.block_table:
            self.live[seq.seq_id] = seq
        else:
            self.live.pop(seq.seq_id, None)

    def _walk(self, tokens: list[int], start: PrefixNode, offset: int) -> list[PrefixNode]:
        nodes: list[PrefixNode] = []
        if not self.enable_prefix_cache:
            return nodes
        while offset + self.block_size <= len(tokens):
            key = tuple(tokens[offset : offset + self.block_size])
            child = start.children.get(key)
            if child is None:
                break
            nodes.append(child)
            start = child
            offset += self.block_size
        return nodes

    def match_prefix(self, tokens: list[int]) -> tuple[list[int], int]:
        """Claim the longest full-block prefix and refresh its recency."""
        nodes = self._walk(tokens, self.tree.root, 0)
        for node in nodes:
            self._claim(node.block)
            self.tree.touch(node, self.clock())
        return [node.block for node in nodes], len(nodes) * self.block_size

    def peek_prefix(self, tokens: list[int]) -> int:
        """Count matching tokens without changing claims or recency."""
        return len(self._walk(tokens, self.tree.root, 0)) * self.block_size

    def _parent(self, seq: Sequence) -> PrefixNode | None:
        if not self.enable_prefix_cache:
            return None
        if not seq.block_table:
            return self.tree.root
        node = self.tree.node_for_block(seq.block_table[-1])
        return node

    def attach_prefix(self, seq: Sequence) -> int:
        """Attach further sealed blocks only at a full-block boundary."""
        if seq.is_replay or seq.num_computed % self.block_size:
            return 0
        parent = self._parent(seq)
        if parent is None:
            return 0
        nodes = self._walk(seq.tokens, parent, seq.num_computed)
        for node in nodes:
            self._claim(node.block)
            self.tree.touch(node, self.clock())
            seq.block_table.append(node.block)
        gained = len(nodes) * self.block_size
        seq.num_computed += gained
        self._register(seq)
        return gained

    def next_block_key(self, seq: Sequence) -> Hashable | None:
        """Name the next complete block by its predecessor and exact tokens."""
        if seq.num_computed % self.block_size:
            return None
        parent = self._parent(seq)
        end = seq.num_computed + self.block_size
        if parent is None or end > len(seq.tokens):
            return None
        return parent, tuple(seq.tokens[seq.num_computed : end])

    def reserve(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Reserve every required block atomically, copying a protected tail."""
        if num_new_tokens < 0 or (
            not seq.is_replay and num_new_tokens > len(seq.tokens) - seq.num_computed
        ):
            raise ValueError("invalid token count")
        if seq.is_replay or num_new_tokens == 0:
            return True
        offset = seq.num_computed % self.block_size
        cow = bool(offset and not self.is_writable(seq.block_table[-1]))
        target = (seq.num_computed + num_new_tokens + self.block_size - 1) // self.block_size
        need = target - len(seq.block_table) + int(cow)
        if need > self.num_free_blocks() + self.num_evictable_blocks():
            return False
        while self.num_free_blocks() < need:
            block = self.tree.evict()
            self.allocator.release(block)
            self._evictions += 1
        if cow:
            src = seq.block_table[-1]
            dst = self.allocator.alloc()
            source = src
            for prior_src, prior_dst, copied in reversed(self._copies):
                if source == prior_dst:
                    if copied < offset:
                        raise RuntimeError("pending copy does not cover source prefix")
                    source = prior_src
            self._copies.append((source, dst, offset))
            seq.block_table[-1] = dst
            self._drop(src)
            self._cow += 1
        while len(seq.block_table) < target:
            seq.block_table.append(self.allocator.alloc())
        self._register(seq)
        return True

    def pending_copies(self) -> list[tuple[int, int, int]]:
        """Drain copies for the runner to read before any destination writes."""
        copies, self._copies = self._copies, []
        return copies

    def commit_full_blocks(self, seq: Sequence) -> None:
        """Seal newly computed full blocks and deduplicate identical edges."""
        if not self.enable_prefix_cache:
            self._register(seq)
            return
        full = seq.num_computed // self.block_size
        index = full
        while index and self.tree.node_for_block(seq.block_table[index - 1]) is None:
            index -= 1
        parent = (
            self.tree.root if index == 0 else self.tree.node_for_block(seq.block_table[index - 1])
        )
        if parent is None:
            raise RuntimeError("missing sealed predecessor")
        while index < full:
            block = seq.block_table[index]
            key = tuple(seq.tokens[index * self.block_size : (index + 1) * self.block_size])
            node = parent.children.get(key)
            if node is None:
                node = self.tree.insert(parent, key, block, self.clock())
            elif node.block != block:
                self._claim(node.block)
                seq.block_table[index] = node.block
                self._drop(block)
                self._dedupes += 1
            self.tree.touch(node, self.clock())
            parent = node
            index += 1
        self._register(seq)

    def fork(self, seq: Sequence, at_token: int, n: int, fork_group_id: str) -> list[Sequence]:
        """Share the computed prefix with children without allocating physical blocks."""
        if not 0 < at_token <= len(seq.tokens) or n < 1:
            raise ValueError("invalid fork")
        computed = min(at_token, seq.num_computed)
        blocks = seq.block_table[: (computed + self.block_size - 1) // self.block_size]
        children: list[Sequence] = []
        for _ in range(n):
            key = seq.seq_id
            previous = self._fork_ids.get(key)
            index = (previous[0] if previous is not None else 0) + 1
            child = Sequence(
                f"{seq.seq_id}.{index}",
                seq.tokens[:at_token],
                computed,
                blocks.copy(),
                replace(seq.params, stop_token_ids=seq.params.stop_token_ids.copy()),
                SeqState.WAITING,
                seq.seq_id,
                fork_group_id,
                seq.is_session,
                seq.last_access,
            )
            refs = previous[1] if previous is not None else []
            if not any(ref() is seq for ref in refs):
                refs.append(weakref.ref(seq, partial(self._prune_forks, key)))
            refs.append(weakref.ref(child, partial(self._prune_forks, key)))
            self._fork_ids[key] = (index, refs)
            for block in blocks:
                self._claim(block)
                node = self.tree.node_for_block(block)
                if node is not None:
                    self.tree.touch(node, self.clock())
            self._register(child)
            children.append(child)
        return children

    def _prune_forks(self, key: str, _ref: weakref.ReferenceType[Sequence]) -> None:
        entry = self._fork_ids.get(key)
        if entry is not None:
            refs = [ref for ref in entry[1] if ref() is not None]
            if refs:
                self._fork_ids[key] = (entry[0], refs)
            else:
                del self._fork_ids[key]

    def truncate(self, seq: Sequence, to_token: int) -> None:
        """Drop claims beyond the new end; a sealed tail stays protected."""
        if not 0 < to_token <= len(seq.tokens):
            raise ValueError("invalid truncation")
        seq.tokens = seq.tokens[:to_token]
        seq.num_computed = min(seq.num_computed, to_token)
        count = (seq.num_computed + self.block_size - 1) // self.block_size
        for block in seq.block_table[count:]:
            self._drop(block)
        seq.block_table = seq.block_table[:count]
        self._register(seq)

    def release(self, seq: Sequence, cold: bool = False) -> None:
        """Release every claim; cold newly cached blocks are evicted first."""
        for block in seq.block_table:
            self._drop(block, cold)
        seq.block_table = []
        seq.num_computed = 0
        self._register(seq)

    def num_reclaimable_by_release(self, seq: Sequence) -> int:
        """Count blocks whose final claim belongs to this sequence."""
        counts = Counter(seq.block_table)
        return sum(self.refcount(block) == count for block, count in counts.items())

    def stats(self) -> KVStats:
        """Return an immutable accounting snapshot."""
        free, cached = self.num_free_blocks(), self.num_evictable_blocks()
        return KVStats(
            self.num_blocks,
            free,
            cached,
            self.num_blocks - free - cached,
            self._cow,
            self._evictions,
            self._dedupes,
        )

    def check_invariants(self) -> None:
        """Check ownership, exact tree paths, and the cached leaf index."""
        counts: Counter[int] = Counter()
        for seq in self.live.values():
            assert (
                len(seq.block_table) == (seq.num_computed + self.block_size - 1) // self.block_size
            ), f"table length: {seq.seq_id}"
            parent = self.tree.root
            for i, block in enumerate(seq.block_table):
                counts[block] += 1
                node = self.tree.node_for_block(block)
                if node is not None:
                    assert node.parent is parent, f"tree parent: {seq.seq_id} block {block}"
                    start = i * self.block_size
                    end = min(start + self.block_size, seq.num_computed)
                    assert node.tokens[: end - start] == tuple(seq.tokens[start:end]), (
                        f"tree tokens: {seq.seq_id} block {block}"
                    )
                    parent = node
                elif self.enable_prefix_cache and (i + 1) * self.block_size <= seq.num_computed:
                    raise AssertionError(f"unsealed full block: {seq.seq_id} block {block}")
        for block in range(self.num_blocks):
            assert self.refcount(block) == counts[block], f"refcount: block {block}"
            free = self.allocator.is_free(block)
            cached = self.tree.is_cached(block)
            referenced = self.refcount(block) > 0
            assert sum((free, cached, referenced)) == 1, f"partition: block {block}"
        for parent in (self.tree.root, *self.tree.nodes()):
            for key, child in parent.children.items():
                assert child.parent is parent and child.tokens == key, "tree edge"
                assert self.tree.node_for_block(child.block) is child, "tree inverse mapping"
        for node in self.tree.nodes():
            block = node.block
            assert (
                node.block == block
                and node.parent is not None
                and node.parent.children.get(node.tokens) is node
            ), f"tree mapping: block {block}"
            if self.refcount(block) and node.parent is not self.tree.root:
                assert self.refcount(node.parent.block), f"unreferenced parent: block {block}"
        eligible = {
            node.block
            for node in self.tree.nodes()
            if self.tree.is_cached(node.block) and not node.children
        }
        assert eligible == self.tree.queued_leaves(), "evictable leaf index"
