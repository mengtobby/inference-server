"""Sequence claims, copy-on-write, and exact-token prefix reuse."""

import itertools
import math
import time
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass, replace

from forkserve.engine.sequence import Sequence
from forkserve.kvcache.allocator import BlockAllocator
from forkserve.kvcache.families import ForkFamilies
from forkserve.kvcache.prefix_tree import PrefixNode, PrefixTree, chain_hash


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
        self._child_serial = itertools.count(1)
        self._cow = self._evictions = self._dedupes = 0
        # Grows whenever a claim is dropped or the engine reports a change. While it stays the
        # same, an idle session that could not be parked still cannot be.
        self.changes = 0
        # Block paths each sequence shares through forks. Blocks it seals on them are shared
        # from the start, even if nobody else has them yet.
        self.families = ForkFamilies()
        self._sealed: dict[str, set[PrefixNode]] = {}  # blocks each sequence sealed alone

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

    def note_change(self) -> None:
        """Something outside this manager may have made an idle session parkable."""
        self.changes += 1

    def forget(self, seq_id: str) -> None:
        """Drop what is remembered about a sequence that has ended for good."""
        self.families.forget(seq_id)
        for node in self._sealed.pop(seq_id, ()):
            node.owner = None  # nobody's now, so a later sequence of the same name starts clean

    def adopt_fork_points(self, old: "KVCacheManager", keep: set[str]) -> None:
        """Carry the fork records of the sequences in `keep` into a rebuilt cache.

        Chains depend only on tokens, so they hold in the new tree.
        """
        self.families = old.families.keep_only(keep)

    def _chains(self, tokens: list[int], cached: list[PrefixNode]) -> list[int]:
        """The chain of every full block of these tokens; `cached` is their path in the tree."""
        chains = [node.chain for node in cached]
        chain = cached[-1].chain if cached else self.tree.root.chain
        first = len(cached) * self.block_size
        for start in range(first, len(tokens) - self.block_size + 1, self.block_size):
            chain = chain_hash(chain, tuple(tokens[start : start + self.block_size]))
            chains.append(chain)
        return chains

    def _share(self, node: PrefixNode, user: str | None) -> None:
        """A second user makes a block shared, so it is nobody's private block any more."""
        if node.owner is not None and node.owner != user:
            self._unseal(node)
            node.owner = None

    def _unseal(self, node: PrefixNode) -> None:
        """Stop listing a node among its owner's private blocks."""
        sealed = self._sealed.get(node.owner) if node.owner is not None else None
        if sealed is not None:
            sealed.discard(node)

    def _drop(self, block: int) -> None:
        self.changes += 1
        node = self.tree.node_for_block(block)
        if node is not None:
            self.tree.touch(node, self.clock())
        if self.allocator.decref(block):
            return
        self._copies = [copy for copy in self._copies if copy[1] != block]
        node = self.tree.node_for_block(block)
        if node is None:
            self.allocator.release(block)
        else:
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
            self._share(node, None)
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
            self._share(node, seq.seq_id)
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

    def _blocks_needed(self, seq: Sequence, num_new_tokens: int) -> tuple[int, bool]:
        """New blocks required, and whether one of them is a copy of a protected tail."""
        if seq.is_replay or num_new_tokens == 0:
            return 0, False
        partial = seq.num_computed % self.block_size != 0
        cow = partial and not self.is_writable(seq.block_table[-1])
        target = (seq.num_computed + num_new_tokens + self.block_size - 1) // self.block_size
        return target - len(seq.block_table) + int(cow), cow

    def shortage(self, seq: Sequence, num_new_tokens: int) -> int:
        """How many more blocks someone must give up before reserve can succeed (0 if none)."""
        need, _ = self._blocks_needed(seq, num_new_tokens)
        return max(0, need - self.num_free_blocks() - self.num_evictable_blocks())

    def reserve(self, seq: Sequence, num_new_tokens: int) -> bool:
        """Reserve every required block atomically, copying a protected tail."""
        if num_new_tokens < 0 or (
            not seq.is_replay and num_new_tokens > len(seq.tokens) - seq.num_computed
        ):
            raise ValueError("invalid token count")
        if seq.is_replay or num_new_tokens == 0:
            return True
        need, cow = self._blocks_needed(seq, num_new_tokens)
        if need > self.num_free_blocks() + self.num_evictable_blocks():
            return False
        offset = seq.num_computed % self.block_size
        target = len(seq.block_table) + need - int(cow)
        while self.num_free_blocks() < need:
            self._evict_one()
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
            end = (index + 1) * self.block_size
            key = tuple(seq.tokens[end - self.block_size : end])
            node = parent.children.get(key)
            if node is None:
                # A block on a forked path is one another member of the family can use.
                chain = chain_hash(parent.chain, key)
                owner = None if self.families.shares(seq.seq_id, chain) else seq.seq_id
                node = self.tree.insert(parent, key, block, self.clock(), owner)
                if owner is not None:
                    self._sealed.setdefault(owner, set()).add(node)
            elif node.block != block:
                self._share(node, seq.seq_id)
                self._claim(node.block)
                seq.block_table[index] = node.block
                self._drop(block)
                self._dedupes += 1
            self.tree.touch(node, self.clock())
            parent = node
            index += 1
        self._register(seq)

    def fork(
        self,
        seq: Sequence,
        at_token: int,
        n: int,
        fork_group_id: str,
        child_ids: list[str] | None = None,
    ) -> list[Sequence]:
        """Create n children that share the first at_token tokens. Allocates no blocks.

        This only copies the list of block numbers and raises each block's refcount. A child gets
        its own copy of a block later, and only if it writes into it (see reserve).
        """
        if not 0 < at_token <= len(seq.tokens) or n < 1:
            raise ValueError("invalid fork")
        ids = child_ids or [self._new_name(seq.seq_id) for _ in range(n)]
        if len(ids) != n or len(set(ids)) != n or any(self._taken(name, seq) for name in ids):
            raise ValueError("child ids must be n new, distinct names")
        computed = min(at_token, seq.num_computed)
        blocks = seq.block_table[: (computed + self.block_size - 1) // self.block_size]
        # The children will need the cached blocks of this prefix even if the parent holds none
        # of them right now (parked, or still computing them).
        prefix = seq.tokens[:at_token]
        cached = self._walk(prefix, self.tree.root, 0)
        for node in cached:
            self._share(node, None)
        if self.enable_prefix_cache:
            self.families.record(seq.seq_id, ids, self._chains(prefix, cached))
        return [self._child(seq, name, at_token, computed, blocks, fork_group_id) for name in ids]

    def _taken(self, name: str, parent: Sequence) -> bool:
        """Whether a name still means a sequence this manager remembers."""
        return (
            name == parent.seq_id
            or name in self.live
            or name in self.families
            or name in self._sealed
        )

    def _new_name(self, parent: str) -> str:
        while True:
            name = f"{parent}.{next(self._child_serial)}"
            if name not in self.live and name not in self.families and name not in self._sealed:
                return name

    def _child(
        self,
        parent: Sequence,
        name: str,
        at_token: int,
        computed: int,
        blocks: list[int],
        group: str,
    ) -> Sequence:
        child = Sequence(
            seq_id=name,
            tokens=parent.tokens[:at_token],
            num_computed=computed,
            block_table=blocks.copy(),
            params=replace(parent.params, stop_token_ids=parent.params.stop_token_ids.copy()),
            parent_id=parent.seq_id,
            fork_group_id=group,
            is_session=parent.is_session,
            last_access=parent.last_access,
        )
        for block in blocks:
            self._claim(block)
            node = self.tree.node_for_block(block)
            if node is not None:
                self._share(node, None)
                self.tree.touch(node, self.clock())
        self._register(child)
        return child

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

    def release(self, seq: Sequence) -> None:
        """Drop every claim. Full blocks stay cached for reuse until something evicts them."""
        for block in seq.block_table:
            self._drop(block)
        seq.block_table = []
        seq.num_computed = 0
        self._register(seq)

    def mark_cold(self, owner: str) -> None:
        """Make `owner`'s private blocks the first to be evicted. Call after releasing it.

        A block goes cold only once every block below it is cold, so a path someone else
        continues from stays warm. Covers branches it left behind by truncating. Takes time in
        proportion to the blocks it sealed. A later match makes a cold block normal again.
        """
        # The list stays: the owner may go on and seal more. forget() drops it.
        private = [node for node in self._sealed.get(owner, ()) if self.tree.is_cached(node.block)]
        warm = {
            node: sum(c.last_access != -math.inf for c in node.children.values())
            for node in private
        }
        ready = [node for node, count in warm.items() if count == 0]
        while ready:
            node = ready.pop()
            self.tree.touch(node, -math.inf)
            parent = node.parent
            if parent in warm:
                warm[parent] -= 1
                if warm[parent] == 0:
                    ready.append(parent)

    def discard(self, blocks: set[int]) -> None:
        """Forget unused blocks whose contents are broken, and every cached block after them.

        Everything that used them must have been released first. Blocks below a removed one can
        no longer be reached by a match, so they are freed too.
        """
        for block in sorted(blocks):
            if self.refcount(block):
                raise ValueError("cannot discard a block that is in use")
            node = self.tree.node_for_block(block)
            if node is not None:
                for removed in self.tree.remove(node):
                    self._unseal(removed)
                    self.allocator.release(removed.block)
        self.changes += 1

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

    def _evict_one(self) -> int:
        """Evict the least recently used cached leaf and return its block, now free."""
        node = self.tree.evict_node()
        self._unseal(node)
        self.allocator.release(node.block)
        self._evictions += 1
        return node.block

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
        self.families.check()
        for owner, sealed in self._sealed.items():
            for node in sealed:
                assert node.owner == owner, f"shared block listed as private: {owner}"
                assert self.tree.node_for_block(node.block) is node, f"gone block listed: {owner}"
        for node in self.tree.nodes():
            assert node.parent is not None, "tree parent"
            assert node.chain == chain_hash(node.parent.chain, node.tokens), "block chain"
            if node.owner in self._sealed:
                assert node in self._sealed[node.owner], f"private block not listed: {node.owner}"
