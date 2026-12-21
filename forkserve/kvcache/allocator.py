"""Physical block ownership, independent of cache policy."""


class BlockAllocator:
    """Keep free blocks and claims separate so the cache decides when to free."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self._refcounts = [0] * num_blocks
        self._free = set(range(num_blocks))
        self._available = list(reversed(range(num_blocks)))

    def alloc(self) -> int:
        """Claim a free block; exhaustion is an explicit error."""
        if not self._free:
            raise RuntimeError("no free blocks")
        block = self._available.pop()
        self._free.remove(block)
        self._refcounts[block] = 1
        return block

    def incref(self, block: int) -> None:
        """Add a claim to an allocated or cached block."""
        if block < 0 or block >= len(self._refcounts) or block in self._free:
            raise ValueError("block is not allocated")
        self._refcounts[block] += 1

    def decref(self, block: int) -> int:
        """Drop a claim without deciding whether to retain the block."""
        if block < 0 or block >= len(self._refcounts) or self._refcounts[block] <= 0:
            raise ValueError("block has no claim")
        self._refcounts[block] -= 1
        return self._refcounts[block]

    def release(self, block: int) -> None:
        """Return an unclaimed block to the free pool."""
        if block < 0 or block >= len(self._refcounts) or self._refcounts[block] != 0:
            raise ValueError("block is still claimed")
        if block in self._free:
            raise ValueError("block is already free")
        self._free.add(block)
        self._available.append(block)

    def num_free(self) -> int:
        """Count immediately available blocks."""
        return len(self._free)

    def is_free(self, block: int) -> bool:
        """Check free-list membership."""
        return block in self._free

    def refcount(self, block: int) -> int:
        """Return the number of claims."""
        if block < 0 or block >= len(self._refcounts):
            raise ValueError("invalid block")
        return self._refcounts[block]
