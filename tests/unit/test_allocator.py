from forkserve.kvcache.allocator import BlockAllocator


def test_claim_and_release() -> None:
    allocator = BlockAllocator(2)
    block = allocator.alloc()
    allocator.incref(block)
    assert allocator.decref(block) == 1
    assert allocator.decref(block) == 0
    allocator.release(block)
    assert allocator.num_free() == 2


def test_invalid_operations() -> None:
    import pytest

    allocator = BlockAllocator(1)
    with pytest.raises(ValueError):
        allocator.incref(0)
    with pytest.raises(ValueError):
        allocator.release(0)
    block = allocator.alloc()
    with pytest.raises(RuntimeError):
        allocator.alloc()
    with pytest.raises(ValueError):
        allocator.release(block)
    allocator.decref(block)
    with pytest.raises(ValueError):
        allocator.decref(block)
    allocator.release(block)
    with pytest.raises(ValueError):
        allocator.release(block)
    assert allocator.alloc() == block
