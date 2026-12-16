import pytest

from kvrelay.cluster.pool import ALIGNMENT, NIXLBufferAllocator


def test_allocates_first_fit_and_merges() -> None:
    pool = NIXLBufferAllocator(4 * ALIGNMENT)
    a, b, c = (pool.alloc(ALIGNMENT) for _ in range(3))
    assert (a, b, c) == (0, ALIGNMENT, 2 * ALIGNMENT)
    assert pool.alloc(2 * ALIGNMENT) is None
    pool.free(ALIGNMENT)
    assert pool.alloc(1) == ALIGNMENT
    pool.free(0)
    pool.free(ALIGNMENT)
    pool.free(2 * ALIGNMENT)
    assert pool.used == 0
    assert pool.alloc(4 * ALIGNMENT) == 0


def test_refuses_negative_sizes() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        NIXLBufferAllocator(-1)
    pool = NIXLBufferAllocator(ALIGNMENT)
    with pytest.raises(ValueError, match="non-negative"):
        pool.alloc(-1)
