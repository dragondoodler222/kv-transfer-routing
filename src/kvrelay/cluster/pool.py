# Byte-offset allocator for a worker's single pre-registered NIXL transfer buffer.
# Registering memory with NIXL/UCX per transfer is too slow, so each worker allocates one large
# buffer at startup, registers it once, and sub-allocates 256-byte-aligned byte ranges from it.

import bisect
from collections.abc import Iterable

# Keeps GPU tensor views of any dtype aligned.
ALIGNMENT = 256


def aligned(nbytes: int) -> int:
    return -(-nbytes // ALIGNMENT) * ALIGNMENT


def layout_bytes(sizes: Iterable[int]) -> int:
    return sum(aligned(nbytes) for nbytes in sizes)


def dense_export_bytes(kv_bytes_per_token: int, length: int) -> int:
    return layout_bytes([(kv_bytes_per_token // 2) * length] * 2)


# First-fit free-list allocator tracking `[start, start + size)` byte intervals with coalescing.
class NIXLBufferAllocator:
    def __init__(self, size: int) -> None:
        if size < 0:
            raise ValueError(f"pool size must be non-negative, got {size}")
        self.size = size
        self._starts: list[int] = [0]
        self._lengths: dict[int, int] = {0: size}
        self._used: dict[int, int] = {}

    @property
    def used(self) -> int:
        return sum(self._used.values())

    def alloc(self, size: int) -> int | None:
        if size < 0:
            raise ValueError(f"allocation size must be non-negative, got {size}")
        size = max(ALIGNMENT, aligned(size))
        for index, start in enumerate(self._starts):
            length = self._lengths[start]
            if length < size:
                continue
            del self._lengths[start]
            if length == size:
                del self._starts[index]
            else:
                self._starts[index] = start + size
                self._lengths[start + size] = length - size
            self._used[start] = size
            return start
        return None

    def free(self, start: int) -> None:
        size = self._used.pop(start)
        index = bisect.bisect(self._starts, start)
        if index < len(self._starts) and self._starts[index] == start + size:
            after = self._starts.pop(index)
            size += self._lengths.pop(after)
        if index > 0:
            before = self._starts[index - 1]
            if before + self._lengths[before] == start:
                self._lengths[before] += size
                return
        self._starts.insert(index, start)
        self._lengths[start] = size
