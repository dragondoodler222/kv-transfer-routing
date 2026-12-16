from typing import ClassVar

from torch import Tensor

from kvrelay.cluster.messages import MemoryRegion


# In-process CPU stand-in for NIXL.
class LocalTransport:
    _pools: ClassVar[dict[str, Tensor]] = {}
    _notifications: ClassVar[dict[str, list[bytes]]] = {}

    def __init__(self, name: str, pool: Tensor) -> None:
        self.name = name
        LocalTransport._pools[name] = pool
        LocalTransport._notifications[name] = []

    def metadata(self) -> bytes:
        return self.name.encode()

    def connect(self, metadata: bytes) -> str:
        return metadata.decode()

    def read(
        self, peer: str, source: MemoryRegion, destination: MemoryRegion, notification: bytes
    ) -> object:
        remote = LocalTransport._pools[peer]
        local = LocalTransport._pools[self.name]
        expected_source = "VRAM" if remote.is_cuda else "DRAM"
        expected_destination = "VRAM" if local.is_cuda else "DRAM"
        if source.memory != expected_source:
            raise ValueError(f"source memory is {source.memory}, expected {expected_source}")
        if destination.memory != expected_destination:
            raise ValueError(
                f"destination memory is {destination.memory}, expected {expected_destination}"
            )
        start = source.address - remote.data_ptr()
        at = destination.address - local.data_ptr()
        local[at : at + source.nbytes] = remote[start : start + source.nbytes]
        LocalTransport._notifications[peer].append(notification)
        return None

    def done(self, handle: object) -> bool:
        return True

    def finish(self, handle: object) -> float | None:
        return None

    def notifications(self) -> list[bytes]:
        notes = LocalTransport._notifications[self.name]
        LocalTransport._notifications[self.name] = []
        return notes

    def close(self) -> None:
        pass
