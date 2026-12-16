# Worker configuration structs serialized as JSON over /dev/fd/<n> when launching cluster workers.

import msgspec

from kvrelay.routes import Route


class WorkerConfig(msgspec.Struct, frozen=True):
    name: str
    pool: str
    router: str
    bind: str
    address: str
    pool_bytes: int = 0


class DenseSettings(msgspec.Struct, frozen=True):
    worker: WorkerConfig
    checkpoints: dict[Route, str]
    shares: dict[Route, float]
    memory: float
    max_batch: int
    context_length: int
    cuda_graphs: bool = True
    max_pages: int | None = None
    mappers: dict[str, str] = {}
    # Extra GPU memory to hold back before sizing each model's KV cache (for mapper scratch,
    # unpacking, and transfer staging), plus minimum KV-cache token counts for export-only roles.
    reserves: dict[Route, int] = {}
    tokens: dict[Route, int] = {}


RENDEZVOUS_PORT = 29500
# Special value in `DenseSettings.mappers` telling the worker to use `IdentityMapper` instead of
# loading a weights file from disk (used for same-model disaggregated serving, where source and
# target have identical KV caches and need no linear projection).
IDENTITY_MAPPER = "identity"
