# Interface for external source models that run in their own container image.
# An external source exports its KV cache to our targets, can be captured to disk ahead of time,
# and can be replayed from those captures. Optional extensions register implementations here.

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec

from kvrelay.cluster.settings import WorkerConfig

if TYPE_CHECKING:
    from experiments.context import Context
    from experiments.registry import PromptSource
    from kvrelay.models import ModelShape


@dataclass(frozen=True)
class WorkerLaunch:
    module: str
    settings: msgspec.Struct
    gpus: list[int]
    python: str


@dataclass(frozen=True)
class ExternalSource:
    # Appended to the model's identity, so captures made with other settings are refused.
    identity_suffix: str
    modal_app: str
    checkpoint_env: str
    # GPUs in one replica.
    gpus: int
    context_length: int
    # How the vLLM baseline serves the source, and where its Modal app mounts the checkpoint.
    vllm_args: tuple[str, ...]
    vllm_draft: str
    vllm_mtp_tokens: int
    checkpoint_volume: str
    checkpoint_mount: str
    checkpoint: str
    target_worker: str
    export_layout_bytes: Callable[[int], int]
    feature_shape: Callable[[], "ModelShape"]
    saved_mapper: Callable[["Context"], Path]
    mapper_identity: Callable[["Context"], dict[str, str]]
    # Builds worker launches for either live replicas or a single CPU replay worker.
    launches: Callable[[list[WorkerConfig], list[int], int, Path | None], list[WorkerLaunch]]
    capture_identity: Callable[["Context", "PromptSource", int | None], dict[str, str]]
    captured_prompts: Callable[
        ["Context", "PromptSource", int, bool, int, bool, bool, int | None],
        tuple[Path, list[list[int]]],
    ]
