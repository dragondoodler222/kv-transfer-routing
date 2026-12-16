# Router features of the source's prefill, saved beside benchmark records and keyed by the source
# prompt's hash (records' `source_token_hashes`): each layer's keys (RoPE undone, so they don't
# depend on position) and values, at the prompt's last token.

import json
import uuid
from collections.abc import Mapping
from pathlib import Path

import torch
from einops import rearrange
from jaxtyping import Float, Shaped
from safetensors import safe_open
from safetensors.torch import save_file  # pyright: ignore[reportUnknownVariableType]
from torch import Tensor

from kvrelay.evaluation.records import json_hash
from kvrelay.files import safetensors_metadata, write_atomically
from kvrelay.kvcache import RoPE, SequenceKV

# Summaries per shard. They wait on the device until then, so a shard costs one copy to the host.
SHARD_PROMPTS = 256

type Summaries = dict[str, Float[Tensor, "layer width"]]


# "keys.last" and "values.last", each [layer, kv_head * dim] in fp32.
# One layer at a time bounds the fp32 temporaries.
def kv_summaries(kv: SequenceKV, rope: RoPE) -> Summaries:
    rotation = rope.at(torch.arange(kv.tokens), kv.keys.shape[-1], kv.keys.device)
    parts: dict[str, list[Tensor]] = {}
    for layer in range(kv.keys.shape[0]):
        layer_kv = {"keys": rotation.invert(kv.keys[layer]), "values": kv.values[layer].float()}
        for part, x in layer_kv.items():
            flat = rearrange(x, "token head dim -> token (head dim)")
            parts.setdefault(f"{part}.last", []).append(flat[-1])
    return {name: torch.stack(layers) for name, layers in parts.items()}


# Writes a task's summaries as they arrive, in "summaries-<id>.safetensors" shards that stack each
# summary as [prompt, layer, width] in bf16 and list their prompts' hashes. Prompts already saved
# are skipped, so runs reading the same source share a directory.
class FeatureWriter:
    def __init__(self, directory: Path, metadata: Mapping[str, str], rope: RoPE) -> None:
        self.directory, self.metadata, self.rope = directory, dict(metadata), rope
        self.saved = saved_prompts(directory)
        self.pending: dict[str, Summaries] = {}

    def add(self, prompt: tuple[int, ...], kv: SequenceKV) -> None:
        key = json_hash(list(prompt))
        if key in self.saved or key in self.pending:
            return
        self.pending[key] = kv_summaries(kv, self.rope)
        if len(self.pending) >= SHARD_PROMPTS:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        keys = list(self.pending)
        tensors = {
            name: torch.stack([self.pending[key][name] for key in keys]).bfloat16().cpu()
            for name in self.pending[keys[0]]
        }
        metadata = self.metadata | {"prompts": json.dumps(keys)}
        path = self.directory / f"summaries-{uuid.uuid4().hex[:12]}.safetensors"
        write_atomically(path, lambda partial: save_file(tensors, partial, metadata))
        self.saved.update(keys)
        self.pending.clear()


# The hashes of prompts with saved summaries under `directory`.
def saved_prompts(directory: Path) -> set[str]:
    saved: set[str] = set()
    for shard in sorted(directory.glob("summaries-*.safetensors")):
        saved.update(json.loads(safetensors_metadata(shard)["prompts"]))
    return saved


# The metadata summaries were saved with under `directory`, or None when there are none.
def feature_metadata(directory: Path) -> dict[str, str] | None:
    shards = sorted(directory.glob("summaries-*.safetensors"))
    if not shards:
        return None
    saved = safetensors_metadata(shards[0])
    return {key: value for key, value in saved.items() if key != "prompts"}


# One summary (e.g. "keys.last") for every saved prompt, and each prompt hash's row.
def load_summaries(
    directory: Path, name: str
) -> tuple[dict[str, int], Shaped[Tensor, "prompt layer width"]]:
    rows: dict[str, int] = {}
    tensors: list[Tensor] = []
    for shard in sorted(directory.glob("summaries-*.safetensors")):
        with safe_open(shard, framework="pt") as f:  # pyright: ignore[reportUnknownVariableType]
            prompts = json.loads(f.metadata()["prompts"])  # pyright: ignore[reportUnknownMemberType]
            tensors.append(f.get_tensor(name))  # pyright: ignore[reportUnknownMemberType]
        for prompt in prompts:
            rows[prompt] = len(rows)
    if not tensors:
        raise FileNotFoundError(f"no {name} summaries in {directory}")
    return rows, torch.cat(tensors)
