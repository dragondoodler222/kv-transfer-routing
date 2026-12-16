# Graph-capturable bf16 Qwen3 / Qwen3-MoE model. KV cache and attention live in `attend`.
import os
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from einops import rearrange
from flashinfer.autotuner import autotune
from jaxtyping import BFloat16, Float, Int
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]
from torch import Tensor, nn

from kvrelay.engine.dense.kernels import (
    KernelDispatch,
    MoEKernel,
    fused_add_rmsnorm,
    rmsnorm,
    silu_and_mul,
)
from kvrelay.models import ModelShape

type Attend = Callable[
    [
        int,
        BFloat16[Tensor, "token head dim"],
        BFloat16[Tensor, "token kv_head dim"],
        BFloat16[Tensor, "token kv_head dim"],
    ],
    BFloat16[Tensor, "token head dim"],
]

# Records one CUDA graph on a stream. The runner supplies it so that only the runner chooses the
# memory pool graphs allocate from.
type GraphCapture = Callable[
    [torch.cuda.CUDAGraph, torch.cuda.Stream], AbstractContextManager[None]
]


# Cacheless GQA SDPA (any dtype/device) for native injection heads and checks.
def dense_attention(
    queries: Float[Tensor, "query head dim"],
    keys: Float[Tensor, "key kv_head dim"],
    values: Float[Tensor, "key kv_head dim"],
    causal: bool,
) -> Float[Tensor, "query head dim"]:
    heads_first = "token head dim -> head token dim"
    attended = F.scaled_dot_product_attention(
        rearrange(queries, heads_first),
        rearrange(keys, heads_first),
        rearrange(values, heads_first),
        is_causal=causal,
        enable_gqa=True,
    )
    return rearrange(attended, "head query dim -> query head dim")


class DenseModel(nn.Module):
    def __init__(
        self, shape: ModelShape, max_tokens: int, *, kernels: KernelDispatch | None = None
    ) -> None:
        super().__init__()
        self.shape = shape
        self.kernels = KernelDispatch.for_capability(shape, None) if kernels is None else kernels
        if shape.moe and self.kernels.moe is None:
            raise ValueError("MoE models require a MoE kernel in KernelDispatch")
        if not shape.moe and self.kernels.moe is not None:
            raise ValueError("dense models cannot be constructed with a MoE kernel")
        self.embed_tokens = nn.Embedding(shape.vocab, shape.hidden)
        self.layers = nn.ModuleList(
            DecoderLayer(shape, max_tokens, self.kernels.moe) for _ in range(shape.layers)
        )
        self.norm = RMSNorm(shape.hidden, shape.rms_eps)
        self.lm_head = (
            None if shape.tied_embeddings else nn.Linear(shape.hidden, shape.vocab, bias=False)
        )

    def run_layers(
        self,
        tokens: Int[Tensor, " token"],
        step: Callable[
            [int, "DecoderLayer", BFloat16[Tensor, "token hidden"]],
            BFloat16[Tensor, "token hidden"],
        ],
    ) -> BFloat16[Tensor, "token hidden"]:
        residual = self.embed_tokens(tokens)
        layers = cast(list[DecoderLayer], list(self.layers))
        x = layers[0].input_layernorm(residual)
        for i, layer in enumerate(layers):
            x = step(i, layer, x)
            layer.post_attention_layernorm.add_and_norm(x, residual)
            x = layer.mlp(x)
            after = layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
            after.add_and_norm(x, residual)
        return x

    def forward(
        self,
        tokens: Int[Tensor, " token"],
        positions: Int[Tensor, " token"],
        attend: Attend,
    ) -> BFloat16[Tensor, "token hidden"]:
        return self.run_layers(tokens, lambda i, layer, x: layer.self_attn(x, positions, attend, i))

    # Write fp32 logits directly: bf16 rounds near 20 to 0.125 steps and ties close choices.
    def logits(
        self,
        hidden: BFloat16[Tensor, "row hidden"],
        out: Float[Tensor, "row vocab"] | None = None,
    ) -> Float[Tensor, "row vocab"]:
        head = self.embed_tokens if self.lm_head is None else self.lm_head
        if out is not None:
            return torch.mm(hidden, head.weight.T, out_dtype=torch.float32, out=out)
        return torch.mm(hidden, head.weight.T, out_dtype=torch.float32)

    @classmethod
    def load(
        cls,
        path: Path,
        device: torch.device,
        max_tokens: int = 8192,
    ) -> "DenseModel":
        shape = ModelShape.load(path)
        kernels = KernelDispatch.for_device(shape, device)
        with torch.device("meta"):
            model = cls(shape, max_tokens, kernels=kernels)
        checkpoint: dict[str, Tensor] = {}
        for shard in sorted(path.glob("*.safetensors")):
            checkpoint |= load_file(shard, device=str(device))
        # Pop weights as they convert/fuse to keep peak device memory near model size.
        state: dict[str, Tensor] = {}
        for name in list(checkpoint):
            state[name.removeprefix("model.")] = checkpoint.pop(name).to(torch.bfloat16)
        # Some tied checkpoints (Qwen3-1.7B) still store lm_head.weight, which HF ignores.
        if shape.tied_embeddings:
            state.pop("lm_head.weight", None)
        for i in range(shape.layers):
            prefix = f"layers.{i}"
            state[f"{prefix}.self_attn.qkv_proj.weight"] = torch.cat(
                [state.pop(f"{prefix}.self_attn.{name}_proj.weight") for name in ("q", "k", "v")]
            )
            if shape.moe:
                assert kernels.moe is not None
                up_gates: list[Tensor] = []
                downs: list[Tensor] = []
                for e in range(shape.experts):
                    expert = f"{prefix}.mlp.experts.{e}"
                    up = state.pop(f"{expert}.up_proj.weight")
                    gate = state.pop(f"{expert}.gate_proj.weight")
                    # FlashInfer MoE kernels expect up before gate, opposite dense MLP's layout.
                    up_gates.append(torch.cat([up, gate]))
                    downs.append(state.pop(f"{expert}.down_proj.weight"))
                w13 = torch.stack(up_gates)
                w2 = torch.stack(downs)
                del up_gates, downs
                w13, w2 = kernels.moe.pack_weights(w13, w2)
                state[f"{prefix}.mlp.w13"] = w13
                state[f"{prefix}.mlp.w2"] = w2
            else:
                state[f"{prefix}.mlp.gate_up_proj.weight"] = torch.cat(
                    [state.pop(f"{prefix}.mlp.{name}_proj.weight") for name in ("gate", "up")]
                )
        model.load_state_dict(state, strict=True, assign=True)
        if shape.moe:
            model.prepare_experts()
        return model.eval()

    # Allocate any shared MoE workspace and run a dummy forward to trigger kernel JIT and
    # FlashInfer tactic autotuning before CUDA graph capture begins.
    def prepare_experts(self) -> None:
        shape = self.shape
        assert self.kernels.moe is not None
        layers = cast(list[DecoderLayer], list(self.layers))
        first = cast(MoE, layers[0].mlp)
        device = first.w13.device
        size = self.kernels.moe.workspace_bytes(shape, first.max_tokens, device)
        if size:
            workspace = torch.empty(size, dtype=torch.uint8, device=device)
            for layer in layers:
                cast(MoE, layer.mlp).workspace = workspace
        with torch.inference_mode(), autotune(device.type == "cuda", cache=_autotune_cache(device)):
            first(torch.zeros(1, shape.hidden, dtype=torch.bfloat16, device=device))


# Partition by compute capability and GPU name so cards sharing an arch (e.g. H100/H200) don't
# trip FlashInfer's environment-metadata conflict check.
def _autotune_cache(device: torch.device) -> str | None:
    if device.type != "cuda":
        return None
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if not base:
        return None
    major, minor = torch.cuda.get_device_capability(device)
    gpu = re.sub(r"[^a-z0-9]+", "-", torch.cuda.get_device_name(device).lower()).strip("-")
    path = Path(base) / f"sm{major}{minor}" / f"flashinfer-autotune-{gpu or 'cuda'}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: BFloat16[Tensor, "*batch size"]) -> BFloat16[Tensor, "*batch size"]:
        return rmsnorm(x, self.weight, self.eps)

    def add_and_norm(
        self, x: BFloat16[Tensor, "token size"], residual: BFloat16[Tensor, "token size"]
    ) -> None:
        fused_add_rmsnorm(x, residual, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, shape: ModelShape) -> None:
        super().__init__()
        self.shape = shape
        heads, kv_heads, dim = shape.heads, shape.kv_heads, shape.head_dim
        self.qkv_proj = nn.Linear(shape.hidden, (heads + 2 * kv_heads) * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, shape.hidden, bias=False)
        self.q_norm = RMSNorm(dim, shape.rms_eps) if shape.qk_norm else None
        self.k_norm = RMSNorm(dim, shape.rms_eps) if shape.qk_norm else None

    def qkv_nope(
        self,
        x: BFloat16[Tensor, "token hidden"],
    ) -> tuple[
        BFloat16[Tensor, "token head dim"],
        BFloat16[Tensor, "token kv_head dim"],
        BFloat16[Tensor, "token kv_head dim"],
    ]:
        shape = self.shape
        query_size = shape.heads * shape.head_dim
        kv_size = shape.kv_heads * shape.head_dim
        fused = self.qkv_proj(x).split([query_size, kv_size, kv_size], dim=-1)
        split_heads = "token (head dim) -> token head dim"
        queries = rearrange(fused[0], split_heads, dim=shape.head_dim)
        keys = rearrange(fused[1], split_heads, dim=shape.head_dim)
        values = rearrange(fused[2], split_heads, dim=shape.head_dim)
        if self.q_norm is not None and self.k_norm is not None:
            queries = self.q_norm(queries)
            keys = self.k_norm(keys)
        return queries, keys, values

    def qkv(
        self,
        x: BFloat16[Tensor, "token hidden"],
        positions: Int[Tensor, " token"],
    ) -> tuple[
        BFloat16[Tensor, "token head dim"],
        BFloat16[Tensor, "token kv_head dim"],
        BFloat16[Tensor, "token kv_head dim"],
    ]:
        queries, keys, values = self.qkv_nope(x)
        self.shape.rope.apply_pair_inplace(queries, keys, positions)
        return queries, keys, values

    def output(
        self, attended: BFloat16[Tensor, "token head dim"]
    ) -> BFloat16[Tensor, "token hidden"]:
        return self.o_proj(rearrange(attended, "token head dim -> token (head dim)"))

    def forward(
        self,
        x: BFloat16[Tensor, "token hidden"],
        positions: Int[Tensor, " token"],
        attend: Attend,
        layer: int,
    ) -> BFloat16[Tensor, "token hidden"]:
        queries, keys, values = self.qkv(x, positions)
        return self.output(attend(layer, queries, keys, values))


class DenseMLP(nn.Module):
    def __init__(self, shape: ModelShape) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(shape.hidden, 2 * shape.intermediate, bias=False)
        self.down_proj = nn.Linear(shape.intermediate, shape.hidden, bias=False)

    def forward(self, x: BFloat16[Tensor, "token hidden"]) -> BFloat16[Tensor, "token hidden"]:
        return self.down_proj(silu_and_mul(self.gate_up_proj(x)))


class MoE(nn.Module):
    def __init__(self, shape: ModelShape, max_tokens: int, kernel: MoEKernel) -> None:
        super().__init__()
        self.shape, self.max_tokens, self.kernel = shape, max_tokens, kernel
        self.gate = nn.Linear(shape.hidden, shape.experts, bias=False)
        w13_shape, w2_shape = kernel.weight_shapes(shape)
        self.w13 = nn.Parameter(torch.empty(w13_shape))
        self.w2 = nn.Parameter(torch.empty(w2_shape))
        self.workspace: Tensor | None = None

    def forward(self, x: BFloat16[Tensor, "token hidden"]) -> BFloat16[Tensor, "token hidden"]:
        return self.kernel(
            x, self.gate(x), self.w13, self.w2, self.shape, self.max_tokens, self.workspace
        )


class DecoderLayer(nn.Module):
    def __init__(self, shape: ModelShape, max_tokens: int, moe: MoEKernel | None) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(shape.hidden, shape.rms_eps)
        self.self_attn = Attention(shape)
        self.post_attention_layernorm = RMSNorm(shape.hidden, shape.rms_eps)
        if shape.moe:
            assert moe is not None
            self.mlp: nn.Module = MoE(shape, max_tokens, moe)
        else:
            self.mlp = DenseMLP(shape)


# Captures all non-attention layers into per-token-count CUDA graphs so mixed and prefill steps
# avoid Python launch overhead while keeping variable-length FlashInfer attention eager.
# Each bucket holds (layers + 1) graphs sharing one CUDA graph memory pool: stage 0 runs embedding
# through layer 0's QKV projection, stage i+1 runs layer i's output projection and MLP through
# layer (i+1)'s QKV projection, and the final stage finishes the last layer and final norm.
class PiecewiseGraphs:
    def __init__(
        self,
        model: DenseModel,
        buckets: Sequence[int],
        device: torch.device,
        *,
        capture: GraphCapture,
    ) -> None:
        ordered = tuple(sorted(set(buckets)))
        if not ordered or ordered[0] < 1:
            raise ValueError(f"piecewise buckets must be positive integers, got {buckets}")
        self.buckets = ordered
        self.max_tokens = ordered[-1]
        self._device = device
        shape = model.shape
        layers = cast(list[DecoderLayer], list(model.layers))
        self._num_layers = len(layers)
        # Fixed-address staging buffers sliced to [:bucket_tokens] during capture and [:num_tokens]
        # when handing Q/K/V and attention outputs across the graph/eager boundary.
        self.tokens = torch.zeros(self.max_tokens, dtype=torch.long, device=device)
        self.positions = torch.zeros(self.max_tokens, dtype=torch.int32, device=device)
        self.residual = torch.zeros(
            (self.max_tokens, shape.hidden), dtype=torch.bfloat16, device=device
        )
        self.hidden = torch.zeros(
            (self.max_tokens, shape.hidden), dtype=torch.bfloat16, device=device
        )
        self.queries = torch.zeros(
            (self.max_tokens, shape.heads, shape.head_dim), dtype=torch.bfloat16, device=device
        )
        self.keys = torch.zeros(
            (self.max_tokens, shape.kv_heads, shape.head_dim), dtype=torch.bfloat16, device=device
        )
        self.values = torch.zeros(
            (self.max_tokens, shape.kv_heads, shape.head_dim), dtype=torch.bfloat16, device=device
        )
        self.attended = torch.zeros(
            (self.max_tokens, shape.heads, shape.head_dim), dtype=torch.bfloat16, device=device
        )
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, ...]] = {}
        self._capture_graphs(model, layers, device, capture)

    def _build_stages(
        self, model: DenseModel, layers: list[DecoderLayer], bucket_tokens: int
    ) -> list[Callable[[], None]]:
        tokens = self.tokens[:bucket_tokens]
        positions = self.positions[:bucket_tokens]
        residual = self.residual[:bucket_tokens]
        hidden = self.hidden[:bucket_tokens]
        queries_buf = self.queries[:bucket_tokens]
        keys_buf = self.keys[:bucket_tokens]
        values_buf = self.values[:bucket_tokens]
        attended = self.attended[:bucket_tokens]

        def entry() -> None:
            residual.copy_(model.embed_tokens(tokens))
            hidden.copy_(layers[0].input_layernorm(residual))
            queries, keys, values = layers[0].self_attn.qkv(hidden, positions)
            queries_buf.copy_(queries)
            keys_buf.copy_(keys)
            values_buf.copy_(values)

        def between_layers(layer: DecoderLayer, next_layer: DecoderLayer) -> Callable[[], None]:
            def run() -> None:
                x = layer.self_attn.output(attended)
                layer.post_attention_layernorm.add_and_norm(x, residual)
                x = layer.mlp(x)
                next_layer.input_layernorm.add_and_norm(x, residual)
                queries, keys, values = next_layer.self_attn.qkv(x, positions)
                queries_buf.copy_(queries)
                keys_buf.copy_(keys)
                values_buf.copy_(values)

            return run

        last_layer = layers[-1]

        def finish() -> None:
            x = last_layer.self_attn.output(attended)
            last_layer.post_attention_layernorm.add_and_norm(x, residual)
            x = last_layer.mlp(x)
            model.norm.add_and_norm(x, residual)
            hidden.copy_(x)

        return [
            entry,
            *(between_layers(layers[i], layers[i + 1]) for i in range(len(layers) - 1)),
            finish,
        ]

    def _capture_graphs(
        self,
        model: DenseModel,
        layers: list[DecoderLayer],
        device: torch.device,
        capture: GraphCapture,
    ) -> None:
        with torch.cuda.device(device):
            caller_stream = torch.cuda.current_stream(device)
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(caller_stream)
            with torch.cuda.stream(capture_stream), torch.inference_mode():
                # Capture the largest bucket first so smaller buckets reuse its graph pool memory.
                for bucket_tokens in reversed(self.buckets):
                    stages = self._build_stages(model, layers, bucket_tokens)
                    for stage in stages:
                        stage()
                    capture_stream.synchronize()
                    captured: list[torch.cuda.CUDAGraph] = []
                    for stage in stages:
                        graph = torch.cuda.CUDAGraph()
                        with capture(graph, capture_stream):
                            stage()
                        captured.append(graph)
                    self._graphs[bucket_tokens] = tuple(captured)
            caller_stream.wait_stream(capture_stream)

    def close(self) -> None:
        self._graphs.clear()

    def bucket_for(self, tokens: int) -> int | None:
        for size in self.buckets:
            if size >= tokens:
                return size
        return None

    def forward(
        self,
        tokens: Int[Tensor, " token"],
        positions: Int[Tensor, " token"],
        attend: Attend,
    ) -> BFloat16[Tensor, "token hidden"]:
        num_tokens = len(tokens)
        bucket = self.bucket_for(num_tokens)
        if bucket is None:
            raise ValueError(f"{num_tokens} tokens exceed piecewise max {self.max_tokens}")
        with torch.cuda.device(self._device):
            self.tokens[:num_tokens].copy_(tokens, non_blocking=True)
            self.positions[:num_tokens].copy_(positions, non_blocking=True)
            if num_tokens < bucket:
                # Padding rows still run through token-wise projections, so zero them to keep
                # embedding lookups in bounds. Attention only reads [:num_tokens].
                self.tokens[num_tokens:bucket].zero_()
                self.positions[num_tokens:bucket].zero_()
            graphs = self._graphs[bucket]
            graphs[0].replay()
            queries = self.queries[:num_tokens]
            keys = self.keys[:num_tokens]
            values = self.values[:num_tokens]
            attended_slot = self.attended[:num_tokens]
            for layer in range(self._num_layers):
                attended = attend(layer, queries, keys, values)
                # Skip the copy when attention already wrote into `self.attended[:num_tokens]`.
                if attended.data_ptr() != attended_slot.data_ptr():
                    attended_slot.copy_(attended)
                graphs[layer + 1].replay()
            return self.hidden[:num_tokens]
