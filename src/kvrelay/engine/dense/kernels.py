# Kernel choices and workspace sizing for each GPU architecture.
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, cast, runtime_checkable

import torch
import torch.nn.functional as F
from flashinfer.activation import silu_and_mul as silu_and_mul
from flashinfer.fused_moe import (
    RoutingMethodType,
    cutlass_fused_moe,
    cutlass_fused_moe_workspace_size,
    trtllm_bf16_moe,
)
from flashinfer.fused_moe.core import (
    convert_to_block_layout,
    reorder_rows_for_gated_act_gemm,
)

# Use FlashInfer's RMSNorm instead of Resin's Quack CUTLASS kernels, which intermittently
# invalidated CUDA graph captures on B200.
from flashinfer.norm import fused_add_rmsnorm as fused_add_rmsnorm
from flashinfer.norm import rmsnorm as rmsnorm
from flashinfer.quantization.fp4_quantization import (
    shuffle_matrix_a as _shuffle_matrix_a,  # pyright: ignore[reportUnknownVariableType]
)
from flashinfer.tllm_enums import WeightLayout
from jaxtyping import BFloat16
from torch import Tensor

from kvrelay.models import ModelShape

__all__ = [
    "ATTENTION_WORKSPACE_BYTES",
    "BLACKWELL_LONG_QUERY_TOKENS",
    "AttentionBackend",
    "AttentionKernels",
    "CutlassMoE",
    "KernelDispatch",
    "MoEKernel",
    "TrtllmBf16MoE",
    "fused_add_rmsnorm",
    "rmsnorm",
    "silu_and_mul",
]

_shuffle_matrix = cast(Callable[[Tensor, int], Tensor], _shuffle_matrix_a)

ATTENTION_WORKSPACE_BYTES = 128 * 1024**2
# Minimum query length to route a prefill row through trtllm-gen on Blackwell. Shorter rows stay
# on FA2 because its split-KV schedule is faster for them.
BLACKWELL_LONG_QUERY_TOKENS = 256
# Tile dimensions for Blackwell's TRT-LLM BF16 MoE BlockMajorK weight layout.
_TRTLLM_EPILOGUE_TILE_M = 128
_TRTLLM_BLOCK_K = 64

_FA3_HEAD_DIMS = frozenset({64, 128, 256})


class AttentionBackend(StrEnum):
    FA2 = "fa2"
    FA3 = "fa3"
    CUTE_DSL = "cute-dsl"
    TRTLLM_GEN = "trtllm-gen"


@dataclass(frozen=True, slots=True)
class AttentionKernels:
    prefill: AttentionBackend
    long_prefill: AttentionBackend | None = None
    long_prefill_tokens: int | None = None
    decode: AttentionBackend = AttentionBackend.FA2

    def __post_init__(self) -> None:
        if (self.long_prefill is None) != (self.long_prefill_tokens is None):
            raise ValueError("long_prefill and long_prefill_tokens must be set together")
        if self.long_prefill_tokens is not None and self.long_prefill_tokens < 2:
            raise ValueError(
                f"long_prefill_tokens must be at least 2, got {self.long_prefill_tokens}"
            )

    def workspace_bytes(self) -> int:
        # Mixed steps keep separate workspaces for decode, short prefill, and optional long-query
        # prefill so their plans and concurrent attention splits do not clobber each other.
        count = 3 if self.long_prefill is not None else 2
        return count * ATTENTION_WORKSPACE_BYTES

    @classmethod
    def for_capability(
        cls, shape: ModelShape, capability: tuple[int, int] | None
    ) -> "AttentionKernels":
        major = None if capability is None else capability[0]
        fa3 = major == 9 and shape.head_dim in _FA3_HEAD_DIMS
        blackwell = major == 10 and shape.head_dim == 128
        prefill = AttentionBackend.FA3 if fa3 else AttentionBackend.FA2
        # Hopper decode stays on FA2: FlashInfer's FA3 decode wrapper uses WGMMA prefill tiles
        # without split-KV decode scheduling.
        decode = AttentionBackend.CUTE_DSL if blackwell else AttentionBackend.FA2
        return cls(
            prefill=prefill,
            long_prefill=AttentionBackend.TRTLLM_GEN if blackwell else None,
            long_prefill_tokens=BLACKWELL_LONG_QUERY_TOKENS if blackwell else None,
            decode=decode,
        )


@runtime_checkable
class MoEKernel(Protocol):
    def weight_shapes(self, shape: ModelShape) -> tuple[tuple[int, ...], tuple[int, ...]]: ...

    def pack_weights(
        self,
        w13: BFloat16[Tensor, "expert two_inner hidden"],
        w2: BFloat16[Tensor, "expert hidden inner"],
    ) -> tuple[Tensor, Tensor]: ...

    def workspace_bytes(self, shape: ModelShape, max_tokens: int, device: torch.device) -> int: ...

    def scratch_elements(self, shape: ModelShape) -> int: ...

    def __call__(
        self,
        x: BFloat16[Tensor, "token hidden"],
        gate_logits: BFloat16[Tensor, "token expert"],
        w13: Tensor,
        w2: Tensor,
        shape: ModelShape,
        max_tokens: int,
        workspace: Tensor | None,
    ) -> BFloat16[Tensor, "token hidden"]: ...


@dataclass(frozen=True, slots=True)
class TrtllmBf16MoE:
    @staticmethod
    def supports(shape: ModelShape, capability: tuple[int, int] | None) -> bool:
        return (
            capability is not None
            and capability[0] == 10
            and shape.moe
            and shape.normalize_routing
            and shape.hidden % _TRTLLM_EPILOGUE_TILE_M == 0
            and shape.expert_intermediate % _TRTLLM_EPILOGUE_TILE_M == 0
            and shape.experts >= 8
            and shape.experts % 8 == 0
        )

    def weight_shapes(self, shape: ModelShape) -> tuple[tuple[int, ...], tuple[int, ...]]:
        experts, inner = shape.experts, shape.expert_intermediate
        return (
            (experts, shape.hidden // _TRTLLM_BLOCK_K, 2 * inner, _TRTLLM_BLOCK_K),
            (experts, inner // _TRTLLM_BLOCK_K, shape.hidden, _TRTLLM_BLOCK_K),
        )

    # Shuffle one layer's [expert, out, in] weights into BlockMajorK at load time so peak VRAM
    # grows by only a single layer. FlashInfer's row-shuffle helpers require uint8 views.
    def pack_weights(
        self,
        w13: BFloat16[Tensor, "expert two_inner hidden"],
        w2: BFloat16[Tensor, "expert hidden inner"],
    ) -> tuple[Tensor, Tensor]:
        packed_w13: list[Tensor] = []
        packed_w2: list[Tensor] = []
        for expert in range(w13.shape[0]):
            reordered = reorder_rows_for_gated_act_gemm(w13[expert].view(torch.uint8)).view(
                torch.bfloat16
            )
            shuffled_w13 = _shuffle_matrix(
                reordered.view(torch.uint8), _TRTLLM_EPILOGUE_TILE_M
            ).view(torch.bfloat16)
            packed_w13.append(convert_to_block_layout(shuffled_w13, _TRTLLM_BLOCK_K))
            shuffled_w2 = _shuffle_matrix(
                w2[expert].view(torch.uint8), _TRTLLM_EPILOGUE_TILE_M
            ).view(torch.bfloat16)
            packed_w2.append(convert_to_block_layout(shuffled_w2, _TRTLLM_BLOCK_K))
        return torch.stack(packed_w13).contiguous(), torch.stack(packed_w2).contiguous()

    # trtllm_bf16_moe allocates temporary buffers per call instead of taking a persistent workspace,
    # so its activation memory is accounted for via scratch_elements() in memory.py.
    def workspace_bytes(self, shape: ModelShape, max_tokens: int, device: torch.device) -> int:
        return 0

    def scratch_elements(self, shape: ModelShape) -> int:
        return 3 * shape.experts_per_token * shape.expert_intermediate + 5 * shape.experts

    def __call__(
        self,
        x: BFloat16[Tensor, "token hidden"],
        gate_logits: BFloat16[Tensor, "token expert"],
        w13: Tensor,
        w2: Tensor,
        shape: ModelShape,
        max_tokens: int,
        workspace: Tensor | None,
    ) -> BFloat16[Tensor, "token hidden"]:
        result = trtllm_bf16_moe(
            routing_logits=gate_logits.float(),
            routing_bias=None,
            hidden_states=x,
            gemm1_weights=w13,
            gemm2_weights=w2,
            num_experts=shape.experts,
            top_k=shape.experts_per_token,
            n_group=None,
            topk_group=None,
            intermediate_size=shape.expert_intermediate,
            local_expert_offset=0,
            local_num_experts=shape.experts,
            routed_scaling_factor=1.0,
            routing_method_type=RoutingMethodType.Renormalize,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            enable_pdl=True,
            tune_max_num_tokens=max_tokens,
        )
        return result[0] if isinstance(result, list) else result


@dataclass(frozen=True, slots=True)
class CutlassMoE:
    # Fusing top-k reduction into GEMM2 uses non-associative atomics, which breaks Resin's exact
    # CUDA-graph replay check and bitwise graph-vs-eager tests.
    fused_finalize: bool = False

    def weight_shapes(self, shape: ModelShape) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # Up projection comes before gate in FlashInfer's gated MoE layout.
        experts, inner = shape.experts, shape.expert_intermediate
        return (experts, 2 * inner, shape.hidden), (experts, shape.hidden, inner)

    def pack_weights(
        self,
        w13: BFloat16[Tensor, "expert two_inner hidden"],
        w2: BFloat16[Tensor, "expert hidden inner"],
    ) -> tuple[Tensor, Tensor]:
        return w13, w2

    def workspace_bytes(self, shape: ModelShape, max_tokens: int, device: torch.device) -> int:
        return cutlass_fused_moe_workspace_size(
            max_tokens,
            shape.hidden,
            shape.expert_intermediate,
            shape.experts,
            shape.experts_per_token,
            x_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            use_fused_finalize=self.fused_finalize,
            device=device,
        )

    def scratch_elements(self, shape: ModelShape) -> int:
        # Router logits and fp32 probabilities. Expert activations live in the persistent workspace.
        return 5 * shape.experts

    def __call__(
        self,
        x: BFloat16[Tensor, "token hidden"],
        gate_logits: BFloat16[Tensor, "token expert"],
        w13: Tensor,
        w2: Tensor,
        shape: ModelShape,
        max_tokens: int,
        workspace: Tensor | None,
    ) -> BFloat16[Tensor, "token hidden"]:
        probabilities = F.softmax(gate_logits, dim=-1, dtype=torch.float32)
        weights, chosen = probabilities.topk(shape.experts_per_token, dim=-1)
        if shape.normalize_routing:
            weights = weights / weights.sum(-1, keepdim=True)
        output = torch.empty_like(x)
        cutlass_fused_moe(
            input=x,
            token_selected_experts=chosen.int(),
            token_final_scales=weights.to(x.dtype).float(),
            fc1_expert_weights=w13,
            fc2_expert_weights=w2,
            output_dtype=torch.bfloat16,
            quant_scales=[],
            output=output,
            tune_max_num_tokens=max_tokens,
            enable_pdl=False,
            use_fused_finalize=self.fused_finalize,
            workspace_buffer=workspace,
        )
        return output


@dataclass(frozen=True, slots=True)
class KernelDispatch:
    attention: AttentionKernels
    moe: MoEKernel | None = None

    @classmethod
    def for_device(cls, shape: ModelShape, device: torch.device | None) -> "KernelDispatch":
        capability = (
            torch.cuda.get_device_capability(device)
            if device is not None and device.type == "cuda"
            else None
        )
        return cls.for_capability(shape, capability)

    @classmethod
    def for_capability(
        cls, shape: ModelShape, capability: tuple[int, int] | None
    ) -> "KernelDispatch":
        attention = AttentionKernels.for_capability(shape, capability)
        moe: MoEKernel | None = None
        if shape.moe:
            moe = TrtllmBf16MoE() if TrtllmBf16MoE.supports(shape, capability) else CutlassMoE()
        return cls(attention=attention, moe=moe)
