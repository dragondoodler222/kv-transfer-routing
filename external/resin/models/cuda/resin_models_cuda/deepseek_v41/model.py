# Base configuration fields adapted from DeepSeek-V4-Flash-0731 (MIT).
"""DeepSeek V4.1's shared-KV/CED and shifted-HC text architecture.

Checkpoint attention, residual, expert, and image semantics live in this
family; checkpoint repository Python is never imported.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import torch
from torch import nn
from torch.nn import functional as F

from resin.backend.balanced_routing import BalancedRoutingMixin
from resin.backend.cuda.context_parallel import ContextParallelTokens
from resin.backend.cuda.parallel import (
    TensorParallelContext,
    TensorParallelLayout,
    TensorShard,
)
from resin.backend.layers import RMSNorm
from resin.backend.loading import prepare_model
from resin_models_cuda.deepseek_v41.attention import (
    fused_attention,
    pack_kv,
    prefill_inputs,
    store_attention_kv,
    store_kv,
)
from resin_models_cuda.deepseek_v41.experts import MoE, MoEWeights, RoutedExperts
from resin_models_cuda.deepseek_v41.hc import (
    HCLazyPost,
    materialize,
    mega_transition,
    prenorm,
)
from resin_models_cuda.deepseek_v41.kernels import (
    hc_split_sinkhorn,
)
from resin_models_cuda.deepseek_v41.linear import Linear, SharedExpert
from resin_models_cuda.deepseek_v41.primitives import (
    ParallelEmbedding,
    ParallelHead,
    apply_rotary_emb,
    precompute_freqs_cis,
)


@dataclass
class ModelArgs:
    """Checkpoint-owned DeepSeek V4.1 hyperparameters."""

    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 0
    n_heads: int = 64
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # mqa
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 0, 2, 1, 2, 1, 2, 0)
    # yarn
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # index
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    # hc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # dspark
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    kv_source_layers: tuple[int, ...] = ()
    index_source_layers: tuple[int, ...] = ()
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 8
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 0
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 0
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    image_token_id: int = 129264
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3

    def expert_intermediate_shard(self, layout: TensorParallelLayout) -> TensorShard:
        """Partition complete quantization blocks across expert tensor ranks."""

        alignment = 128 if self.expert_dtype == "fp4" or self.dtype == "fp8" else 1
        return layout.aligned_shard(
            self.moe_inter_dim, alignment=alignment, name="moe_inter_dim"
        )


class Gate(BalancedRoutingMixin, nn.Module):
    def __init__(self, args):
        super().__init__()
        self.topk, self.dim = args.n_activated_experts, args.dim
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        self.bias = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32)
        )
        self.bias_vl = (
            nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))
            if args.vision_n_layers
            else None
        )
        self.image_token_id = args.image_token_id
        self.temperature, self.route_scale = args.gate_temp, args.route_scale
        self.normalized, self.score_func = args.norm_topk_prob, args.score_func

    def forward(self, hidden, input_ids):
        scores = F.linear(hidden.float(), self.weight.float()) / self.temperature
        scores = (
            scores.softmax(-1)
            if self.score_func == "softmax"
            else scores.sigmoid()
            if self.score_func == "sigmoid"
            else F.softplus(scores).sqrt()
        )
        if self.balanced_routing is not None:
            indices = self.balanced_routing.indices(scores, self.topk)
        else:
            bias = self.bias
            if self.bias_vl is not None and input_ids is not None:
                bias = torch.where(
                    (input_ids == self.image_token_id)[..., None], self.bias_vl, bias
                )
            indices = (scores + bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(-1, indices)
        if self.normalized and self.topk > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices.int()


class Compressor(nn.Module):
    """Checkpoint layout and reference pooling; lowered to PreparedCompressor."""

    def __init__(self, args, layer):
        super().__init__()
        self.layer, self.ratio = layer, args.compress_ratios[layer]
        self.wkv = Linear(
            args.dim,
            args.head_dim,
            dtype=torch.float32 if self.ratio > 1 else torch.bfloat16,
        )
        if self.ratio > 1:
            self.wgate = Linear(args.dim, args.head_dim, dtype=torch.float32)
        self.norm = RMSNorm(args.head_dim, args.norm_eps)

    def forward(self, hidden, positions, cache, *, metadata=None, prefill=False):
        if self.ratio == 1:
            return self.norm(self.wkv(hidden))
        values, scores = self.wkv(hidden.float()), self.wgate(hidden.float())
        vr, sr = cache.compressor_rows(self.layer, positions)
        pool = cache.compressor_values
        pool.index_copy_(0, vr.flatten(), values.reshape(-1, values.shape[-1]))
        pool.index_copy_(0, sr.flatten(), scores.reshape(-1, scores.shape[-1]))
        group = (
            positions[..., None]
            - positions[..., None].remainder(self.ratio)
            + torch.arange(self.ratio, device=hidden.device)
        )
        vr, sr = cache.compressor_rows(self.layer, group)
        latent = (pool[vr] * pool[sr].softmax(-2)).sum(-2).to(hidden.dtype)
        return self.norm(latent)


class Indexer(nn.Module):
    def __init__(self, args, layer, tp):
        super().__init__()
        self.layer, self.ratio = layer, args.compress_ratios[layer]
        self.owns_k = layer in args.kv_source_layers
        self.n_heads, self.local_heads = (
            args.index_n_heads,
            args.index_n_heads // tp.size,
        )
        self.head_dim, self.rope_dim = args.index_head_dim, args.rope_head_dim
        self.topk = args.index_topk
        self.max_kv_len = args.max_seq_len // self.ratio
        self.candidate_source = args.candidate_source_layer
        self.candidate_topk, self.block_size = (
            args.candidate_topk_blocks,
            args.candidate_block_size,
        )
        self.wq_b = Linear(
            args.q_lora_rank,
            args.index_n_heads * args.index_head_dim,
            tensor_parallel=tp,
            axis=0,
        )
        self.weights_proj = Linear(
            args.dim,
            args.index_n_heads,
            dtype=torch.bfloat16,
            tensor_parallel=tp,
            axis=0,
        )
        if self.owns_k:
            self.wk = Linear(args.head_dim, args.index_head_dim, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(args.index_head_dim, args.norm_eps)
        self.allreduce = tp.sum
        self.prefill_weights_proj = self.prefill_wk = None

    def forward(
        self,
        hidden,
        qr,
        latent,
        positions,
        capacity,
        cache,
        freqs,
        runtime,
        *,
        query=None,
        prefill=False,
    ):
        from resin_models_cuda.deepseek_v41.indexer import paged_index

        query = self.wq_b(qr) if query is None else query
        return paged_index(
            self,
            hidden,
            query,
            latent,
            positions,
            capacity,
            cache,
            freqs,
            runtime,
            prefill=prefill,
        )


class Attention(nn.Module):
    freqs_cis: torch.Tensor
    project_input: Callable
    project_query: Callable

    def __init__(self, layer, args, tp):
        super().__init__()
        if tp.size != 1:
            raise ValueError("DeepSeek-V4.1 MLA has one KV head and requires attn_tp=1")
        self.layer_id, self.dim, self.head_dim = layer, args.dim, args.head_dim
        self.q_lora_rank, self.rope_head_dim = args.q_lora_rank, args.rope_head_dim
        self.n_local_heads, self.n_local_groups = (
            args.n_heads // tp.size,
            args.o_groups // tp.size,
        )
        self.window_size, self.ratio = args.window_size, args.compress_ratios[layer]
        self.o_lora_rank, self.softmax_scale = args.o_lora_rank, args.head_dim**-0.5
        self.wq_a, self.wkv = (
            Linear(args.dim, args.q_lora_rank),
            Linear(args.dim, args.head_dim),
        )
        self.q_norm, self.kv_norm = (
            RMSNorm(args.q_lora_rank, args.norm_eps),
            RMSNorm(args.head_dim, args.norm_eps),
        )
        self.wq_b = Linear(
            args.q_lora_rank, args.n_heads * args.head_dim, tensor_parallel=tp, axis=0
        )
        self.wo_a = Linear(
            args.n_heads * args.head_dim // args.o_groups,
            args.o_groups * args.o_lora_rank,
            tensor_parallel=tp,
            axis=0,
        )
        self.wo_b = Linear(
            args.o_groups * args.o_lora_rank, args.dim, tensor_parallel=tp, axis=1
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32)
        )
        if layer in args.kv_source_layers:
            self.compressor = Compressor(args, layer)
        if layer in args.index_source_layers:
            self.indexer = Indexer(args, layer, tp)
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                args.rope_head_dim,
                args.max_seq_len,
                args.original_seq_len if self.ratio else 0,
                args.compress_rope_theta if self.ratio else args.rope_theta,
                args.rope_factor,
                args.beta_fast,
                args.beta_slow,
            ),
            persistent=False,
        )
        self.prefill_project = self.prefill_query = self.prefill_finish = None
        self.prefill_store_projection = None

    def _project(self, hidden):
        if hasattr(self, "project_input"):
            return self.project_input(hidden)
        return self.q_norm(self.wq_a(hidden)), self.wkv(hidden)

    def _finish(self, output, positions):
        from resin_models_cuda.deepseek_v41.attention import finish_output

        return finish_output(self, output).reshape(*positions.shape, -1)

    def store(self, hidden, positions, cache, *, metadata=None, prefill=False):
        metadata = cache.prepare_metadata(positions) if metadata is None else metadata
        positions = metadata.positions
        operation = getattr(self, "prefill_store_projection", None) if prefill else None
        kv = (operation if operation is not None else self.wkv)(hidden)
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                kv,
                positions,
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
            )
            return
        kv = self.kv_norm(kv)
        apply_rotary_emb(kv[..., -self.rope_head_dim :], self.freqs_cis[positions])
        store_kv(
            cache.window_cache(self.layer_id),
            metadata.slot_mapping_store_swa,
            pack_kv(kv),
        )

    def _store_compressed_kv(self, latent, metadata, cache):
        positions = metadata.positions_c[self.ratio]
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                latent,
                positions,
                cache.compressed_cache(self.layer_id),
                metadata.slot_mapping_store_ca[self.ratio],
                compressed=True,
            )
        else:
            apply_rotary_emb(
                latent[..., -self.rope_head_dim :], self.freqs_cis[positions]
            )
            store_kv(
                cache.compressed_cache(self.layer_id),
                metadata.slot_mapping_store_ca[self.ratio],
                pack_kv(latent, fp4=True),
            )

    def prepare_shared_kv(self, hidden, positions, cache, runtime):
        """Write complete C1 main/index history before consumer queries compact."""
        from resin_models_cuda.deepseek_v41.indexer import store_index_kv

        metadata = runtime["metadata"]
        latent = self.compressor(
            hidden, positions, cache, metadata=metadata, prefill=True
        )
        store_index_kv(
            self.indexer, latent, cache, self.freqs_cis, metadata, prefill=True
        )
        self._store_compressed_kv(latent, metadata, cache)
        runtime.setdefault("full_index_kv_stored", set()).add(self.layer_id)

    def forward(
        self,
        hidden,
        positions,
        capacity,
        cache,
        runtime,
        context_parallel=None,
        *,
        prefill=False,
    ):
        metadata = runtime.get("metadata")
        if metadata is None:
            metadata = runtime["metadata"] = cache.prepare_metadata(positions)
        positions = metadata.positions
        # Prefill projection callbacks adapt one sequence to flat graph rows;
        # decode and verification retain their independent batch dimension.
        qr, kv = (
            self.prefill_project if prefill and self.prefill_project else self._project
        )(hidden)
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                kv,
                positions,
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
            )
        else:
            kv = self.kv_norm(kv)
            apply_rotary_emb(kv[..., -self.rope_head_dim :], self.freqs_cis[positions])
            store_kv(
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
                pack_kv(kv),
            )
        project_query = (
            self.prefill_query
            if prefill and self.prefill_query
            else getattr(self, "project_query", None)
        )
        projected = project_query(qr) if project_query else self.wq_b(qr)
        query, index_query = (
            projected if isinstance(projected, tuple) else (projected, None)
        )
        latent = (
            self.compressor(
                hidden, positions, cache, metadata=metadata, prefill=prefill
            )
            if hasattr(self, "compressor")
            and self.layer_id not in runtime.get("full_index_kv_stored", ())
            else None
        )
        if hasattr(self, "indexer"):
            runtime["index_source"] = self.layer_id
            runtime["indices"] = self.indexer(
                hidden,
                qr,
                latent,
                positions,
                capacity,
                cache,
                self.freqs_cis,
                runtime,
                query=index_query,
                prefill=prefill,
            )
        if latent is not None:
            self._store_compressed_kv(latent, metadata, cache)
        if context_parallel is not None:
            query, positions = (
                query.index_select(1, context_parallel.token_indices),
                positions.index_select(1, context_parallel.token_indices),
            )
            if not positions.shape[1]:
                return context_parallel.gather(hidden.new_empty(0, self.dim))[None]
        query = query.unflatten(-1, (self.n_local_heads, self.head_dim))
        indices = metadata.kv_swa_index
        if context_parallel is not None:
            indices = indices.index_select(1, context_parallel.token_indices)
        extra_cache = extra_indices = None
        if self.ratio:
            extra_cache = cache.compressed_cache(self.layer_id)
            if not prefill:
                extra_indices = metadata.compressed_indices(
                    runtime["index_source"], self.ratio, runtime["indices"]
                )
                if context_parallel is not None:
                    extra_indices = extra_indices.index_select(
                        1, context_parallel.token_indices
                    )
        if prefill:
            values, indices = prefill_inputs(self, cache, metadata, capacity, runtime)
            if context_parallel is not None:
                indices = indices.index_select(1, context_parallel.token_indices)
            output = fused_attention(
                self, query, positions, values[:, None], indices, prefill=True
            )
        else:
            output = fused_attention(
                self,
                query,
                positions,
                cache.window_cache(self.layer_id),
                indices,
                extra_cache=extra_cache,
                extra_indices=extra_indices,
            )
        output = (
            self.prefill_finish if prefill and self.prefill_finish else self._finish
        )(output, positions)
        return (
            context_parallel.gather(output.squeeze(0))[None]
            if context_parallel is not None
            else output
        )

    def forward_prefill_packed(
        self,
        hidden,
        lengths,
        positions_list,
        capacities,
        caches,
        runtimes,
    ):
        """Run token-wise attention projections once across all packed sequences.

        Prefill tensor graphs pad each call up to a captured bucket (up to prefill_chunk_size).
        Running project, query and finish once over the packed token stream avoids repeating
        padded GEMMs per sequence while keeping KV storage, indexing and sparse attention isolated
        per sequence.
        """
        qr, kv = (self.prefill_project if self.prefill_project else self._project)(
            hidden
        )
        project_query = (
            self.prefill_query
            if self.prefill_query
            else getattr(self, "project_query", None)
        )
        projected = project_query(qr) if project_query else self.wq_b(qr)
        query, index_query = (
            projected if isinstance(projected, tuple) else (projected, None)
        )
        query = query.unflatten(-1, (self.n_local_heads, self.head_dim))

        parts = []
        seq_positions_list = []
        offset = 0
        for index, count in enumerate(lengths):
            end = offset + count
            cache = caches[index]
            runtime = runtimes[index]
            metadata = runtime.get("metadata")
            if metadata is None:
                metadata = runtime["metadata"] = cache.prepare_metadata(
                    positions_list[index]
                )
            positions = metadata.positions
            seq_positions_list.append(positions)
            seq_hidden = hidden[:, offset:end]
            seq_qr = qr[:, offset:end]
            seq_kv = kv[:, offset:end]
            seq_query = query[:, offset:end]
            seq_index_query = (
                None if index_query is None else index_query[:, offset:end]
            )
            if hasattr(self, "cos_sin"):
                store_attention_kv(
                    self,
                    seq_kv,
                    positions,
                    cache.window_cache(self.layer_id),
                    metadata.slot_mapping_store_swa,
                )
            else:
                seq_kv = self.kv_norm(seq_kv)
                apply_rotary_emb(
                    seq_kv[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
                store_kv(
                    cache.window_cache(self.layer_id),
                    metadata.slot_mapping_store_swa,
                    pack_kv(seq_kv),
                )
            latent = (
                self.compressor(
                    seq_hidden, positions, cache, metadata=metadata, prefill=True
                )
                if hasattr(self, "compressor")
                and self.layer_id not in runtime.get("full_index_kv_stored", ())
                else None
            )
            if hasattr(self, "indexer"):
                runtime["index_source"] = self.layer_id
                runtime["indices"] = self.indexer(
                    seq_hidden,
                    seq_qr,
                    latent,
                    positions,
                    capacities[index],
                    cache,
                    self.freqs_cis,
                    runtime,
                    query=seq_index_query,
                    prefill=True,
                )
            if latent is not None:
                self._store_compressed_kv(latent, metadata, cache)
            values, indices = prefill_inputs(
                self, cache, metadata, capacities[index], runtime
            )
            parts.append(
                fused_attention(
                    self, seq_query, positions, values[:, None], indices, prefill=True
                )
            )
            offset = end

        if len(parts) == 1:
            combined = parts[0]
        elif isinstance(parts[0], tuple):
            combined = tuple(
                torch.cat([part[k] for part in parts], dim=0)
                for k in range(len(parts[0]))
            )
        else:
            combined = torch.cat(parts, dim=0)
        packed_positions = (
            seq_positions_list[0]
            if len(seq_positions_list) == 1
            else torch.cat(seq_positions_list, dim=1)
        )
        return (self.prefill_finish if self.prefill_finish else self._finish)(
            combined, packed_positions
        )


class Block(nn.Module):
    main_norm: RMSNorm
    main_proj: Linear
    norm: RMSNorm
    markov_head: Any
    confidence_head: Any
    engram: Any
    """Shifted HC: attention consumes the previous FFN's pre-mix."""

    def __init__(self, layer, args, tp, ep, etp, engram=None):
        super().__init__()
        self.layer_id, self.args = layer, args
        self.attn = Attention(layer, args, tp)
        moe_args = (
            replace(
                args,
                n_routed_experts=args.dspark_n_routed_experts or args.n_routed_experts,
                n_activated_experts=args.dspark_n_activated_experts
                or args.n_activated_experts,
            )
            if layer >= args.n_layers
            else args
        )
        self.ffn: Any = MoEWeights(
            layer,
            moe_args,
            Gate(moe_args),
            SharedExpert(args),
            expert_parallel=ep,
            expert_tensor_parallel=etp,
        )
        self.engram = engram
        self.attn_norm, self.ffn_norm = (
            RMSNorm(args.dim, args.norm_eps),
            RMSNorm(args.dim, args.norm_eps),
        )
        self.prefill_ffn = None
        self.lazy_hc = False
        for name in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{name}_fn",
                nn.Parameter(
                    torch.empty(
                        (2 + args.hc_mult) * args.hc_mult,
                        args.hc_mult * args.dim,
                        dtype=torch.float32,
                    )
                ),
            )
            setattr(
                self,
                f"hc_{name}_base",
                nn.Parameter(
                    torch.empty((2 + args.hc_mult) * args.hc_mult, dtype=torch.float32)
                ),
            )
            setattr(
                self,
                f"hc_{name}_scale",
                nn.Parameter(torch.empty(3, dtype=torch.float32)),
            )

    def mixes(self, hidden, name):
        mixed = prenorm(hidden, getattr(self, f"hc_{name}_fn"), self.args.norm_eps)
        return hc_split_sinkhorn(
            mixed,
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            self.args.hc_mult,
            self.args.hc_sinkhorn_iters,
            self.args.hc_eps,
        )

    @staticmethod
    def collapse(hidden, pre):
        return (hidden.float() * pre[..., None]).sum(-2).to(hidden.dtype)

    @staticmethod
    def expand(output, residual, post, comb):
        return (
            post[..., None] * output[..., None, :]
            + (comb[..., None] * residual.unsqueeze(-2)).sum(-3)
        ).to(output.dtype)

    def forward(self, hidden, pre, ids, attention, *, prefill=False):
        if self.lazy_hc:
            if isinstance(pre, HCLazyPost):
                value, state = mega_transition(self, hidden, pre, "attn")
            else:
                current_pre, post, comb = self.mixes(hidden, "attn")
                value = self.attn_norm(self.collapse(hidden, pre))
                state = HCLazyPost(hidden, current_pre, post, comb)
            output = attention(value)
            prepared = not prefill
            value, state = mega_transition(
                self, output, state, "ffn", prepare_ffn=prepared
            )
            output = (
                self.ffn.forward_prepared(value, None)
                if prepared
                else (self.prefill_ffn or self.ffn)(value, ids)
            )
            return output, state
        residual = hidden
        attn_pre, post, comb = self.mixes(hidden, "attn")
        output = attention(self.attn_norm(self.collapse(hidden, pre)))
        residual = self.expand(output, residual, post, comb)
        ffn_pre, post, comb = self.mixes(residual, "ffn")
        hidden = self.ffn_norm(self.collapse(residual, attn_pre))
        output = (self.prefill_ffn or self.ffn)(hidden, ids if prefill else None)
        return self.expand(output, residual, post, comb), ffn_pre


@dataclass(frozen=True)
class PrefillSequence:
    """One sequence's prompt chunk for `Transformer.forward_prefill_packed`."""

    input_ids: torch.Tensor
    start_position: int
    cache: Any
    replay_start: int | None = None


class MarkovHead(nn.Module):
    def __init__(self, args, tp):
        super().__init__()
        self.embed = ParallelEmbedding(
            args.vocab_size, args.dspark_markov_rank, tensor_parallel=tp
        )
        self.head = ParallelHead(
            args.vocab_size, args.dspark_markov_rank, tensor_parallel=tp
        )

    def forward(self, ids):
        embedded = self.embed(ids)
        return self.head(embedded, full_logits=True), embedded


class ConfidenceHead(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.proj = Linear(input_dim, 1, dtype=torch.float32)

    def forward(self, hidden, markov_embed):
        return self.proj(torch.cat((hidden, markov_embed), -1).float()).squeeze(-1)


class Transformer(nn.Module):
    layers: Sequence[Block]
    mtp: Sequence[Block]
    """The V4.1 model on Engine-owned pages; no per-request Python state."""

    def __init__(
        self, args, *, tensor_parallel=None, parallel_groups=None, tokenizer=None
    ):
        super().__init__()
        tp = tensor_parallel or TensorParallelContext()
        if tp.size != 1 or (
            parallel_groups is not None and parallel_groups.attn_tp.size != 1
        ):
            raise ValueError("DeepSeek-V4.1 MLA has one KV head and requires attn_tp=1")
        ep = (
            TensorParallelLayout(
                rank=parallel_groups.ep.local_rank, size=parallel_groups.ep.size
            )
            if parallel_groups
            else tp.layout
        )
        etp = (
            TensorParallelLayout(
                rank=parallel_groups.expert_tp.local_rank,
                size=parallel_groups.expert_tp.size,
            )
            if parallel_groups
            else TensorParallelLayout()
        )
        args.expert_intermediate_shard(etp)
        ep.even_shard(args.n_routed_experts, name="n_routed_experts")
        if args.n_mtp_layers:
            ep.even_shard(args.dspark_n_routed_experts, name="dspark_n_routed_experts")
        self.args, self.parallel_groups, self.tp = args, parallel_groups, tp
        self.embed = ParallelEmbedding(args.vocab_size, args.dim, tensor_parallel=tp)
        self.layers = cast(
            Sequence[Block],
            nn.ModuleList(Block(i, args, tp, ep, etp) for i in range(args.n_layers)),
        )
        self.mtp = cast(
            Sequence[Block],
            nn.ModuleList(
                Block(args.n_layers + i, args, tp, ep, etp)
                for i in range(args.n_mtp_layers)
            ),
        )
        self.norm, self.head = (
            RMSNorm(args.dim, args.norm_eps),
            ParallelHead(args.vocab_size, args.dim, tensor_parallel=tp),
        )
        self.hc_mult = args.hc_mult
        self.vision = None
        if args.vision_n_layers:
            from resin_models_cuda.deepseek_v41.vision import Aligner, ViT

            self.vision, self.aligner = ViT(args), Aligner(args)
            for name in ("image_start", "image_end", "image_newline"):
                self.register_parameter(name, nn.Parameter(torch.empty(args.dim)))
        self.dspark_block_size, self.dspark_noise_token_id = (
            args.dspark_block_size,
            args.dspark_noise_token_id,
        )
        self.target_layer_ids = frozenset(
            args.dspark_target_layer_ids if self.mtp else ()
        )
        self.prefill_boundary = next(
            (
                layer
                for layer in args.kv_source_layers
                if args.compress_ratios[layer] == 1
            ),
            None,
        )
        if args.engram_layer_ids:
            from resin_models_cuda.deepseek_v41.embedding import ShardedEmbeddingLookup
            from resin_models_cuda.deepseek_v41.engram import (
                Engram,
                EngramRuntime,
                NgramHash,
            )

            self.engram_hash = NgramHash(args, tokenizer)
            lookup = (
                ShardedEmbeddingLookup(
                    parallel_groups.device_domain, args.engram_head_dim
                )
                if parallel_groups is not None
                and parallel_groups.device_domain.size > 1
                else None
            )
            for layer in self.layers:
                if layer.layer_id in args.engram_layer_ids:
                    layer.engram = Engram(args, layer.layer_id, lookup=lookup)
            self.engram_runtime = EngramRuntime(
                {
                    layer.layer_id: layer.engram
                    for layer in self.layers
                    if layer.engram is not None
                }
            )
        else:
            self.engram_hash = None
        if self.mtp:
            first, last = self.mtp[0], self.mtp[-1]
            first.main_proj = Linear(
                args.dim * len(args.dspark_target_layer_ids), args.dim
            )
            first.main_norm = RMSNorm(args.dim, args.norm_eps)
            last.norm = RMSNorm(args.dim, args.norm_eps)
            last.markov_head = MarkovHead(args, tp)
            last.confidence_head = ConfidenceHead(args.dim + args.dspark_markov_rank)

    def prepare_weights(self, reducer, *, expert_backend="flashinfer", max_tokens=1):
        from resin_models_cuda.deepseek_v41.engram import Engram

        collective = None
        if expert_backend == "deepgemm":
            from resin_models_cuda.mega_moe import MegaMoeCollective

            if self.parallel_groups is None:
                raise ValueError("DeepGEMM requires explicit parallel groups")
            if self.args.hc_mult != 4 or self.args.dim % 1024:
                raise ValueError(
                    "DeepGEMM shifted HC requires hc_mult=4 and dim divisible by 1024"
                )
            collective = MegaMoeCollective(self.parallel_groups.ep, max_tokens)
            if self.engram_hash is not None:
                # DeepGEMM requires every SM for its persistent grid barriers
                # (get_num_sms_for_mega_moe). Complete NCCL table fetches before
                # entering that grid so resident NCCL kernels cannot block it.
                self.engram_runtime.overlap = False
        elif expert_backend != "flashinfer":
            raise ValueError(f"unknown expert backend: {expert_backend}")

        def lower(source):
            if isinstance(source, Engram):
                source.prepare_gate()
            if isinstance(source, Attention):
                from resin_models_cuda.deepseek_v41.attention import prepare_attention

                prepare_attention(source)
            if isinstance(source, Block) and collective is not None:
                source.lazy_hc = True
            if isinstance(source, ParallelHead):
                from resin_models_cuda.deepseek_v41.linear import PreparedVocabHead

                return PreparedVocabHead(source)
            if isinstance(source, Linear):
                from resin_models_cuda.deepseek_v41.linear import prepare_linear

                return prepare_linear(source)
            if not isinstance(source, MoEWeights):
                return source
            if collective is not None:
                from resin_models_cuda.deepseek_v41.experts import prepare_mega_moe

                return prepare_mega_moe(source, collective)
            return MoE(
                source,
                RoutedExperts(
                    source,
                    reduce=reducer,
                    block_size=32,
                    scale_fmt="ue8m0",
                    scale_dtype=torch.float8_e8m0fnu,
                    groups=self.parallel_groups,
                ),
            )

        prepare_model(
            self,
            lower,
        )

    def set_allreduce(self, reducer, *, indexer_reducer=None):
        for module in self.modules():
            if (
                isinstance(module, ParallelEmbedding)
                or isinstance(module, Linear)
                and module.axis == 1
            ):
                module.allreduce = reducer
            elif isinstance(module, Indexer):
                module.allreduce = indexer_reducer or reducer

    def forward_experts_empty(self, *, stage="target", prefill=False):
        hooks = (
            self.engram_runtime.fetch(None)
            if stage == "target" and self.engram_hash is not None
            else {}
        )
        for layer in self.layers if stage == "target" else self.mtp:
            if layer.engram is not None:
                hooks[layer.layer_id]()
            if prefill:
                weight = self.embed.weight
                operation = layer.prefill_ffn
                if operation is None:
                    raise RuntimeError("empty prefill requires prepared FFN callbacks")
                operation(
                    weight.new_empty((0, self.args.dim)),
                    weight.new_empty((0,), dtype=torch.int64),
                )
            else:
                layer.ffn.forward_empty()

    def _run(
        self,
        ids,
        positions,
        capacity,
        cache,
        cp=None,
        *,
        prefill=False,
        replay_start=None,
        replay_indices=None,
        inputs_embeds=None,
    ):
        metadata = cache.prepare_metadata(positions)
        positions = metadata.positions
        text_mask = (
            ids != self.args.image_token_id
            if prefill and self.vision is not None
            else None
        )
        hashes = (
            self.engram_hash(ids, positions, cache, text_mask)
            if self.engram_hash is not None
            else None
        )
        hooks = self.engram_runtime.fetch(hashes) if hashes is not None else {}
        hidden = self.embed(ids) if inputs_embeds is None else inputs_embeds
        hidden = hidden.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        runtime, collected = {"metadata": metadata}, []
        for layer in self.layers:
            if (
                prefill
                and replay_start is not None
                and layer.layer_id == self.prefill_boundary
            ):
                from resin_models_cuda.deepseek_v41.yoco import compact_runtime

                # The C1 source observes every producer row. Consumer queries
                # and their residual streams only retain the final rectangle.
                full_value = (
                    mega_transition(layer, hidden, pre, "attn")[0]
                    if isinstance(pre, HCLazyPost)
                    else layer.attn_norm(Block.collapse(hidden, pre))
                )
                layer.attn.prepare_shared_kv(full_value, positions, cache, runtime)
                del full_value
                assert replay_indices is not None
                hidden = hidden.index_select(1, replay_indices)
                pre = (
                    HCLazyPost(
                        *(
                            value.index_select(1, replay_indices)
                            for value in (pre.residual, pre.pre, pre.post, pre.comb)
                        )
                    )
                    if isinstance(pre, HCLazyPost)
                    else pre.index_select(1, replay_indices)
                )
                ids = ids.index_select(1, replay_indices)
                if text_mask is not None:
                    text_mask = text_mask.index_select(1, replay_indices)
                runtime = compact_runtime(
                    runtime, replay_indices, swa_start=replay_start
                )
                positions = runtime["metadata"].positions
                if cp is not None:
                    cp = ContextParallelTokens(
                        (ids.shape[1],),
                        cp.group,
                        device=ids.device,
                        distributed=cp.distributed,
                    )
            # Engram and feature taps observe all residual streams. Everywhere
            # else, keep the previous post-mix lazy so the next HC can fuse it.
            if isinstance(pre, HCLazyPost) and (
                layer.engram is not None or layer.layer_id in self.target_layer_ids
            ):
                hidden, pre = materialize(hidden, pre), pre.pre
            if layer.engram is not None:
                assert hashes is not None
                hidden = layer.engram(
                    hidden,
                    token_mask=text_mask,
                    embed_hook=hooks[layer.layer_id],
                    prefill=prefill,
                )
            if layer.layer_id in self.target_layer_ids:
                collected.append(hidden.mean(-2))
            hidden, pre = layer(
                hidden,
                pre,
                ids,
                lambda value, layer=layer: layer.attn(
                    value, positions, capacity, cache, runtime, cp, prefill=prefill
                ),
                prefill=prefill,
            )
        if isinstance(pre, HCLazyPost):
            hidden, pre = materialize(hidden, pre), pre.pre
        return self.norm(Block.collapse(hidden, pre)), torch.cat(
            collected, -1
        ) if collected else None

    @torch.inference_mode()
    def forward_prefill(
        self,
        input_ids,
        start_position,
        *,
        cache,
        return_hidden=False,
        replay_start=None,
        compact_replay=True,
        inputs_embeds=None,
    ):
        positions = (
            start_position
            + torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        )
        cp = (
            ContextParallelTokens(
                (input_ids.shape[1],),
                self.parallel_groups.cp,
                device=input_ids.device,
                distributed=self.parallel_groups.distributed,
            )
            if self.parallel_groups is not None and self.parallel_groups.cp.size > 1
            else None
        )
        hidden, main = self._run(
            input_ids,
            positions,
            start_position + input_ids.shape[1],
            cache,
            cp,
            prefill=True,
            inputs_embeds=inputs_embeds,
            replay_start=replay_start,
            replay_indices=(
                torch.arange(
                    min(max(replay_start - start_position, 0), input_ids.shape[1] - 1)
                    if compact_replay
                    else 0,
                    input_ids.shape[1],
                    device=input_ids.device,
                )
                if replay_start is not None
                else None
            ),
        )
        return (hidden if return_hidden else self.head(hidden)), main

    @torch.inference_mode()
    def forward_prefill_packed(self, sequences, *, compact_replay=True):
        """Prefill several sequences in one pass, packed into one token stream.

        Everything but attention works token by token, so it runs once over
        the packed stream: each routed-expert layer is one expert round for
        all of them. One sequence per pass paid that round's fixed cost (most
        of a short prompt's prefill) per sequence. Attention, its SWA replay
        compaction and Engram hashing run per sequence, over its own cache.
        Returns each sequence's last-position logits, [sequences, vocab], and
        its DSpark main block, if the checkpoint has one.
        """
        if self.parallel_groups is not None and self.parallel_groups.cp.size > 1:
            raise ValueError("packed prefill takes no context parallelism")
        caches = [sequence.cache for sequence in sequences]
        lengths = [sequence.input_ids.shape[1] for sequence in sequences]
        capacities = [
            sequence.start_position + count
            for sequence, count in zip(sequences, lengths, strict=True)
        ]
        metadata = [
            sequence.cache.prepare_metadata(
                sequence.start_position
                + torch.arange(count, device=sequence.input_ids.device)[None]
            )
            for sequence, count in zip(sequences, lengths, strict=True)
        ]
        positions = [frame.positions for frame in metadata]
        replays = [
            None
            if sequence.replay_start is None
            else torch.arange(
                min(max(sequence.replay_start - sequence.start_position, 0), count - 1)
                if compact_replay
                else 0,
                count,
                device=sequence.input_ids.device,
            )
            for sequence, count in zip(sequences, lengths, strict=True)
        ]
        ids = torch.cat([sequence.input_ids for sequence in sequences], dim=1)
        hashes = (
            torch.cat(
                [
                    self.engram_hash(sequence.input_ids, place, cache)
                    for sequence, place, cache in zip(
                        sequences, positions, caches, strict=True
                    )
                ],
                dim=1,
            )
            if self.engram_hash is not None
            else None
        )
        hooks = self.engram_runtime.fetch(hashes) if hashes is not None else {}
        hidden = self.embed(ids)
        hidden = hidden.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        runtimes = [{"metadata": frame} for frame in metadata]
        collected = []
        replayed = any(replay_indices is not None for replay_indices in replays)
        for layer in self.layers:
            if replayed and layer.layer_id == self.prefill_boundary:
                from resin_models_cuda.deepseek_v41.yoco import compact_runtime

                # As `_run`: each replayed sequence's C1 source observes every
                # producer row, then its consumer rows keep the final rectangle.
                # Owned, so no sequence's replay graphs can change what later
                # sequences read: one activation's copy per step.
                full_value = (
                    mega_transition(layer, hidden, pre, "attn")[0]
                    if isinstance(pre, HCLazyPost)
                    else layer.attn_norm(Block.collapse(hidden, pre))
                ).clone()
                kept, offset = [], 0
                for index, (sequence, replay_indices) in enumerate(
                    zip(sequences, replays, strict=True)
                ):
                    count = lengths[index]
                    if replay_indices is None:
                        kept.append(
                            torch.arange(offset, offset + count, device=ids.device)
                        )
                    else:
                        layer.attn.prepare_shared_kv(
                            full_value[:, offset : offset + count],
                            positions[index],
                            caches[index],
                            runtimes[index],
                        )
                        kept.append(replay_indices + offset)
                        runtimes[index] = compact_runtime(
                            runtimes[index],
                            replay_indices,
                            swa_start=sequence.replay_start,
                        )
                        positions[index] = runtimes[index]["metadata"].positions
                        lengths[index] = replay_indices.numel()
                    offset += count
                del full_value
                retained = torch.cat(kept)
                hidden = hidden.index_select(1, retained)
                pre = (
                    HCLazyPost(
                        *(
                            value.index_select(1, retained)
                            for value in (pre.residual, pre.pre, pre.post, pre.comb)
                        )
                    )
                    if isinstance(pre, HCLazyPost)
                    else pre.index_select(1, retained)
                )
                ids = ids.index_select(1, retained)
            if isinstance(pre, HCLazyPost) and (
                layer.engram is not None or layer.layer_id in self.target_layer_ids
            ):
                hidden, pre = materialize(hidden, pre), pre.pre
            if layer.engram is not None:
                assert hashes is not None
                hidden = layer.engram(
                    hidden, embed_hook=hooks[layer.layer_id], prefill=True
                )
            if layer.layer_id in self.target_layer_ids:
                collected.append((hidden.mean(-2), list(lengths)))

            # Real Attention layers pack token-wise projections across all sequences;
            # lightweight mock layers in tests fall back to per-sequence forward().
            def attention(value, layer=layer):
                packed = getattr(layer.attn, "forward_prefill_packed", None)
                if packed is not None:
                    return packed(
                        value,
                        lengths,
                        positions,
                        capacities,
                        caches,
                        runtimes,
                    )
                output, offset = torch.empty_like(value), 0
                for index, count in enumerate(lengths):
                    output[:, offset : offset + count].copy_(
                        layer.attn(
                            value[:, offset : offset + count],
                            positions[index],
                            capacities[index],
                            caches[index],
                            runtimes[index],
                            None,
                            prefill=True,
                        )
                    )
                    offset += count
                return output

            hidden, pre = layer(hidden, pre, ids, attention, prefill=True)
        if isinstance(pre, HCLazyPost):
            hidden, pre = materialize(hidden, pre), pre.pre
        ends = torch.tensor(lengths, device=ids.device).cumsum(0) - 1
        last = self.norm(
            Block.collapse(hidden.index_select(1, ends), pre.index_select(1, ends))
        )
        main = None
        if collected:
            main = []
            for index in range(len(sequences)):
                parts = []
                for features, counts in collected:
                    start = sum(counts[:index])
                    parts.append(features[:, start : start + counts[index]])
                main.append(torch.cat(parts, -1))
        return self.head(last.transpose(0, 1)), main

    @torch.inference_mode()
    def forward_decode(self, input_ids, position, graph_seq_len, *, cache):
        hidden, _ = self._run(input_ids, position[:, None], graph_seq_len, cache)
        return self.head(hidden)

    @torch.inference_mode()
    def forward_verify(self, input_ids, position, graph_seq_len, *, cache):
        positions = position[:, None] + torch.arange(
            input_ids.shape[1], device=input_ids.device
        )
        hidden, main = self._run(input_ids, positions, graph_seq_len, cache)
        return self.head(hidden, full_logits=True), main

    def clear_rejected_speculative_state(
        self, positions, processed_counts, block_length, *, cache
    ):
        # Future rows can remain physically present: causal lengths hide them,
        # and corrected token, compressor and n-gram rows overwrite before use.
        pass

    def _project_main(self, hidden, *, prefill=False):
        operation = getattr(self, "prefill_main_projection", None) if prefill else None
        projection = operation if operation is not None else self.mtp[0].main_proj
        return self.mtp[0].main_norm(projection(hidden))

    def prefill_dspark(self, main_hidden, *, cache):
        hidden = self._project_main(main_hidden, prefill=True)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
        metadata = cache.prepare_metadata(positions)
        for layer in self.mtp:
            layer.attn.store(hidden, positions, cache, metadata=metadata, prefill=True)

    def commit_dspark_main_block(
        self, main_hidden, position, *, cache, valid_tokens=None, prefill=False
    ):
        hidden = self._project_main(main_hidden, prefill=prefill)
        positions = position[:, None] + torch.arange(
            hidden.shape[1], device=hidden.device
        )
        metadata = cache.prepare_metadata(positions, valid_tokens=valid_tokens)
        for layer in self.mtp:
            layer.attn.store(
                hidden, positions, cache, metadata=metadata, prefill=prefill
            )

    def _draft_attention(self, attention, hidden, metadata, cache):
        positions = metadata.positions
        qr, kv = attention._project(hidden)
        query = attention.wq_b(qr).unflatten(
            -1, (attention.n_local_heads, attention.head_dim)
        )
        # Draft keys are transient and bidirectional within this block. They
        # must never overwrite the committed main-hidden history at the anchor.
        if hasattr(attention, "cos_sin"):
            store_attention_kv(
                attention, kv, positions, cache.draft_cache, metadata.draft_slots
            )
        else:
            kv = attention.kv_norm(kv)
            apply_rotary_emb(
                kv[..., -attention.rope_head_dim :], attention.freqs_cis[positions]
            )
            store_kv(cache.draft_cache, metadata.draft_slots, pack_kv(kv))
        output = fused_attention(
            attention,
            query,
            positions,
            cache.window_cache(attention.layer_id),
            metadata.kv_swa_index,
            extra_cache=cache.draft_cache,
            extra_indices=metadata.draft_indices,
        )
        return attention._finish(output, positions)

    @torch.inference_mode()
    def draft(self, anchor_ids, position, *, cache):
        ids = anchor_ids.new_full(
            (anchor_ids.shape[0], self.dspark_block_size), self.dspark_noise_token_id
        )
        ids[:, 0] = anchor_ids.flatten()
        positions = position[:, None] + torch.arange(
            self.dspark_block_size, device=anchor_ids.device
        )
        metadata = cache.prepare_metadata(positions, draft=True)
        hidden = self.embed(ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        for layer in self.mtp:
            hidden, pre = layer(
                hidden,
                pre,
                ids,
                lambda value, layer=layer: self._draft_attention(
                    layer.attn, value, metadata, cache
                ),
            )
        last = self.mtp[-1]
        if isinstance(pre, HCLazyPost):
            hidden, pre = materialize(hidden, pre), pre.pre
        hidden = Block.collapse(hidden, pre)
        logits = self.head(last.norm(hidden), full_logits=True)
        previous, outputs = anchor_ids.flatten(), []
        for i in range(self.dspark_block_size):
            bias, _ = last.markov_head(previous)
            previous = (logits[:, i] + bias).argmax(-1)
            outputs.append(previous)
        return torch.stack(outputs, -1)
