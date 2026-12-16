# Model KV geometry (ModelShape) and Hugging Face config validation for supported architectures.

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from transformers import AutoConfig, PretrainedConfig

from kvrelay.kvcache import RoPE

FAMILIES = ("qwen3", "qwen3_moe")


# Fields are serialized as JSON in mapper files, so renaming breaks loading saved mappers.
@dataclass(frozen=True, slots=True)
class ModelShape:
    # Transformer geometry (GQA heads and dense MLP width).
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    intermediate: int
    vocab: int
    # Normalization, RoPE parameters, QK-norm, and tied lm_head/embedding weights.
    rms_eps: float
    rope: RoPE
    qk_norm: bool
    tied_embeddings: bool
    # MoE routing geometry (zeros / False for dense models).
    experts: int = 0
    experts_per_token: int = 0
    expert_intermediate: int = 0
    normalize_routing: bool = False
    # False for captured non-rotary source features (see `features`).
    rotary: bool = True

    @classmethod
    def of(cls, config: PretrainedConfig) -> "ModelShape":
        values: dict[str, Any] = config.to_dict()
        family = values["model_type"]
        if family not in FAMILIES:
            raise ValueError(f"expected a {' or '.join(sorted(FAMILIES))} config, got {family}")
        cls._validate_config(values)
        experts: dict[str, Any] = _experts(values) if family == "qwen3_moe" else {}
        return cls(
            layers=int(values["num_hidden_layers"]),
            heads=int(values["num_attention_heads"]),
            kv_heads=int(values["num_key_value_heads"]),
            head_dim=int(values["head_dim"]),
            hidden=int(values["hidden_size"]),
            intermediate=int(values["intermediate_size"]),
            vocab=int(values["vocab_size"]),
            rms_eps=float(values["rms_norm_eps"]),
            rope=RoPE(float(values["rope_parameters"]["rope_theta"])),
            qk_norm=True,
            tied_embeddings=bool(values["tie_word_embeddings"]),
            **experts,
        )

    @staticmethod
    def _validate_config(values: dict[str, Any]) -> None:
        layer_types: list[str] = values.get("layer_types") or []
        rope: dict[str, Any] = values["rope_parameters"]
        # transformers stores partial_rotary_factor either in rope_parameters or top-level.
        partial = rope.get("partial_rotary_factor", values.get("partial_rotary_factor"))
        unsupported = {
            "rope_type": rope.get("rope_type") != "default",
            "partial_rotary_factor": partial not in (None, 1.0),
            "use_sliding_window": values.get("use_sliding_window"),
            "attention_bias": values["attention_bias"],
            "mlp_bias": values.get("mlp_bias"),
            "hidden_act": values["hidden_act"] != "silu",
            "layer_types": any(t != "full_attention" for t in layer_types),
            "quantization_config": bool(values.get("quantization_config")),
            "mlp_only_layers": bool(values.get("mlp_only_layers")),
            "decoder_sparse_step": values.get("decoder_sparse_step", 1) != 1,
        }
        names = [name for name, bad in unsupported.items() if bad]
        if names:
            raise ValueError(f"unsupported {values['model_type']} options: {', '.join(names)}")

    @property
    def moe(self) -> bool:
        return self.experts > 0

    # Synthetic single-head non-rotary shape for captured source features.
    @classmethod
    def features(cls, layers: int, width: int, vocab: int) -> "ModelShape":
        return cls(
            layers=layers,
            heads=1,
            kv_heads=1,
            head_dim=width,
            hidden=width,
            intermediate=0,
            vocab=vocab,
            rms_eps=0.0,
            rope=RoPE(1.0),
            qk_norm=False,
            tied_embeddings=False,
            rotary=False,
        )

    @property
    def kv_shape(self) -> tuple[int, int, int]:
        return (self.layers, self.kv_heads, self.head_dim)

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * 2

    @classmethod
    def load(cls, path: Path) -> "ModelShape":
        config = AutoConfig.from_pretrained(path)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return cls.of(cast(PretrainedConfig, config))


def _experts(values: dict[str, Any]) -> dict[str, Any]:
    return {
        "experts": int(values["num_local_experts"]),
        "experts_per_token": int(values["num_experts_per_tok"]),
        "expert_intermediate": int(values["moe_intermediate_size"]),
        "normalize_routing": bool(values["norm_topk_prob"]),
    }
