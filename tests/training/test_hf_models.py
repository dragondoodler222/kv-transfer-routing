from pathlib import Path

import pytest
import torch
from einops import rearrange
from torch import Tensor
from transformers import DynamicCache

from helpers import FAMILIES, tiny_config, tiny_model
from kvrelay.training.hf_models import (
    CausalLM,
    _gather_continuation_hidden,  # pyright: ignore[reportPrivateUsage]
    continuation_logits,
    key_norm_weights,
    load_lm_head,
    mapped_prefix_cache,
    native_prefix_cache,
    prompt_logits,
    source_caches,
    teacher_continuation_hidden,
    teacher_logprobs,
    teacher_logprobs_from_hidden,
)
from kvrelay.training.losses import kl_to_teacher


class _Own:
    def __init__(self, model: CausalLM, prompts: list[list[int]]) -> None:
        caches = [model(torch.tensor([p]), use_cache=True).past_key_values for p in prompts]
        by_token = "1 head token dim -> token head dim"
        self.layers = [
            tuple(
                torch.cat([rearrange(getattr(c.layers[layer], kind), by_token) for c in caches])
                for kind in ("keys", "values")
            )
            for layer in range(model.config.num_hidden_layers)
        ]

    def layer(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = self.layers[layer]
        return keys, values


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    ("prompts", "mapped", "head_lengths"),
    [
        ([[5, 9, 13, 2, 7, 11], [4, 6, 8]], [5, 2], [0, 0]),
        ([[5, 9, 13, 2, 7, 11], [4, 6, 8, 10]], [2, 3], [0, 0]),
        ([[3, 5, 9, 13, 2, 7, 11], [3, 4, 6, 8]], [6, 3], [1, 1]),
        ([[3, 5, 9, 13, 2, 7, 11], [4, 6, 8, 10]], [6, 3], [1, 0]),
    ],
)
def test_continuations_over_own_caches_match_the_teacher(
    family: str, prompts: list[list[int]], mapped: list[int], head_lengths: list[int]
) -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config(family)).eval()
    continuations = [[3, 4, 8], [10, 12, 14, 16, 18]]
    prefixes = [p[:n] for p, n in zip(prompts, mapped, strict=True)]
    own = _Own(model, prefixes)
    heads: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    if any(head_lengths):
        starts = [sum(len(r) for r in prefixes[:i]) for i in range(len(prefixes))]
        keep = torch.tensor(
            [
                s + j
                for s, r, h in zip(starts, prefixes, head_lengths, strict=True)
                for j in range(h, len(r))
            ]
        )
        own.layers = [(k[keep], v[keep]) for k, v in own.layers]
        heads = [
            native_prefix_cache(model, p[:h]) if h else []
            for p, h in zip(prompts, head_lengths, strict=True)
        ]
    lengths = [n - h for n, h in zip(mapped, head_lengths, strict=True)]
    cache, past = mapped_prefix_cache(own, lengths, model.config.num_hidden_layers, heads)
    natives = [p[n:] for p, n in zip(prompts, mapped, strict=True)]
    with torch.no_grad():
        logits, real = continuation_logits(model, cache, past, natives, continuations)
    teacher = teacher_logprobs(model, prompts, continuations)
    for row, continuation in enumerate(continuations):
        n = len(continuation)
        assert real[row].sum() == n
        got = torch.log_softmax(logits[row, :n], -1)
        torch.testing.assert_close(got, teacher[row, :n], atol=1e-4, rtol=1e-4)
    assert kl_to_teacher(logits, teacher, real).item() < 1e-6


def test_kl_ignores_padding() -> None:
    generator = torch.Generator().manual_seed(0)
    student = torch.randn(2, 3, 7, generator=generator)
    teacher = torch.randn(2, 3, 7, generator=generator).log_softmax(-1)
    real = torch.tensor([[True, True, False], [True, False, False]])
    clean = kl_to_teacher(student, teacher, real)
    padded_student = student.clone().requires_grad_(True)
    padded_student.data[~real] = float("nan")
    padded_teacher = teacher.clone()
    padded_teacher[1, 1:] = float("inf")
    padded_teacher[0, 2] = float("nan")
    loss = kl_to_teacher(padded_student, padded_teacher, real)
    assert torch.equal(loss.detach(), clean)
    loss.backward()
    assert padded_student.grad is not None
    assert torch.isfinite(padded_student.grad).all()
    assert (padded_student.grad[~real] == 0).all()


def test_kl_matches_naive_forward_and_backward_across_chunks() -> None:
    generator = torch.Generator().manual_seed(7)
    batch, tokens, vocab = 5, 30, 19  # 150 rows crosses _KL_CHUNK_ROWS=128
    student = torch.randn(batch, tokens, vocab, generator=generator)
    teacher = torch.randn(batch, tokens, vocab, generator=generator).log_softmax(-1)
    real = torch.rand(batch, tokens, generator=generator) > 0.25
    real[:, 0] = True

    ref_s = student.clone().requires_grad_(True)
    ref_counts = real.sum(1)
    ref_ids = torch.nonzero(real, as_tuple=True)[0]
    ref_tok = torch.nn.functional.kl_div(
        torch.log_softmax(ref_s[real], -1), teacher[real], log_target=True, reduction="none"
    ).sum(-1)
    ref_ex = torch.zeros(batch, dtype=ref_tok.dtype)
    ref_ex.index_add_(0, ref_ids, ref_tok)
    ref_loss = (ref_ex / ref_counts).mean()
    ref_loss.backward()

    got_s = student.clone().requires_grad_(True)
    got_s.data[~real] = float("nan")
    got_t = teacher.clone()
    got_t[~real] = float("inf")
    got_loss = kl_to_teacher(got_s, got_t, real)
    got_loss.backward()

    torch.testing.assert_close(got_loss.detach(), ref_loss.detach(), atol=1e-6, rtol=1e-6)
    assert got_s.grad is not None
    assert ref_s.grad is not None
    torch.testing.assert_close(got_s.grad, ref_s.grad, atol=1e-6, rtol=1e-6)


def test_rows_need_a_token_before_a_continuation() -> None:
    hidden = torch.randn(2, 4, 3)
    with pytest.raises(ValueError, match="before its continuation"):
        _gather_continuation_hidden(hidden, [0, 2], [[1], [2]])
    with pytest.raises(ValueError, match="needs a continuation"):
        _gather_continuation_hidden(hidden, [1, 2], [[1], []])
    with pytest.raises(ValueError, match="prompts and layers"):
        mapped_prefix_cache(_Own.__new__(_Own), [], 2)


def test_key_norm_weights_are_each_layers_key_rmsnorm() -> None:
    model = tiny_model(tiny_config("qwen3"))
    weights = key_norm_weights(model)
    assert weights.dtype == torch.float32
    assert len(weights) == model.config.num_hidden_layers
    for i, got in enumerate(weights):
        torch.testing.assert_close(
            got, model.get_parameter(f"model.layers.{i}.self_attn.k_norm.weight")
        )
    no_norm = tiny_model(tiny_config("qwen3"))
    delattr(no_norm.model.layers[0].self_attn, "k_norm")
    with pytest.raises(ValueError, match="no key norm"):
        key_norm_weights(no_norm)


def test_native_prefix_cache_matches_the_forward_pass() -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config()).eval()
    ids = [3, 5, 7]
    with torch.no_grad():
        full = model(torch.tensor([ids]), use_cache=True).past_key_values
    for (keys, values), layer in zip(native_prefix_cache(model, ids), full.layers, strict=True):
        assert torch.equal(keys, rearrange(layer.keys, "1 head token dim -> token head dim"))
        assert torch.equal(values, rearrange(layer.values, "1 head token dim -> token head dim"))


def test_teacher_logprobs_from_cached_hidden_matches_online() -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config("qwen3")).bfloat16().eval()
    prompts = [[5, 9, 13, 2, 7], [4, 6, 8]]
    continuations = [[3, 4, 8], [10, 12]]
    hiddens = teacher_continuation_hidden(model, prompts, continuations)
    from_cached = teacher_logprobs_from_hidden(model, hiddens)
    online = teacher_logprobs(model, prompts, continuations)
    for row, c in enumerate(continuations):
        torch.testing.assert_close(
            from_cached[row, : len(c)], online[row, : len(c)], atol=1e-4, rtol=1e-4
        )


def test_checkpointed_source_caches_match_direct_forward_and_gradients() -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config("qwen3")).eval()
    prompts = [[3, 5, 7, 9, 11], [4, 6, 8]]
    with torch.no_grad():
        direct = source_caches(model, prompts, checkpoint=False)
        for row, prompt in enumerate(prompts):
            ref = model.model(torch.tensor([prompt]), use_cache=True).past_key_values
            for layer_idx, layer in enumerate(ref.layers):
                torch.testing.assert_close(
                    direct[row].keys[layer_idx],
                    rearrange(layer.keys, "1 head token dim -> token head dim"),
                    atol=1e-5,
                    rtol=1e-5,
                )
                torch.testing.assert_close(
                    direct[row].values[layer_idx],
                    rearrange(layer.values, "1 head token dim -> token head dim"),
                    atol=1e-5,
                    rtol=1e-5,
                )

    # Check gradient parity between checkpointed and uncheckpointed with trainable attention.
    model.requires_grad_(False)
    params = [p for name, p in model.named_parameters() if ".self_attn." in name]
    for param in params:
        param.requires_grad_(True)
    unckpt = source_caches(model, prompts[:1], checkpoint=False)
    (unckpt[0].keys.square().sum() + unckpt[0].values.square().sum()).backward()
    ref_grads = [p.grad.clone() for p in params if p.grad is not None]
    assert len(ref_grads) > 0
    model.zero_grad()

    ckpt = source_caches(model, prompts[:1], checkpoint=True)
    (ckpt[0].keys.square().sum() + ckpt[0].values.square().sum()).backward()
    got_grads = [p.grad.clone() for p in params if p.grad is not None]
    assert len(got_grads) == len(ref_grads)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("batch_size", "trainable"), [(1, False), (2, False), (1, True)])
def test_checkpointed_continuation_logits_match_direct_forward_and_gradients(
    batch_size: int, trainable: bool
) -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config("qwen3")).eval()
    model.requires_grad_(trainable)
    layers = model.config.num_hidden_layers
    kv_heads = model.config.num_key_value_heads
    head_dim = model.config.head_dim
    assert isinstance(layers, int)
    assert isinstance(kv_heads, int)
    assert isinstance(head_dim, int)
    lengths = [5] if batch_size == 1 else [5, 3]
    natives = [[10, 11]] if batch_size == 1 else [[10, 11], [12]]
    continuations = [[13, 14, 15]] if batch_size == 1 else [[13, 14, 15], [16, 17]]

    def make_cache() -> tuple[DynamicCache, list[Tensor], Tensor]:
        torch.manual_seed(42)
        cache = DynamicCache()
        leaves: list[Tensor] = []
        longest = max(lengths)
        for idx in range(layers):
            k = torch.randn(batch_size, kv_heads, longest, head_dim, requires_grad=True)
            v = torch.randn(batch_size, kv_heads, longest, head_dim, requires_grad=True)
            cache.update(k, v, idx)
            leaves.extend((k, v))
        past = torch.arange(longest)[None, :] < torch.tensor(lengths)[:, None]
        return cache, leaves, past

    ref_cache, ref_leaves, past = make_cache()
    ref_logits, ref_mask = continuation_logits(
        model, ref_cache, past, natives, continuations, checkpoint=False
    )
    (ref_logits * ref_mask.unsqueeze(-1)).square().sum().backward()
    ref_grads = [t.grad.clone() for t in ref_leaves if t.grad is not None]
    ref_param_grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad()

    got_cache, got_leaves, _ = make_cache()
    got_logits, got_mask = continuation_logits(
        model, got_cache, past, natives, continuations, checkpoint=True
    )
    (got_logits * got_mask.unsqueeze(-1)).square().sum().backward()
    got_grads = [t.grad.clone() for t in got_leaves if t.grad is not None]
    got_param_grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]

    torch.testing.assert_close(got_logits, ref_logits, atol=1e-5, rtol=1e-5)
    assert torch.equal(got_mask, ref_mask)
    assert len(got_grads) == len(ref_leaves) == len(ref_grads)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    if trainable:
        assert len(got_param_grads) == len(ref_param_grads) > 0
        for got, ref in zip(got_param_grads, ref_param_grads, strict=True):
            torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("prompts", [[[5, 9, 13]], [[5, 9, 13, 2], [4, 6]]])
def test_prompt_logits_match_the_teacher_and_direct_gradients(prompts: list[list[int]]) -> None:
    torch.manual_seed(0)
    model = tiny_model(tiny_config("qwen3")).eval()
    model.requires_grad_(True)
    continuations = [[3, 4, 8], [10, 12]][: len(prompts)]
    logits, mask = prompt_logits(model, prompts, continuations)
    teacher = teacher_logprobs(model, prompts, continuations)
    torch.testing.assert_close(logits.log_softmax(-1)[mask], teacher[mask], atol=1e-5, rtol=1e-5)
    (logits * mask.unsqueeze(-1)).square().sum().backward()
    got = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad()

    direct = torch.zeros(())
    for prompt, continuation in zip(prompts, continuations, strict=True):
        ids = torch.tensor([prompt + continuation[:-1]])
        direct = direct + model(ids).logits[0, len(prompt) - 1 :].float().square().sum()
    direct.backward()
    ref = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    assert len(got) == len(ref) > 0
    for got_grad, ref_grad in zip(got, ref, strict=True):
        torch.testing.assert_close(got_grad, ref_grad, atol=1e-5, rtol=1e-5)


def test_load_lm_head_matches_model_teacher_logprobs(tmp_path: Path) -> None:
    import json

    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = tiny_model(tiny_config("qwen3")).bfloat16().eval()
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"lm_head.weight": model.lm_head.weight.detach().contiguous()}, shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": shard.name}})
    )
    head = load_lm_head(tmp_path, torch.device("cpu"))
    hidden = [torch.randn(3, model.config.hidden_size, dtype=torch.bfloat16)]
    torch.testing.assert_close(
        teacher_logprobs_from_hidden(head, hidden),
        teacher_logprobs_from_hidden(model, hidden),
        atol=1e-5,
        rtol=1e-5,
    )
