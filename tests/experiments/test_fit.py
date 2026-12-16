import torch
from torch import nn

from experiments.fit_examples import (
    BATCH,
    MAX_HANDOFF_NATIVE,
    MIN_MAPPED_PREFIX,
    handoff_tail_tokens,
)
from experiments.recipes import load_mapper as load_recipe
from kvrelay.alignment import TokenAlignment
from kvrelay.routes import Route
from kvrelay.training.residual_fit import (
    PART_CONTINUATION_TOKENS,
    PART_PROMPT_TOKENS,
    FitExample,
    heaviest_part,
    optimizer_standins,
    parts,
    unfreeze_model,
)


def _example(prompt: int, continuation: int = 256) -> FitExample:
    ids = [1] * prompt
    aligned = TokenAlignment(tuple(ids), prompt - 1, 0, tuple(range(prompt - 1)))
    return FitExample(ids, aligned, prompt - 1, continuation=[2] * continuation)


def test_parts_cap_padded_tokens() -> None:
    batch = [_example(8000), *(_example(300) for _ in range(14)), _example(5000)]
    split = parts(batch)
    assert sorted(map(id, [e for part in split for e in part])) == sorted(map(id, batch))
    for part in split:
        assert len(part) * max(len(e.target) for e in part) <= PART_PROMPT_TOKENS
        assert len(part) * max(len(e.continuation) for e in part) <= PART_CONTINUATION_TOKENS
    assert [len(part) for part in split] == [4, 4, 4, 3, 1]
    assert parts([_example(20_000)]) == [[_example(20_000)]]


def test_parts_hold_at_most_a_prefill_batch() -> None:
    batch = [_example(10, continuation=1) for _ in range(3 * BATCH)]
    split = parts(batch)
    assert [len(part) for part in split] == [BATCH] * 3


def test_heaviest_part_weighs_continuations() -> None:
    long_prompt = _example(4000, continuation=8)
    full = _example(1000, continuation=256)
    short = _example(500, continuation=16)
    assert heaviest_part([long_prompt, short, full], batch=1) == [full]


def test_heaviest_part_finds_fuller_valid_part() -> None:
    huge = [_example(5000, continuation=64) for _ in range(16)]
    dense = [_example(1024, continuation=64) for _ in range(16)]
    picked = heaviest_part(huge + dense, batch=16)
    assert len(picked) == 16
    assert all(len(e.target) == 1024 for e in picked)
    a = _example(8000, continuation=10)
    b = _example(10, continuation=500)
    c = _example(4000, continuation=100)
    picked_pair = heaviest_part([a, c, b], batch=2)
    assert {len(e.target) for e in picked_pair} == {8000, 10}


def test_optimizer_standins_match_adamws_state() -> None:
    module = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2, bias=False))
    module[1].weight.requires_grad_(False)
    standins = optimizer_standins(module)
    optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad])
    module(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    state: list[torch.Tensor] = []
    for entry in optimizer.state.values():
        state += [entry["exp_avg"], entry["exp_avg_sq"]]
    assert [(t.shape, t.dtype) for t in standins] == [(t.shape, t.dtype) for t in state]


class _ByteTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return bytes(ids).decode("utf-8")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(text.encode("utf-8"))


def test_handoff_tail_tokens_splits_at_last_question_and_clamps() -> None:
    tok = _ByteTokenizer()
    passage = "x" * 100 + "\nQuestion: first?" + "y" * 40 + "\nQuestion: second?\n"
    ids = tok.encode(passage)
    got = handoff_tail_tokens(ids, tok, minimum=5)  # type: ignore[arg-type]
    assert got == len(tok.encode("\nQuestion: second?\n"))

    # Long prompt without a marker falls back to a bounded native tail (<= 128).
    plain = tok.encode("a" * 600)
    assert handoff_tail_tokens(plain, tok, minimum=5) == 75  # type: ignore[arg-type]
    very_long = tok.encode("a" * 2000)
    assert handoff_tail_tokens(very_long, tok, minimum=5) == 128  # type: ignore[arg-type]

    # Very short prompt keeps the minimum suffix without starving the mapped prefix.
    short = tok.encode("hi\nQuestion: x?")
    assert handoff_tail_tokens(short, tok, minimum=5) == 5  # type: ignore[arg-type]
    assert len(plain) - handoff_tail_tokens(plain, tok, minimum=5) >= MIN_MAPPED_PREFIX  # type: ignore[arg-type]

    # Huge trailing question is clamped to MAX_HANDOFF_NATIVE.
    huge_q = tok.encode("p" * 200 + "\nQuestion: " + "z" * (MAX_HANDOFF_NATIVE + 100))
    assert handoff_tail_tokens(huge_q, tok, minimum=5) <= MAX_HANDOFF_NATIVE  # type: ignore[arg-type]


def test_qh_recipe_parses_with_loss_selection_and_mixed_handoff() -> None:
    recipe = load_recipe("recolor-kl-d3-src-full-qh")
    assert recipe.residual is not None
    assert recipe.residual.select == "loss"
    assert recipe.residual.handoff == "mixed"
    assert "-best-loss-" in recipe.name
    assert "-qh-mixed-" in recipe.name
    meta = recipe.metadata()
    assert meta["handoff"] == "mixed 50/50 full-prompt and question/tail native suffix"
    assert "by held-out KL" in meta["schedule"]


def test_tgt_full_source_teacher_recipe_parses() -> None:
    recipe = load_recipe("recolor-kl-d3-tgt-full-qh")
    assert recipe.residual is not None
    assert recipe.residual.teacher == "source"
    assert recipe.residual.target_train == "full"
    assert recipe.trained_roles == (Route.TARGET,)
    assert "-tchr-src-tgt-full" in recipe.name
    meta = recipe.metadata()
    assert meta["teacher"] == "source"
    assert meta["target_train"] == "full"


def test_tgt_attn_recipe_parses_and_unfreezes_only_attention() -> None:
    recipe = load_recipe("recolor-kl-d3-tgt-attn-qh")
    assert recipe.residual is not None
    assert recipe.residual.teacher == "source"
    assert recipe.residual.target_train == "attn"
    assert recipe.trained_roles == (Route.TARGET,)
    assert "-tchr-src-tgt-attn" in recipe.name
    assert recipe.metadata()["target_train"] == "attn"

    class FakeAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4, bias=False)
            self.k_norm = nn.LayerNorm(4)

    class FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = FakeAttn()
            self.mlp = nn.Linear(4, 4, bias=False)
            self.input_layernorm = nn.LayerNorm(4)

    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])
            self.norm = nn.LayerNorm(4)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = FakeBackbone()
            self.lm_head = nn.Linear(4, 8, bias=False)

    model = FakeModel()
    model.requires_grad_(False)
    attns, _ = unfreeze_model(model, "attn", backbone_only=True)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.self_attn.k_norm.bias",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_norm.weight",
        "model.layers.1.self_attn.k_norm.bias",
    }
    # Restoring via attns.load_state_dict updates model's self_attn weights in-place.
    saved = {k: v.detach().clone() for k, v in attns.state_dict().items()}
    with torch.no_grad():
        for p in attns.parameters():
            p.zero_()
    assert torch.all(model.model.layers[0].self_attn.q_proj.weight == 0)  # type: ignore[union-attr]
    attns.load_state_dict(saved)
    assert torch.equal(
        model.model.layers[0].self_attn.q_proj.weight,  # type: ignore[union-attr]
        saved["0.q_proj.weight"],
    )
