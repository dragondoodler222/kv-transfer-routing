from pathlib import Path
from typing import cast

import pytest
import torch
from digests import digest

from experiments.config import CONFIGS, config_names, parse
from experiments.context import Context
from experiments.recipes import Recipe, load_mapper
from helpers import use_configs

# Pinned (name, metadata_digest) so saved mappers never drift.
PINNED = {
    "kl-d2-knorm": (
        "ridge-d2-k8-lam0.01-stride4-tokens2M-kl-r16-d2-tokens10M-knorm",
        "562c8af08472872c",
    ),
    "recolor-format-mix": (
        "recolor-format-mix-k8-lam0.01-stride4-tokens2M",
        "a4538437c9ef2ced",
    ),
    "recolor-kl-format-mix-2m-short": (
        "recolor-format-mix-k8-lam0.01-stride4-tokens2M-kl-r16-format-mix-tokens2M-best-first-token",
        "c664221abb118296",
    ),
    "recolor-kl-d3": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-first-token-bias",
        "df4d23d7045916ac",
    ),
    "recolor-kl-d3-src-full": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-first-token-bias-src-full",
        "c3adbc5b3ec51b91",
    ),
    "recolor-kl-d3-src-full-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-loss-bias-qh-mixed"
        "-src-full",
        "3da40e6e0c8ccbda",
    ),
    "recolor-kl-d3-tgt-full-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-loss-bias-qh-mixed"
        "-tchr-src-tgt-full",
        "e72b21a2072f7323",
    ),
    "recolor-kl-d3-tgt-attn-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-loss-bias-qh-mixed"
        "-tchr-src-tgt-attn",
        "522c4b3a91ca8480",
    ),
    "recolor-kl-d3-tgt-attn-qh-native": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M-kl-r16-d3-tokens50M-best-loss-bias-qh-mixed"
        "-tchr-src-tgt-attn-native0.5",
        "16621011885eb5e8",
    ),
}


def test_mapper_configs_have_distinct_recipe_names() -> None:
    seen: dict[str, str] = {}
    for mapper in config_names("mapper"):
        name = load_mapper(mapper).name
        assert name not in seen, f"{mapper} collides with {seen[name]} on recipe name {name}"
        seen[name] = mapper


# Pinned (base_name, base_digest, corpus_name, corpus_digest) for KL recipes.
PINNED_KL = {
    "kl-d2-knorm": (
        "ridge-d2-k8-lam0.01-stride4-tokens2M",
        "575b431088d0d190",
        "d2",
        "f8d475e70e1c2027",
    ),
    "recolor-kl-format-mix-2m-short": (
        "recolor-format-mix-k8-lam0.01-stride4-tokens2M",
        "a4538437c9ef2ced",
        "format-mix",
        "13ea6b192d9177fb",
    ),
    "recolor-kl-d3": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
    "recolor-kl-d3-src-full": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
    "recolor-kl-d3-src-full-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
    "recolor-kl-d3-tgt-full-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
    "recolor-kl-d3-tgt-attn-qh": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
    "recolor-kl-d3-tgt-attn-qh-native": (
        "recolor-d3-k8-lam0.01-stride4-tokens2M",
        "5dc69ec07e4daa20",
        "d3",
        "482ea9d8f9d1e249",
    ),
}


def test_every_recipe_is_pinned() -> None:
    core = sorted(path.stem for path in (CONFIGS / "mappers").glob("*.toml"))
    assert core == sorted(PINNED)


@pytest.mark.parametrize("recipe", sorted(PINNED))
def test_recipes_keep_their_names(recipe: str) -> None:
    mapper = load_mapper(recipe)
    assert (mapper.name, digest(mapper.metadata())) == PINNED[recipe]
    if recipe in PINNED_KL:
        data = mapper.kl_corpus
        assert (
            mapper.base.name,
            digest(mapper.base.metadata()),
            data.name,
            digest(data.metadata()),
        ) == PINNED_KL[recipe]


RIDGE: dict[str, object] = {
    "data": "fineweb-edu",
    "k": 8,
    "lam": 0.01,
    "stride": 4,
    "tokens": 512_000,
}
RESIDUAL: dict[str, object] = {
    "rank": 16,
    "data": "format-mix",
    "tokens": 10_000_000,
    "new_tokens": 256,
    "batch": 8,
    "lr": 3e-4,
    "warmup": 50,
}


def test_recipes_parse_their_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = {
        "data": "fineweb-edu",
        "k": 4,
        "lam": 0.1,
        "stride": 2,
        "tokens": 10_000,
    }
    ridge = parse(Recipe, settings, "recipe")
    assert (ridge.k, ridge.lam, ridge.stride, ridge.tokens) == (4, 0.1, 2, 10_000)
    assert ridge.name == "ridge-fineweb-edu-k4-lam0.1-stride2-tokens10k"
    assert set(ridge.metadata()) == {"data", "tokens", "shuffle", "solve", "features"}
    assert parse(Recipe, settings | {"lam": 1}, "recipe").name.startswith(
        "ridge-fineweb-edu-k4-lam1.0"
    )
    with pytest.raises(SystemExit, match="missing required field `data`"):
        parse(Recipe, {"k": 4}, "recipe")
    ridge = 'data = "fineweb-edu"\nk = 8\nlam = 0.01\nstride = 4\ntokens = 512_000\n'
    files = {
        "mappers/no-residual.toml": f'type = "ridge-kl"\n{ridge}',
        "mappers/no-type.toml": f'kind = "ridge"\n{ridge}',
        "mappers/bad-type.toml": f'type = "identity"\n{ridge}',
    }
    use_configs(monkeypatch, tmp_path, files)
    with pytest.raises(SystemExit, match=r"has a \[residual\] table"):
        load_mapper("no-residual")
    for name in ("no-type", "bad-type"):
        with pytest.raises(SystemExit, match="needs a type"):
            load_mapper(name)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"k": 8.9}, r"Expected `int`, got `float` - at `\$.k`"),
        ({"k": True}, r"Expected `int`, got `bool` - at `\$.k`"),
        ({"stride": -4}, r"Expected `int` >= 1 - at `\$.stride`"),
        ({"tokens": 0}, r"Expected `int` >= 1 - at `\$.tokens`"),
        ({"lam": "0.01"}, r"Expected `float`, got `str` - at `\$.lam`"),
        ({"lam": 0}, r"Expected `float` > 0.0 - at `\$.lam`"),
        ({"data": "nope"}, "unknown corpora"),
        ({"data": []}, "corpus name or a list"),
        ({"data": 3}, r"Expected `str \| array`, got `int` - at `\$.data`"),
        ({"solve": "lstsq"}, r"Invalid enum value 'lstsq' - at `\$.solve`"),
        (
            {"data": "format-mix", "residual": RESIDUAL | {"data": "web"}},
            r"reads \['HuggingFaceFW/fineweb-edu/sample/10BT/010_00000.parquet'\]",
        ),
        (
            {"residual": RESIDUAL | {"weight_decay": -0.1}},
            r"Expected `float` >= 0.0 - at `\$.residual.weight_decay`",
        ),
        ({"depth": 3}, "unknown field `depth`"),
        (
            {"residual": RESIDUAL | {"data": "base", "tokens": 512_001}},
            "trains on at most the base's",
        ),
        ({"residual": RESIDUAL | {"steps": 1000}}, r"unknown field `steps` - at `\$.residual`"),
        (
            {"residual": RESIDUAL | {"warmup": -1}},
            r"Expected `int` >= 0 - at `\$.residual.warmup`",
        ),
        (
            {"residual": RESIDUAL | {"target_train": "full", "target_lr": 1e-5}},
            "target_train != 'frozen' requires cache_teacher=true",
        ),
        (
            {"residual": RESIDUAL | {"target_train": "attn", "cache_teacher": True}},
            "target_train='attn' requires target_lr",
        ),
        (
            {"residual": RESIDUAL | {"source_weight_decay": 0.01}},
            "source_\\* training fields require source_train != 'frozen'",
        ),
        (
            {"residual": RESIDUAL | {"native_share": 0.5}},
            "native_share requires exactly one of source_train and target_train",
        ),
        (
            {"residual": RESIDUAL | {"native_share": 1.0}},
            r"Expected `float` < 1.0 - at `\$.residual.native_share`",
        ),
    ],
)
def test_ridge_rejects_bad_settings(settings: dict[str, object], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        parse(Recipe, RIDGE | settings, "recipe")


def test_ridge_kl_data_never_overlaps_the_bases_held_out_prompts() -> None:
    mix = RIDGE | {"data": ["math", "chat"]}
    parse(Recipe, mix | {"residual": RESIDUAL | {"data": "base", "tokens": 512_000}}, "recipe")
    for data in (["math", "chat"], "web", "math", ["mc", "chat"]):
        parse(Recipe, mix | {"residual": RESIDUAL | {"data": data}}, "recipe")
    assert parse(
        Recipe, mix | {"residual": RESIDUAL | {"data": ["math", "chat"]}}, "recipe"
    ).after_base


def test_fits_and_fit_ids_check_saved_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import save_file

    from kvrelay.files import IdentityError

    residual = RESIDUAL | {"data": "fineweb-edu", "tokens": 1_000, "new_tokens": 8, "warmup": 0}
    recipe = parse(Recipe, RIDGE | {"residual": residual}, "recipe")
    context = cast(Context, None)
    monkeypatch.setattr(Recipe, "path", lambda self, _: tmp_path / self.name)
    monkeypatch.setattr(
        Recipe, "identity", lambda self, _, device=True: {"mapper": self.name, "lr": "1"}
    )
    assert recipe.base.fit_id(context) is None
    base_path = str(tmp_path / recipe.base.name)
    save_file({"w": torch.zeros(1)}, base_path, {"lr": "1"})
    with pytest.raises(IdentityError, match="other settings"):
        recipe.base.fit_id(context)
    save_file({"w": torch.zeros(1)}, base_path, recipe.base.identity(context))
    with pytest.raises(IdentityError, match="no fit id"):
        recipe.base.fit_id(context)
    save_file({"w": torch.zeros(1)}, base_path, recipe.base.identity(context) | {"fit": "abc@now"})
    assert recipe.base.fit_id(context) == "abc@now"
    save_file({"w": torch.zeros(1)}, str(tmp_path / recipe.name), {"mapper": recipe.name})
    with pytest.raises(IdentityError, match="lr"):
        recipe.saved(context)
