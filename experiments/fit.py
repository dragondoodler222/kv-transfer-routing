# Fits a recipe's mapper (ridge or ridge-kl), evaluates held-out metrics, and writes the report.

import statistics
import time
from argparse import Namespace
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from experiments.config import RESULTS
from experiments.context import Context
from experiments.fit_examples import (
    CUDA,
    BaseFitData,
    Prefiller,
    SourcePrefill,
    both_caches,
    examples,
    free,
)
from experiments.recipes import FIT, HELD_OUT, Recipe
from kvrelay.corpus import take_splits
from kvrelay.engine.dense.model import DenseModel, dense_attention
from kvrelay.files import safetensors_metadata
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.mappers.ridge_fit import RidgeFit
from kvrelay.training.residual_fit import FitExample

type KVLayers = list[tuple[Float[Tensor, "token head dim"], Float[Tensor, "token head dim"]]]


def run(context: Context, args: Namespace) -> None:
    recipe = context.recipe
    max_steps: int | None = getattr(args, "max_steps", None)
    prep_only: bool = getattr(args, "prep_only", False)
    if max_steps is not None and prep_only:
        raise SystemExit("--max-steps and --prep-only cannot be used together")
    if max_steps is not None and recipe.residual is None:
        raise SystemExit(f"--max-steps only applies to KL residual recipes, not {recipe.name}")
    dry = max_steps is not None or prep_only
    fit_base = recipe.residual is None or _unfit(context, recipe.base)
    if max_steps is not None and recipe.residual is not None and fit_base:
        raise SystemExit(
            f"fit the base {recipe.base.name} before running --max-steps on {recipe.name}"
        )
    if not dry:
        _unfit(context, recipe)
        if fit_base and recipe.residual is not None:
            context.check_result(report_path(context, recipe.base), recipe.base.identity(context))
        context.check_result(report_path(context, recipe), recipe.identity(context))
    tokenizer = context.text(context.pair.target).tokenizer
    if recipe.residual is not None and recipe.residual.cache_teacher:
        from experiments.fit_residual import load_or_build_base_prompts

        prompts = load_or_build_base_prompts(context, recipe, HELD_OUT)
    else:
        prompts = take_splits(recipe.corpus, tokenizer, [(recipe.tokens, HELD_OUT)])[0]
    trained, held = (examples(context, part) for part in prompts)
    if not held:
        raise SystemExit(f"{recipe.corpus.name} left no held-out prompts to report on")
    if recipe.shares_base and recipe.residual is not None:
        tokens = sum(len(example.target) for example in trained)
        if tokens < recipe.residual.tokens:
            raise SystemExit(
                f"{recipe.base.name}'s training prompts hold {tokens} target tokens, fewer than "
                f"the {recipe.residual.tokens} that KL training takes"
            )
    base = BaseFitData(prompts, trained, held)
    if fit_base:
        if recipe.residual is not None:
            print(f"fitting the base {recipe.base.name} first", flush=True)
        fit_ridge(context, recipe.base, base, report=recipe.residual is None)
        free()
    if recipe.residual is not None:
        from experiments.fit_residual import fit_residual

        fit_residual(context, recipe, base, max_steps=max_steps, prep_only=prep_only)


def _unfit(context: Context, recipe: Recipe) -> bool:
    path = recipe.path(context)
    return not path.exists() or context.replaces(
        path, safetensors_metadata(path), recipe.identity(context)
    )


def fit_ridge(context: Context, recipe: Recipe, base: BaseFitData, report: bool) -> None:
    start = time.perf_counter()
    trained, held = base.trained, base.held
    longest = max(len(example.target) for example in trained)
    with (
        SourcePrefill(context, trained) as sources,
        Prefiller(context.path(context.pair.target), longest) as target,
    ):
        fit = RidgeFit.zeros(context.shapes[0], target.model.shape, CUDA)
        for example, source, own in both_caches(sources, target, trained):
            fit.add(source, own, stride=recipe.stride, pairs=example.pairs)
    # Free models before the fp64 solve (Recolor whitening can take ~50 GB).
    free()
    train_tokens = fit.keys.n
    mapper = fit.mapper(recipe.k, recipe.lam, recipe.solve == "recolor")
    del fit
    torch.cuda.empty_cache()
    seconds = {"fit": time.perf_counter() - start}

    def reported() -> dict[str, object]:
        out: dict[str, object] = {"train_tokens": train_tokens}
        if report:
            out.update(held_out_report(context, recipe, mapper, held))
            seconds["report"] = time.perf_counter() - start - seconds["fit"]
        return out | {"seconds": seconds}

    save(context, recipe, mapper, reported)
    print(f"done in {time.perf_counter() - start:.0f} s")


def next_logits(
    model: DenseModel, past: KVLayers, token: int, position: int
) -> Float[Tensor, " vocab"]:
    def attend(layer: int, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        past_keys, past_values = past[layer]
        return dense_attention(
            queries, torch.cat([past_keys, keys]), torch.cat([past_values, values]), causal=False
        )

    tokens = torch.tensor([token], device=CUDA)
    positions = torch.tensor([position], dtype=torch.int32, device=CUDA)
    return model.logits(model(tokens, positions, attend))[0]


def kl_divergence(expected: Float[Tensor, " vocab"], actual: Float[Tensor, " vocab"]) -> float:
    return float(
        F.kl_div(
            F.log_softmax(actual.float(), -1),
            F.log_softmax(expected.float(), -1),
            log_target=True,
            reduction="sum",
        )
    )


def held_out_report(
    context: Context,
    recipe: Recipe,
    mapper: RidgeMapper,
    held: list[FitExample],
    *,
    source_model_path: Path | None = None,
    target_model_path: Path | None = None,
) -> dict[str, object]:
    longest = max(len(example.target) for example in held)
    target_path = (
        context.path(context.pair.target) if target_model_path is None else target_model_path
    )
    with (
        SourcePrefill(context, held, model_path=source_model_path) as sources,
        Prefiller(target_path, longest) as target,
    ):
        model = target.model
        shape = model.shape
        # Evaluate the fitted mapper in both fp32 and serving bf16. Each accumulator tracks
        # [kind (0=key, 1=value), stat (0=sum_sq_err, 1=sum_y, 2=sum_y_sq), layer, head, dim].
        size = (2, 3, shape.layers, shape.kv_heads, shape.head_dim)
        eval_by_dtype = {
            dtype: (
                mapper.to(CUDA, dtype),
                torch.zeros(size, dtype=torch.float64, device=CUDA),
                [],
                [],
            )
            for dtype in (torch.float32, torch.bfloat16)
        }
        tokens = 0
        with torch.inference_mode():
            for example, source, own in both_caches(sources, target, held):
                ids, head = example.target, example.aligned.head
                positions = torch.arange(head, len(ids), device=CUDA)
                indices = torch.tensor(example.aligned.indices, device=CUDA)
                tokens += len(positions)
                past_own = [(k[:-1], v[:-1]) for k, v in zip(own.keys, own.values, strict=True)]
                native = next_logits(model, past_own, ids[-1], len(ids) - 1)
                for candidate, sums, kls, agreements in eval_by_dtype.values():
                    mapped = candidate.prepare([source], [indices], [positions])
                    layers = [mapped.layer(i) for i in range(shape.layers)]
                    for layer, (keys, values) in enumerate(layers):
                        truths = (
                            shape.rope.invert(own.keys[layer, head:], positions),
                            own.values[layer, head:],
                        )
                        preds = (shape.rope.invert(keys, positions), values)
                        for kind, (truth, pred) in enumerate(zip(truths, preds, strict=True)):
                            y, y_hat = truth.double(), pred.double()
                            sums[kind, 0, layer] += (y - y_hat).square().sum(0)
                            sums[kind, 1, layer] += y.sum(0)
                            sums[kind, 2, layer] += y.square().sum(0)
                    past = [
                        (
                            torch.cat([own.keys[i, :head], keys[:-1]]),
                            torch.cat([own.values[i, :head], values[:-1]]),
                        )
                        for i, (keys, values) in enumerate(layers)
                    ]
                    transferred = next_logits(model, past, ids[-1], len(ids) - 1)
                    kls.append(kl_divergence(native, transferred))
                    agreements.append(float(transferred.argmax() == native.argmax()))

    def summarize(sums: Tensor, kls: list[float], agreements: list[float]) -> dict[str, object]:
        error, total, square = sums.unbind(1)
        r2 = 1 - error.sum(-1) / (square - total.square() / tokens).sum(-1)
        return {
            "r2_keys": float(r2[0].mean()),
            "r2_values": float(r2[1].mean()),
            "kl_mean": statistics.mean(kls),
            "kl_median": statistics.median(kls),
            "top1_agreement": statistics.mean(agreements),
            "r2_keys_by_layer": r2[0].mean(-1).tolist(),
            "r2_values_by_layer": r2[1].mean(-1).tolist(),
        }

    fp32, bf16 = (summarize(s, k, a) for _, s, k, a in eval_by_dtype.values())
    for label, values in (("fp32", fp32), ("bf16", bf16)):
        keys = ("r2_keys", "r2_values", "kl_mean", "top1_agreement")
        print(f"{label}: " + ", ".join(f"{key} {values[key]:.4f}" for key in keys), flush=True)
    return fp32 | {"bf16": bf16, "sequences": len(held)}


def report_path(context: Context, recipe: Recipe) -> Path:
    return context.output(RESULTS, "fits", context.models, recipe.name, ".json")


# Save mapper before reporting so a crash during evaluation keeps the fitted weights.
def save(
    context: Context,
    recipe: Recipe,
    mapper: RidgeMapper,
    report: Callable[[], dict[str, object]],
    *,
    save_extra: Callable[[dict[str, str]], None] | None = None,
) -> None:
    identity = recipe.identity(context)
    fit_id = f"{context.commit}@{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"
    results = report_path(context, recipe)
    context.check_result(results, identity)
    path = recipe.path(context)
    full_metadata = identity | {FIT: fit_id}
    mapper.save(path, full_metadata)
    print(f"saved {path}", flush=True)
    if save_extra is not None:
        save_extra(full_metadata)
    context.write_result(results, identity, {FIT: fit_id} | report())
