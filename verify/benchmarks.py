# Audits saved benchmark parquet records and optionally replays sampled answers with HF.
#   python verify/benchmarks.py --target <dir> [--transfer <dir>] [--source <dir>] [--tasks ...]
#   make exec PAIR=<pair> CMD="python verify/benchmarks.py --transfer <dir> --replay 5"
# Set VERIFY_DTYPE=float32 for an fp32 HF pass (mapped caches still round to bf16).
import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from einops import rearrange
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.stats import binomtest, permutation_test
from torch import Tensor

from kvrelay.alignment import TokenAlignment
from kvrelay.routes import Route

if TYPE_CHECKING:
    from kvrelay.text import ModelText

UNPARSED, TOL, KEY_SCALE_FLOOR, ABLATION_MIN_DELTA = "[invalid]", 0.5, 0.1, 0.1
ARMS = (Route.SOURCE.value, Route.TARGET.value, Route.TRANSFER.value)
KEY = ["subtask", "question"]
PROVENANCE_KEYS = ("metric", "filter", "num_fewshot", "chat", "max_gen_toks")
REQUIRED_COLUMNS = frozenset(
    {
        "subtask",
        "question",
        "question_id",
        "prompt_tokens",
        "prompt_token_hashes",
        "source_token_hashes",
        "transferred_tokens",
        "score",
        "answer",
        "choice_logprobs",
        "response",
        "generation",
        "native_fallback",
    }
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = getattr(torch, os.environ.get("VERIFY_DTYPE", "bfloat16"))
REPO = Path(__file__).resolve().parent.parent

type Layers = list[tuple[Tensor, Tensor]]
MODELS: dict[tuple[str, str], Any] = {}


def metadata(path: Path) -> dict[str, str]:
    raw = pq.read_schema(path).metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items()}


def missing_columns(path: Path, required: frozenset[str] = REQUIRED_COLUMNS) -> list[str]:
    return sorted(required - set(pq.read_schema(path).names))


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]


def pinned_models(models: str) -> list[tuple[str, str]]:
    return re.findall(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", models)


def model_entries(meta: dict[str, str]) -> list[str]:
    return [p.strip() for p in meta.get("models", "").split(",") if p.strip()]


def json_dict(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def task_spec(meta: dict[str, str], frame: pl.DataFrame | None = None) -> tuple[str, str]:
    settings = json_dict((json_dict(meta.get("run")) or {}).get("settings"))
    if settings and "metric" in settings:
        return str(settings["metric"]), str(settings.get("filter", "none"))
    if frame is not None and not frame.is_empty() and frame["answer"].null_count() < frame.height:
        return "acc", "none"
    return "unknown", "none"


def self_checks(frame: pl.DataFrame, metric: str) -> list[str]:
    if frame.is_empty():
        return ["empty record file"]
    problems: list[str] = []
    if repeats := frame.height - frame.select(KEY).n_unique():
        problems.append(f"{repeats} questions recorded twice")
    if frame.filter(pl.col("prompt_tokens").is_null() | (pl.col("prompt_tokens") <= 0)).height:
        problems.append("non-positive or null prompt_tokens")
    score = pl.col("score")
    if missing := frame.filter(score.is_null() | score.is_nan()).height:
        problems.append(f"{missing} scores missing or NaN")
    if frame.filter(score.is_not_nan() & ((score < 0) | (score > 1))).height > 0:
        problems.append("scores out of [0, 1]")
    if not metric.startswith("acc"):
        return problems
    if frame.filter(score.is_not_nan() & ~score.is_in([0.0, 1.0])).height > 0:
        problems.append("multiple-choice scores that aren't 0 or 1")
    ans = pl.col("answer")
    if frame.filter(
        (ans < 0) | (ans >= pl.col("choice_logprobs").list.len()) | ans.is_null()
    ).height:
        problems.append("answers outside their choices")
    bad_lps, wrong_argmax = 0, 0
    for lps, idx in frame.select("choice_logprobs", "answer").iter_rows():
        if not lps or any(v is None or not math.isfinite(v) or v > 0.0 for v in lps):
            bad_lps += 1
        elif metric == "acc" and int(np.argmax(lps)) != idx:
            wrong_argmax += 1
    if bad_lps:
        problems.append(f"{bad_lps} rows with empty, non-finite, or positive choice_logprobs")
    if wrong_argmax:
        problems.append(f"{wrong_argmax} answers that aren't the argmax of their logprobs")
    return problems


def gold_consistency(frames: dict[str, pl.DataFrame]) -> list[str]:
    non_empty = [f.select(*KEY, "answer", "score") for f in frames.values() if not f.is_empty()]
    if not non_empty:
        return []
    rows = pl.concat(non_empty).with_columns(correct=pl.col("score") == 1)
    marks = rows.group_by(*KEY, "answer").agg(pl.col("correct").n_unique())
    golds = rows.filter("correct").group_by(KEY).agg(pl.col("answer").n_unique())
    problems: list[str] = []
    if mixed := marks.filter(pl.col("correct") > 1).height:
        problems.append(f"{mixed} answers marked correct in one arm and wrong in another")
    if several := golds.filter(pl.col("answer") > 1).height:
        problems.append(f"{several} questions where two different answers are both marked correct")
    return problems


def check_transfer_arm(
    task: str, frame: pl.DataFrame, max_fb: float, min_cov: float, notes: list[str]
) -> tuple[str, str]:
    if frame.is_empty():
        return "-", "-"
    flags = frame["native_fallback"]
    if flags.null_count():
        notes.append(f"error: transfer {task}: native_fallback has null values")
        return str(int(flags.sum() or 0)), "-"
    native = frame["source_token_hashes"].list.eval(pl.element().is_null()).list.any()
    if (flags != native).any():
        notes.append(f"error: transfer {task}: native_fallback disagrees with source hashes")
    count = int(flags.sum() or 0)
    rate = count / frame.height
    fb_cell = f"{count} ({rate:.1%})" if count else "0"
    if rate > max_fb:
        notes.append(
            f"error: transfer {task}: fallback {rate:.1%} ({count}/{frame.height}) > {max_fb:.1%}"
        )
    non_fb = frame.filter(~pl.col("native_fallback"))
    if non_fb.is_empty():
        return fb_cell, "-"
    fracs: list[float] = []
    bad, out_of_bounds = 0, 0
    for prompt_toks, xfer in non_fb.select("prompt_tokens", "transferred_tokens").iter_rows():
        if not prompt_toks or prompt_toks <= 0 or not xfer or any(t is None for t in xfer):
            bad += 1
            fracs.append(0.0)
            continue
        lo, hi = min(xfer), max(xfer)
        if lo <= 0 or hi >= prompt_toks:
            out_of_bounds += 1
        fracs.append(lo / prompt_toks)
    if bad:
        notes.append(f"error: transfer {task}: {bad} rows missing prompt or transferred tokens")
    if out_of_bounds:
        notes.append(
            f"error: transfer {task}: {out_of_bounds} rows have transferred_tokens outside "
            f"(0, prompt_tokens)"
        )
    min_f, med_f = float(min(fracs)), float(np.median(fracs))
    if med_f < min_cov:
        notes.append(
            f"error: transfer {task}: median coverage {med_f:.1%} (min {min_f:.1%}) < {min_cov:.1%}"
        )
    return fb_cell, f"{min_f:.0%}/{med_f:.0%}"


def check_provenance(task: str, metas: dict[str, dict[str, str]], notes: list[str]) -> str:
    runs = {arm: json_dict(meta.get("run")) or {} for arm, meta in metas.items()}
    retract_cell = "/".join(str(int(runs[a].get("retractions", 0))) for a in ARMS if a in runs)
    parsed = {arm: json_dict(run.get("settings")) for arm, run in runs.items()}
    # native_from is a transfer-only handoff boundary, so note it on transfer rather than
    # requiring it to match native arms.
    if (x_settings := parsed.get("transfer")) and x_settings.get("native_from") is not None:
        notes.append(f"note: transfer {task}: native_from={x_settings['native_from']!r}")
    if len(metas) < 2:
        return retract_cell
    gpus = {arm: meta.get("gpu") for arm, meta in metas.items()}
    if len(set(gpus.values())) > 1 or any(g is None for g in gpus.values()):
        notes.append(f"error: {task}: GPU mismatch across arms: {gpus}")
    for side, idx in (("target", -1), ("source", 0)):
        if side in metas and "transfer" in metas:
            a, b = model_entries(metas[side]), model_entries(metas["transfer"])
            pa, pb = (a[idx] if a else None), (b[idx] if b else None)
            if not pa or pa != pb:
                notes.append(f"error: {task}: {side} model mismatch: {side}={pa}, transfer={pb}")
    present = {arm: s for arm, s in parsed.items() if s is not None}
    if present and len(present) != len(parsed):
        notes.append(f"error: {task}: some arms are missing JSON task settings")
    elif len(present) >= 2:
        for key in PROVENANCE_KEYS:
            vals = {arm: s.get(key) for arm, s in present.items()}
            if len(set(vals.values())) > 1:
                notes.append(f"error: {task}: setting {key!r} differs across arms: {vals}")
    versions = {arm: meta.get("schema_version") for arm, meta in metas.items()}
    if len(set(versions.values())) > 1:
        notes.append(f"note: {task}: schema versions differ across arms: {versions}")
    commits = {
        arm: str(run.get("commit", ""))[:7] for arm, run in runs.items() if run.get("commit")
    }
    if len(set(commits.values())) > 1:
        notes.append(f"note: {task}: different commits across arms: {commits}")
    return retract_cell


def paired_p(a: np.ndarray, b: np.ndarray, samples: int = 10_000) -> float:
    if np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all():
        only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        return 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)
    test = permutation_test(
        (a - b,), np.mean, permutation_type="samples", n_resamples=samples, vectorized=True, rng=0
    )
    return float(test.pvalue)


def compare(
    task: str, transfer: pl.DataFrame, target: pl.DataFrame, notes: list[str]
) -> tuple[str, str]:
    paired = transfer.join(target, on=KEY, suffix="_target").sort(KEY)
    if (paired["question_id"] != paired["question_id_target"]).any():
        notes.append(f"error: {task}: transfer and target answered different questions")
    if paired.height != target.height or paired.height != transfer.height:
        notes.append(
            f"error: {task}: {paired.height} paired of "
            f"{transfer.height} transfer, {target.height} target"
        )
    if paired.is_empty():
        return "-", "-"
    ours, theirs = paired["score"].to_numpy(), paired["score_target"].to_numpy()
    retention = f"{ours.mean() / theirs.mean():.1%}" if theirs.mean() > 0 else "-"
    p = paired_p(ours, theirs)
    if not np.isfinite(p):
        notes.append(f"error: {task}: p-value {p}")
        return retention, "-"
    return retention, "<1e-4" if p < 1e-4 else f"{p:.4f}"


# Standalone fp32 KV mapping and RoPE.
def apply_key_scale(keys: Tensor, scale: Tensor, rms_eps: float) -> Tensor:
    w = scale.float()
    kept = (w.abs() >= KEY_SCALE_FLOOR * w.abs().median()) & (w != 0)
    x = torch.where(kept, keys / torch.where(kept, w, 1.0), 0.0)
    return keys * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / kept.sum().clamp(min=1) + rms_eps)


def frequencies(rope: dict[str, Any], dim: int) -> Tensor:
    return 1.0 / rope["theta"] ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)


def angles(
    positions: Tensor, rope: dict[str, Any], dim: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    angle = positions.to(device).float()[:, None] * frequencies(rope, dim).to(device)
    return angle.cos()[:, None, :], angle.sin()[:, None, :]


def rotate(keys: Tensor, cos: Tensor, sin: Tensor, sign: int) -> Tensor:
    half = keys.shape[-1] // 2
    first, second, s = keys[..., :half].float(), keys[..., half:].float(), sign * sin
    return torch.cat([first * cos - second * s, second * cos + first * s], dim=-1)


@lru_cache(maxsize=1)
def load_mapper(path: str, device: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Tensor]]:
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
    return json.loads(meta["source"]), json.loads(meta["target"]), load_file(path, device=device)


def map_cache(
    path: str | Path,
    source_keys: Tensor,
    source_values: Tensor,
    source_positions: Tensor | None = None,
    target_positions: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    device = source_keys.device
    source, target, tensors = load_mapper(str(path), str(device))
    src_pos = torch.arange(source_keys.shape[1]) if source_positions is None else source_positions
    tgt_pos = src_pos if target_positions is None else target_positions
    keys, values = source_keys.float(), source_values.float()
    if source.get("rotary", True):
        cos, sin = angles(src_pos, source["rope"], keys.shape[-1], device)
        keys = torch.stack([rotate(layer, cos, sin, -1) for layer in keys])
    heads, dim = target["kv_heads"], target["head_dim"]
    cos, sin = angles(tgt_pos, target["rope"], dim, device)
    out_k, out_v = [], []
    key_scale, rms_eps = tensors.get("key_scale"), float(target.get("rms_eps", 0.0))
    for layer in range(target["layers"]):
        chosen = tensors["selected"][layer].long()
        xk = rearrange(keys[chosen], "k token head dim -> token (k head dim)")
        xv = rearrange(values[chosen], "k token head dim -> token (k head dim)")
        yk = xk @ tensors["key_weight"][layer].float() + tensors["key_bias"][layer].float()
        yv = xv @ tensors["value_weight"][layer].float() + tensors["value_bias"][layer].float()
        yk = rearrange(yk, "token (head dim) -> token head dim", head=heads, dim=dim)
        if key_scale is not None:
            yk = apply_key_scale(yk, key_scale[layer], rms_eps)
        out_k.append(rotate(yk, cos, sin, 1))
        out_v.append(rearrange(yv, "token (head dim) -> token head dim", head=heads))
    return torch.stack(out_k), torch.stack(out_v)


class Decoder(Protocol):
    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str: ...


@dataclass
class Check:
    exact: bool
    within_noise: bool
    spread: float
    example: str | None


@dataclass
class Generation:
    tok: Decoder
    generated: list[int]
    text: str
    after: Callable[[list[int]], Tensor]
    eos: set[int]
    stops: list[str]
    cut: Callable[[str], str]
    cap: int


def _stops_on(walk: Generation, cand: int) -> bool:
    if cand in walk.eos:
        return True
    if not any(s in walk.tok.decode([*walk.generated, cand]) for s in walk.stops):
        return False
    plain = walk.tok.decode([*walk.generated, cand], skip_special_tokens=True)
    return walk.cut(plain) == walk.text


def _check_stop(walk: Generation) -> tuple[bool, float, str | None]:
    gen = walk.generated
    if (
        len(gen) >= walk.cap
        or (gen and gen[-1] in walk.eos)
        or (gen and any(s in walk.tok.decode(gen) for s in walk.stops))
    ):
        return True, 0.0, None
    lps = walk.after(gen)
    if not bool(torch.isfinite(lps).all()):
        return False, float("inf"), "non-finite logprobs"
    best = int(lps.argmax())
    if _stops_on(walk, best):
        return True, 0.0, None
    top = torch.topk(lps, min(8, len(lps)))
    for val, cand in zip(top.values.tolist(), top.indices.tolist(), strict=True):
        margin = float(lps[best]) - val
        if not math.isfinite(margin) or margin >= TOL:
            break
        if cand != best and _stops_on(walk, cand):
            return True, margin, f"stops at a near-tie {margin:.3f} nats behind greedy"
    return False, 0.0, None


def check_greedy(walk: Generation) -> Check:
    gen, tok, worst, notes = walk.generated, walk.tok, 0.0, []
    decoded = walk.cut(tok.decode(gen, skip_special_tokens=True))
    if decoded != walk.text:
        return Check(
            False, False, float("inf"), f"decoded text {decoded!r} != stored {walk.text!r}"
        )
    for i, token in enumerate(gen):
        lps = walk.after(gen[:i])
        if not bool(torch.isfinite(lps).all()):
            worst = float("inf")
            if not notes:
                notes.append(f"token {i}: non-finite logprobs")
            continue
        best = int(lps.argmax())
        if best != token:
            margin = float(lps[best] - lps[token])
            worst = float("inf") if not math.isfinite(margin) else max(worst, margin)
            if not notes:
                before = tok.decode(gen[:i])[-60:]
                rival, stored = tok.decode([best]), tok.decode([token])
                notes.append(f"token {i} after {before!r}: ours {rival!r}, stored {stored!r}")
    stopped, stop_margin, stop_note = _check_stop(walk)
    if stop_note:
        notes.append(stop_note)
    if not stopped:
        notes.append(f"doesn't stop where stored, after {tok.decode(gen)[-80:]!r}")
    spread = (
        max(worst, stop_margin)
        if math.isfinite(worst) and math.isfinite(stop_margin)
        else float("inf")
    )
    return Check(
        not notes and stopped and spread == 0.0,
        stopped and math.isfinite(spread) and spread < TOL,
        spread,
        "; ".join(notes) or None,
    )


def hf_model(name: str, revision: str) -> Any:
    from transformers import AutoModelForCausalLM

    if (name, revision) not in MODELS:
        model: Any = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=DTYPE)
        MODELS[(name, revision)] = model.to(DEVICE).eval().requires_grad_(False)
    return MODELS[(name, revision)]


def load_text(name: str, revision: str) -> "ModelText":
    from transformers import AutoTokenizer, GenerationConfig

    from kvrelay.text import ModelText

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    try:
        eos = GenerationConfig.from_pretrained(name, revision=revision).eos_token_id
    except OSError:
        eos = None
    eos = tok.eos_token_id if eos is None else eos
    return ModelText(tok, [eos] if isinstance(eos, int) else [int(x) for x in (eos or ())])


def lm_eval_samples(
    rows: list[dict[str, Any]], settings: dict[str, Any]
) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    from lm_eval.api.model import LM
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.tasks import TaskManager

    from kvrelay.text import chat_text

    class Recorder(LM):
        def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> list[Any]:
            return [(0.0, False)] * len(requests)

        def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
            return [""] * len(requests)

        def loglikelihood_rolling(
            self, requests: list[Any], disable_tqdm: bool = False
        ) -> list[Any]:
            raise NotImplementedError

        def apply_chat_template(
            self, chat_history: list[dict[str, Any]], add_generation_prompt: bool = True
        ) -> str:
            return chat_text(chat_history, add_generation_prompt)

        @property
        def tokenizer_name(self) -> str:
            return "verify"

    manager = TaskManager(include_path=str(REPO / "src/kvrelay/evaluation/tasks"))
    tasks: dict[str, Any] = manager.load(sorted({r["subtask"] for r in rows}))["tasks"]
    doc_ids: dict[str, list[int]] = {}
    for row in rows:
        doc_ids.setdefault(row["subtask"], []).append(row["question"])
    for qs in doc_ids.values():
        qs.sort()
    gen_kwargs = {"max_gen_toks": settings["max_gen_toks"]} if settings["max_gen_toks"] else None
    out = simple_evaluate(
        model=Recorder(),
        tasks=list(tasks.values()),
        task_manager=manager,
        num_fewshot=settings["num_fewshot"],
        bootstrap_iters=0,
        log_samples=True,
        gen_kwargs=gen_kwargs,
        apply_chat_template=settings["chat"],
        samples=doc_ids,
    )
    samples: dict[tuple[str, int], dict[str, Any]] = {}
    for subtask, logged in cast(Any, out)["samples"].items():
        for sample in logged:
            if sample["filter"] == settings["filter"]:
                samples[(subtask, sample["doc_id"])] = sample
    return tasks, samples


class BenchmarkReplayer:
    def __init__(self, directory: Path, artifacts: Path) -> None:
        files = [p for p in sorted(directory.glob("*.parquet")) if not missing_columns(p)]
        if not files:
            raise SystemExit(f"{directory} holds no compatible record files")
        meta = metadata(files[0])
        models = pinned_models(meta["models"])
        self.target = load_text(*models[-1])
        self.model = hf_model(*models[-1])
        self.native = len(models) == 1
        self.mapped: tuple[tuple[Any, ...], Layers] | None = None
        if self.native:
            return
        self.source = load_text(*models[0])
        models_dir, gpu = directory.parent.name, meta["gpu"].lower()
        self.mapper = artifacts / "mappers" / models_dir / f"{meta['mapper']}_{gpu}.safetensors"
        sidecar = self.mapper.with_name(f"{self.mapper.name}.json")
        if (
            not self.mapper.exists()
            and sidecar.exists()
            and (adopted := json.loads(sidecar.read_text()).get("file"))
        ):
            self.mapper = artifacts / adopted
        with safe_open(self.mapper, framework="pt") as f:
            mapper_meta = f.metadata() or {}
        self.fit = mapper_meta.get("fit")
        raw_src = mapper_meta.get("source", "")
        shape = json.loads(raw_src) if raw_src.lstrip().startswith("{") else {"rotary": False}
        self.aligns = not self.source.tokens_match(self.target)
        if not shape.get("rotary", True):
            self.read_source(directory, artifacts / "captures" / models_dir, gpu, shape)
            return
        self.source_model = hf_model(*models[0])

    def read_source(self, directory: Path, captures: Path, gpu: str, shape: dict[str, Any]) -> None:
        raise SystemExit(f"{self.mapper} maps a source that isn't a transformers model")

    @torch.no_grad()
    def source_kv(self, ids: list[int]) -> tuple[Tensor, Tensor]:
        out = self.source_model.model(torch.tensor([ids], device=DEVICE), use_cache=True)
        layers = out.past_key_values.layers
        keys = [rearrange(layer.keys, "1 head token dim -> token head dim") for layer in layers]
        values = [rearrange(layer.values, "1 head token dim -> token head dim") for layer in layers]
        return torch.stack(keys), torch.stack(values)

    def map_kv(
        self,
        source_keys: Tensor,
        source_values: Tensor,
        source_positions: Tensor,
        target_positions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return map_cache(
            self.mapper,
            source_keys[:, source_positions],
            source_values[:, source_positions],
            source_positions,
            target_positions,
        )


def _transfer_plan(
    replayer: BenchmarkReplayer, settings: dict[str, Any], stripped: str, ids: list[int]
) -> TokenAlignment | None:
    from kvrelay.text import native_tokens, transfer_alignment

    own = native_tokens(
        replayer.target, stripped, ids, settings["chat"], settings.get("native_from")
    )
    prefilled = len(ids) - own
    if replayer.native or prefilled <= 0:
        return None
    if not replayer.aligns:
        return TokenAlignment.identity(ids, prefilled)
    return transfer_alignment(replayer.source, replayer.target, stripped, None, prefilled)


@torch.no_grad()
def _transferred_cache(
    replayer: BenchmarkReplayer, ids: list[int], aligned: TokenAlignment
) -> Layers:
    captured = list(aligned.source[: aligned.ncaptured_tokens])
    key = (tuple(captured), aligned.head, aligned.indices, tuple(ids[: aligned.head]))
    if replayer.mapped is not None and replayer.mapped[0] == key:
        return replayer.mapped[1]
    src_k, src_v = replayer.source_kv(captured)
    at = torch.tensor(aligned.indices, device=src_k.device)
    mapped_k, mapped_v = replayer.map_kv(
        src_k, src_v, at, torch.arange(aligned.head, aligned.length)
    )
    layers: Layers = []
    for k, v in zip(mapped_k, mapped_v, strict=True):
        # Round mapped caches to bf16 to match the engine's cache storage.
        layers.append(
            (
                rearrange(k, "t h d -> 1 h t d").bfloat16().to(DTYPE),
                rearrange(v, "t h d -> 1 h t d").bfloat16().to(DTYPE),
            )
        )
    if aligned.head:
        own = replayer.model.model(
            torch.tensor([ids[: aligned.head]], device=DEVICE), use_cache=True
        ).past_key_values.layers
        for i, (ol, (k, v)) in enumerate(zip(own, layers, strict=True)):
            layers[i] = (torch.cat([ol.keys, k], dim=2), torch.cat([ol.values, v], dim=2))
    replayer.mapped = (key, layers)
    return layers


@torch.no_grad()
def run_with_cache(
    model: Any,
    layers: Layers | None,
    tokens: list[int],
    keep: int,
    device: str | torch.device = DEVICE,
) -> Tensor:
    from transformers import DynamicCache

    cache = None if layers is None else DynamicCache(layers)
    out = model(
        torch.tensor([tokens], device=device),
        past_key_values=cache,
        use_cache=False,
        logits_to_keep=keep,
    )
    return out.logits[0].float().log_softmax(-1)


def zero_mapped_layers(layers: Layers, head: int) -> Layers:
    zeroed: Layers = []
    for keys, values in layers:
        k, v = keys.clone(), values.clone()
        k[:, :, head:, :], v[:, :, head:, :] = 0, 0
        zeroed.append((k, v))
    return zeroed


@torch.no_grad()
def ablate_cache(
    model: Any,
    layers: Layers,
    head: int,
    rest: list[int],
    normal_lps: Tensor,
    *,
    device: str | torch.device = DEVICE,
) -> tuple[float, bool]:
    corrupted = run_with_cache(
        model, zero_mapped_layers(layers, head), rest, len(normal_lps), device=device
    )
    return float((corrupted - normal_lps).abs().max()), bool(
        (corrupted.argmax(-1) != normal_lps.argmax(-1)).any()
    )


def _replay_row(
    replayer: BenchmarkReplayer,
    settings: dict[str, Any],
    sample: dict[str, Any],
    row: dict[str, Any],
    choices: list[str] | None,
    ablate: bool,
) -> tuple[Check | str, tuple[float, bool] | None]:
    if (
        digest([[a for a in args if isinstance(a, str)] for args in sample["arguments"]])
        != row["question_id"]
    ):
        return "its request strings hash differently", None
    prompts: list[tuple[str, list[int], list[int]]] = []
    if choices is None:
        ctx = sample["arguments"][0][0]
        prompts.append((ctx, replayer.target.prompt(ctx), []))
    else:
        for args in sample["arguments"]:
            ids, tail = replayer.target.prompt_pair(args[0], args[1])
            prompts.append((args[0].rstrip(), ids, tail))
    p_hashes, s_hashes, xfer_lens, plans = [], [], [], []
    try:
        for stripped, ids, tail in prompts:
            aligned = _transfer_plan(replayer, settings, stripped, ids)
            plans.append(aligned)
            p_hashes.append(digest(ids + tail))
            s_hashes.append(
                None
                if aligned is None
                else digest(list(aligned.source[: aligned.ncaptured_tokens]))
            )
            xfer_lens.append(0 if aligned is None else aligned.length)
    except ValueError as error:
        return f"this script can't read it: {error}", None
    stored = [
        list(row["prompt_token_hashes"]),
        list(row["source_token_hashes"]),
        list(row["transferred_tokens"]),
    ]
    if [p_hashes, s_hashes, xfer_lens] != stored:
        return "its token hashes differ", None
    if choices is not None:
        ours, zero_raw, abl_delta, ran_abl = [], [], 0.0, False
        for (_, ids, tail), aligned in zip(prompts, plans, strict=True):
            layers = None if aligned is None else _transferred_cache(replayer, ids, aligned)
            rest = ids[(aligned.length if aligned else 0) :] + tail
            lps = run_with_cache(replayer.model, layers, rest, len(tail) + 1)
            ri, tt = torch.arange(len(tail)), torch.tensor(tail, dtype=torch.long)
            ours.append(float(lps[ri, tt].sum()))
            if ablate and layers is not None and aligned is not None:
                cor = run_with_cache(
                    replayer.model, zero_mapped_layers(layers, aligned.head), rest, len(tail) + 1
                )
                abl_delta = max(abl_delta, float((cor - lps).abs().max()))
                zero_raw.append(float(cor[ri, tt].sum()))
                ran_abl = True
            else:
                zero_raw.append(ours[-1])
        stored_lps = np.asarray(row["choice_logprobs"], dtype=float)
        replay_lps = np.asarray(ours, dtype=float)
        if not (np.isfinite(stored_lps).all() and np.isfinite(replay_lps).all()):
            return Check(
                False, False, float("inf"), f"non-finite logprobs: {stored_lps} vs {replay_lps}"
            ), None
        scale = (
            np.array([len(c) for c in choices], dtype=float)
            if settings["metric"] == "acc_norm"
            else np.ones(len(replay_lps))
        )
        stored_pred, replay_pred = int(row["answer"]), int(np.argmax(replay_lps / scale))
        stored_scaled, replay_scaled = stored_lps / scale, replay_lps / scale
        tie = stored_pred == replay_pred or bool(
            (stored_scaled[stored_pred] - stored_scaled[replay_pred])
            + (replay_scaled[replay_pred] - replay_scaled[stored_pred])
            < TOL / min(scale[stored_pred], scale[replay_pred])
        )
        abl = (
            (abl_delta, int(np.argmax(np.asarray(zero_raw) / scale)) != replay_pred)
            if ran_abl
            else None
        )
        return Check(
            stored_pred == replay_pred,
            tie,
            float(np.abs(replay_lps - stored_lps).max()),
            f"stored {stored_pred}, ours {replay_pred}: {stored_lps} vs {replay_lps}",
        ), abl
    from lm_eval.models.utils import (
        handle_stop_sequences,
        normalize_gen_kwargs,
        postprocess_generated_text,
    )

    if row.get("generated_tokens") is None:
        return "missing generated_tokens column", None
    norm: dict[str, Any] = dict(normalize_gen_kwargs(sample["arguments"][0][1]))
    tok = replayer.target.tokenizer
    eos_id = (
        tok.eos_token_id[0]
        if isinstance(tok.eos_token_id, list) and tok.eos_token_id
        else tok.eos_token_id
    )
    stops = handle_stop_sequences(
        norm.get("until"),
        eos=None if not isinstance(eos_id, int) else cast(str, tok.decode([eos_id])),
    )
    gen, aligned = list(row["generated_tokens"]), plans[0]
    layers = None if aligned is None else _transferred_cache(replayer, prompts[0][1], aligned)
    rest = prompts[0][1][(aligned.length if aligned else 0) :] + gen
    lps = run_with_cache(replayer.model, layers, rest, len(gen) + 1)
    walk = Generation(
        cast(Any, tok),
        gen,
        row["generation"],
        lambda p: lps[len(p)],
        set(replayer.target.eos_ids),
        stops,
        lambda text: postprocess_generated_text(text, stops, None),
        norm["max_gen_toks"],
    )
    abl = (
        ablate_cache(replayer.model, layers, aligned.head, rest, lps)
        if (ablate and layers is not None and aligned is not None)
        else None
    )
    return check_greedy(walk), abl


def replay_task(
    replayer: BenchmarkReplayer,
    directory: Path,
    task: str,
    path: Path,
    n: int,
    *,
    no_ablation: bool = False,
) -> bool:
    if missing := missing_columns(path):
        print(f"{directory.name} {task}: skipped, missing columns {missing}")
        return True
    run = json_dict(metadata(path).get("run")) or {}
    settings = json_dict(run.get("settings")) or {}
    if not replayer.native and settings.get("mapper_fit") != replayer.fit:
        used = settings.get("mapper_fit")
        print(f"{directory.name} {task}: skipped, fit {used} != mapper {replayer.fit}")
        return True
    frame = pl.read_parquet(path).sort(KEY)
    mc = str(settings.get("metric", "")).startswith("acc")
    if not mc and "generated_tokens" not in frame.columns:
        print(f"{directory.name} {task}: skipped, missing generated_tokens column for replay")
        return True
    pick = np.random.default_rng(0).choice(frame.height, min(n, frame.height), replace=False)
    rows = [frame.row(int(i), named=True) for i in np.sort(pick)]
    tasks, samples = lm_eval_samples(rows, settings)
    abl_limit = 0 if (replayer.native or no_ablation) else min(3, len(rows))
    outcomes: list[Check | str] = []
    ablations: list[tuple[float, bool]] = []
    for row in rows:
        replayer.mapped = None
        sample = samples[(row["subtask"], row["question"])]
        choices = tasks[row["subtask"]].doc_to_choice(sample["doc"]) if mc else None
        res, abl = _replay_row(replayer, settings, sample, row, choices, len(ablations) < abl_limit)
        outcomes.append(res)
        if abl is not None:
            ablations.append(abl)
    done = [o for o in outcomes if isinstance(o, Check)]
    spread = np.array([r.spread for r in done]) if done else np.array([np.nan])
    measure = "|delta| per choice" if mc else "worst rival margin"
    print(
        f"{directory.name} {task} (commit {str(run.get('commit', ''))[:7]}): {len(done)} checked, "
        f"{len(outcomes) - len(done)} skipped, {sum(r.exact for r in done)} exact, "
        f"{sum(r.within_noise for r in done)} within noise; "
        f"{measure} med {np.median(spread):.3f}, max {spread.max():.3f}",
        flush=True,
    )
    failed = False
    for row, out in zip(rows, outcomes, strict=True):
        if isinstance(out, str):
            print(f"  {row['subtask']} {row['question']} SKIPPED: {out}")
            failed = True
        elif not out.exact:
            verdict = "" if out.within_noise else " DISAGREES"
            failed = failed or not out.within_noise
            print(f"  {row['subtask']} {row['question']}{verdict}: {out.example}")
    if ablations:
        max_d, flips = max(d for d, _ in ablations), sum(f for _, f in ablations)
        kind = "answer flips" if mc else "top-1 mismatches"
        print(
            f"  ablation ({len(ablations)} samples): max |delta| {max_d:.3f} nats, "
            f"{flips}/{len(ablations)} {kind}",
            flush=True,
        )
        if max_d < ABLATION_MIN_DELTA:
            print(
                f"  error: target insensitive to corrupted KV "
                f"(max |delta| {max_d:.3f} < {ABLATION_MIN_DELTA})"
            )
            failed = True
    return failed


def discover_tasks(
    directories: dict[str, Path | None], requested: list[str] | None, notes: list[str]
) -> list[str]:
    if requested:
        return requested
    # When auditing a transfer arm against shared native directories, scope to transfer's tasks
    # so unrelated legacy files in a shared native directory don't clutter the audit.
    transfer_dir = directories.get("transfer")
    if transfer_dir is not None:
        return sorted(p.stem for p in transfer_dir.glob("*.parquet"))
    tasks: set[str] = set()
    skipped: list[str] = []
    for arm, directory in directories.items():
        if directory is None:
            continue
        for path in sorted(directory.glob("*.parquet")):
            if missing := missing_columns(path):
                skipped.append(f"note: {arm} {path.stem}: skipped, missing columns {missing}")
            else:
                tasks.add(path.stem)
    if tasks:
        notes.extend(skipped)
        return sorted(tasks)
    # If every file lacked required columns, include them so audit surfaces them as errors.
    return sorted(
        {p.stem for d in directories.values() if d is not None for p in d.glob("*.parquet")}
    )


def audit(
    directories: dict[str, Path | None],
    tasks: list[str],
    *,
    max_fallback_rate: float = 0.0,
    min_transfer_fraction: float = 0.5,
    initial_notes: list[str] | None = None,
) -> tuple[list[list[str]], list[str]]:
    rows = [["task", "metric", "n", *ARMS, "fallback", "cov(min/med)", "retract", "retention", "p"]]
    notes: list[str] = list(initial_notes or ())
    for task in tasks:
        frames: dict[str, pl.DataFrame] = {}
        metas: dict[str, dict[str, str]] = {}
        schema_broken = False
        for arm, directory in directories.items():
            if directory is None or not (path := directory / f"{task}.parquet").exists():
                continue
            if missing := missing_columns(path):
                notes.append(f"error: {arm} {task}: missing required columns {missing}")
                schema_broken = True
                continue
            frames[arm], metas[arm] = pl.read_parquet(path), metadata(path)
        if not frames:
            continue
        first_arm = next(iter(frames))
        metric, _ = task_spec(metas[first_arm], frames[first_arm])
        means = [
            "-"
            if arm not in frames or (m := frames[arm]["score"].mean()) is None
            else f"{float(cast(float, m)):.3f}"
            for arm in ARMS
        ]
        fb_cell, cov_cell = (
            check_transfer_arm(
                task, frames["transfer"], max_fallback_rate, min_transfer_fraction, notes
            )
            if "transfer" in frames
            else ("-", "-")
        )
        retract_cell = check_provenance(task, metas, notes)
        broken = schema_broken
        for arm, frame in frames.items():
            for problem in self_checks(frame, metric):
                notes.append(f"error: {arm} {task}: {problem}")
                broken = True
            if (
                not frame.is_empty()
                and metric == "exact_match"
                and (u := frame["response"].eq(UNPARSED).mean())
            ):
                notes.append(f"note: {arm} {task}: {float(cast(float, u)):.1%} unparsed")
        if metric.startswith("acc"):
            notes.extend(f"error: {task}: {p}" for p in gold_consistency(frames))
        ret, p = (
            compare(task, frames["transfer"], frames["target"], notes)
            if ("transfer" in frames and "target" in frames and not broken)
            else ("-", "-")
        )
        rows.append(
            [
                task,
                metric,
                str(max(f.height for f in frames.values())),
                *means,
                fb_cell,
                cov_cell,
                retract_cell,
                ret,
                p,
            ]
        )
    return rows, notes


def main(
    replayer_type: type[BenchmarkReplayer] = BenchmarkReplayer, argv: list[str] | None = None
) -> None:
    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser()
    for arm in ARMS:
        parser.add_argument(f"--{arm}", type=Path)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--max-fallback-rate", type=float, default=0.0)
    parser.add_argument("--min-transfer-fraction", type=float, default=0.5)
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument(
        "--artifacts", type=Path, default=Path(os.environ.get("KVRELAY_ARTIFACTS", "artifacts"))
    )
    parser.add_argument("--no-ablation", action="store_true")
    args = parser.parse_args(argv)
    directories: dict[str, Path | None] = {arm: getattr(args, arm) for arm in ARMS}
    for arm, directory in directories.items():
        if directory is not None and not directory.is_dir():
            raise SystemExit(f"--{arm} {directory} isn't a directory")
    if not any(directories.values()):
        raise SystemExit("pass at least one of --source, --target, or --transfer")
    discovery_notes: list[str] = []
    tasks = discover_tasks(directories, args.tasks, discovery_notes)
    rows, notes = audit(
        directories,
        tasks,
        max_fallback_rate=args.max_fallback_rate,
        min_transfer_fraction=args.min_transfer_fraction,
        initial_notes=discovery_notes,
    )
    if len(rows) == 1 and not any(note.startswith("error:") for note in notes):
        raise SystemExit("no record files in the arms given")
    if len(rows) > 1:
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for row in rows:
            print(
                "  ".join(
                    c.ljust(w) if i < 2 else c.rjust(w)
                    for i, (c, w) in enumerate(zip(row, widths, strict=True))
                )
            )
    if notes:
        if len(rows) > 1:
            print()
        print("\n".join(notes))
    failed = any(note.startswith("error:") for note in notes)
    if args.replay > 0:
        print(f"\nreplaying {args.replay} samples in {DTYPE} on {DEVICE}", flush=True)
        for arm in ARMS:
            if (directory := directories[arm]) is None:
                continue
            replayer = replayer_type(directory, args.artifacts)
            for task in tasks:
                if (path := directory / f"{task}.parquet").exists():
                    failed = (
                        replay_task(
                            replayer,
                            directory,
                            task,
                            path,
                            args.replay,
                            no_ablation=args.no_ablation,
                        )
                        or failed
                    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
