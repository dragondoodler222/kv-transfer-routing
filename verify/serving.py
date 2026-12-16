# Audits saved bench-serve / bench-vllm JSON results and cross-run comparability.
#   python verify/serving.py <result.json> [--show-samples]
#   python verify/serving.py <baseline.json> <candidate.json> [...] [--show-samples]
# Reads only model configs/tokenizers from HF hub (HF_HUB_OFFLINE=1 uses local cache).
import argparse
import itertools
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

type Row = dict[str, Any]
type ExportSize = Callable[[int], int]

# Matches kvrelay/cluster/pool.py allocation alignment.
ALIGNMENT = 256
SATURATION_RATIO, MAX_UNDERSATURATED = 0.8, 0.20
EARLY_EOS_MIN_TOKENS, MAX_TINY_FRAC, MIN_MEDIAN_RATIO = 16, 0.10, 0.25
MAX_REPETITION, PROMPT_TOL, OUTPUT_MEDIAN_TOL = 0.50, 0.02, 0.15


def pinned_models(models: str) -> list[tuple[str, str]]:
    return re.findall(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", models)


def model_entries(identity: dict[str, Any]) -> list[str]:
    return [p.strip() for p in str(identity.get("models", "")).split(",") if p.strip()]


# A request that streamed tokens and then failed counts as rejected alone.
def counts_as_done(row: Row) -> bool:
    return bool(row.get("token_times")) and row.get("done") is not None and row.get("error") is None


def aligned(n: int) -> int:
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


# transport.py fetches one contiguous span across exported tensors, padding all but the last.
def fetched(sizes: list[int]) -> int:
    return sum(aligned(s) for s in sizes[:-1]) + sizes[-1]


def dense_export_size(config: Any) -> ExportSize:
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    per_token = config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
    return lambda length: fetched([per_token * length] * 2)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _route_rows(saved: dict[str, Any], route: str) -> list[Row]:
    return (
        list(saved["requests"])
        if route == "mix"
        else [r for r in saved["requests"] if r["route"] == route]
    )


def _route_gpus(saved: dict[str, Any], route: str) -> int:
    cluster, routes = saved["cluster"], list(saved["summary"]["routes"])
    sharing = [r for r in routes if r != "mix"] if saved["workload"].get("mix") else [route]
    used = {
        pool
        for name in sharing
        for pool in (cluster["routes"][name]["decode"], cluster["routes"][name]["prefill"])
        if pool is not None
    }
    return sum(int(cluster["pools"][pool]["gpus"]) for pool in used)


def check_timestamps(rows: Sequence[Row], route: str) -> list[str]:
    errors: list[str] = []
    for index, row in enumerate(rows):
        stamps: list[tuple[str, float]] = [("sent", row["sent"])]
        stages = row.get("stages") or {}
        for stage in ("exported", "fetched", "mapped"):
            if stage in stages:
                stamps.append((stage, stages[stage]))
        if token_times := (row.get("token_times") or []):
            for prev_t, cur_t in itertools.pairwise(token_times):
                if cur_t < prev_t:
                    errors.append(
                        f"{route} request {index}: non-monotonic token_times {prev_t} > {cur_t}"
                    )
                    break
            stamps.extend([("first_token", token_times[0]), ("last_token", token_times[-1])])
        if row.get("done") is not None:
            stamps.append(("done", row["done"]))
        for (a, ta), (b, tb) in itertools.pairwise(stamps):
            if tb < ta:
                errors.append(
                    f"{route} request {index}: out-of-order timestamps {a}={ta} > {b}={tb}"
                )
                break
    return errors


def check_summary(saved: dict[str, Any]) -> list[str]:
    summary, workload = saved["summary"], saved["workload"]
    errors: list[str] = []
    for route, saved_route in summary["routes"].items():
        rows = _route_rows(saved, route)
        done = [r for r in rows if counts_as_done(r)]
        rejected = sum(1 for r in rows if r.get("error") is not None)
        gpus, wall = _route_gpus(saved, route), float(saved_route["wall_seconds"])
        tokens = sum(len(r["token_times"]) for r in done)
        expected_tps = tokens / wall if wall > 0 else 0.0
        if saved_route.get("requests") != len(done):
            errors.append(f"{route}: saved requests {saved_route.get('requests')} != {len(done)}")
        if saved_route.get("rejected") != rejected:
            errors.append(f"{route}: saved rejected {saved_route.get('rejected')} != {rejected}")
        if saved_route.get("gpus") != gpus:
            errors.append(f"{route}: saved gpus {saved_route.get('gpus')} != {gpus}")
        if not _close(float(saved_route.get("output_tokens_per_second", -1.0)), expected_tps):
            errors.append(f"{route}: saved output_tokens_per_second != {expected_tps:.3f}")
        expected_per_gpu = expected_tps / gpus if gpus > 0 else 0.0
        if "output_tokens_per_second_per_gpu" in saved_route and not _close(
            float(saved_route["output_tokens_per_second_per_gpu"]), expected_per_gpu
        ):
            errors.append(
                f"{route}: saved output_tokens_per_second_per_gpu != {expected_per_gpu:.3f}"
            )
        if rejected > 0:
            errors.append(f"{route}: {rejected} rejected/errored requests")
        finished = [r["done"] for r in rows if r.get("done") is not None]
        if finished:
            span = max(finished) - min(r["sent"] for r in rows)
            if workload.get("steady_state"):
                if workload.get("mix") and route != "mix":
                    exp_wall = float(summary["routes"]["mix"]["wall_seconds"])
                    if not _close(exp_wall, wall):
                        errors.append(f"{route}: mix wall {wall} != {exp_wall}")
                elif done:
                    exp_wall = sum(r["done"] - r["sent"] for r in done) / workload["concurrency"]
                    if not _close(exp_wall, wall):
                        errors.append(f"{route}: steady-state wall {wall} != sum(e2e)/c {exp_wall}")
            elif span > wall + 1e-9:
                errors.append(f"{route}: timelines span {span:.3f}s > saved wall {wall:.3f}s")
        errors.extend(check_timestamps(rows, route))
    return errors


def carried_problem(
    row: Row, export_size: ExportSize, own_tokens: bool, suffix: int = 1
) -> str | None:
    carried, source = row["carried_tokens"], row["source_tokens"]
    want = row["prompt_tokens"] - suffix
    if own_tokens and (carried != want or source not in (row["prompt_tokens"], want)):
        return (
            f"carried {carried} of {source} source tokens, "
            f"but the exporter shares the target's {row['prompt_tokens']} tokens"
        )
    if not 0 < carried <= source:
        return f"carried {carried} of {source} source tokens"
    expected = export_size(carried)
    if row["transfer"]["nbytes"] != expected:
        return f"moved {row['transfer']['nbytes']} bytes, but {carried} tokens export {expected}"
    return None


# source_export_size stands in for a non-transformers source, which shares no tokens with target.
def check_transfer_bytes(
    saved: dict[str, Any], source_export_size: ExportSize | None = None
) -> list[str]:
    routes = saved["summary"]["routes"]
    transfers = [r for r in saved["requests"] if r["route"] in routes and r.get("transfer")]
    if not transfers:
        return []
    from transformers import AutoConfig, AutoTokenizer

    from kvrelay.text import ModelText

    cluster = saved["cluster"]
    pinned = pinned_models(saved["identity"]["models"])
    model = {"source": pinned[0], "target": pinned[-1]}
    exports: dict[str, ExportSize] = {}
    for side, (name, rev) in model.items():
        exports[side] = (
            source_export_size
            if side == "source" and source_export_size is not None
            else dense_export_size(AutoConfig.from_pretrained(name, revision=rev))
        )
    shared = False
    if source_export_size is None:
        texts = [
            ModelText(AutoTokenizer.from_pretrained(model[s][0], revision=model[s][1]), [])
            for s in ("source", "target")
        ]
        shared = texts[0].tokens_match(texts[1])
    suffix = int(saved["workload"].get("suffix_tokens", 1))
    errors: list[str] = []
    for index, row in enumerate(transfers):
        side = cluster["pools"][cluster["routes"][row["route"]]["prefill"]]["model"]
        side = "source" if side == "both" else side
        if row.get("carried_tokens") is None or row.get("source_tokens") is None:
            errors.append(
                f"transfer {index} ({row['route']}): missing carried_tokens or source_tokens"
            )
            continue
        if problem := carried_problem(row, exports[side], shared or side == "target", suffix):
            errors.append(f"transfer {index} ({row['route']}): {problem}")
    return errors


def _weighted_quantile(segments: list[tuple[int, float]], q: float) -> float:
    ordered = sorted(segments, key=lambda pair: pair[0])
    cutoff, seen = q * sum(dur for _, dur in ordered), 0.0
    for value, dur in ordered:
        seen += dur
        if seen >= cutoff:
            return float(value)
    return float(ordered[-1][0])


def concurrency_saturation(rows: Sequence[Row], concurrency: int) -> dict[str, float] | None:
    completed = [r for r in rows if r.get("done") is not None]
    n = len(completed)
    if n < concurrency or concurrency <= 0:
        return None
    arrivals = sorted(float(r["sent"]) for r in completed)
    completions = sorted(float(r["done"]) for r in completed)
    if n > 2 * concurrency:
        win_start, win_end = arrivals[concurrency - 1], completions[n - concurrency - 1]
        if win_end <= win_start:
            win_start, win_end = arrivals[0], completions[-1]
    else:
        win_start, win_end = arrivals[concurrency - 1], completions[n - concurrency]
        if win_end <= win_start:
            return None
    if win_end <= win_start:
        return None
    deltas: dict[float, int] = {}
    for row in completed:
        s, d = float(row["sent"]), float(row["done"])
        deltas[s] = deltas.get(s, 0) + 1
        deltas[d] = deltas.get(d, 0) - 1
    active, segments = 0, []
    for prev_t, cur_t in itertools.pairwise(sorted(deltas)):
        active += deltas[prev_t]
        lo, hi = max(prev_t, win_start), min(cur_t, win_end)
        if hi > lo:
            segments.append((active, hi - lo))
    if not segments:
        return None
    total = sum(dur for _, dur in segments)
    under = sum(dur for count, dur in segments if count < SATURATION_RATIO * concurrency) / total
    return {
        "median": _weighted_quantile(segments, 0.50),
        "p10": _weighted_quantile(segments, 0.10),
        "under_fraction": under,
    }


def check_saturation(saved: dict[str, Any]) -> tuple[dict[str, dict[str, float]], list[str]]:
    workload = saved["workload"]
    concurrency = int(workload.get("concurrency") or 0)
    if not workload.get("steady_state") or concurrency <= 0:
        return {}, []
    routes = ["mix"] if workload.get("mix") else list(saved["summary"]["routes"])
    stats, errors = {}, []
    for route in routes:
        if (sat := concurrency_saturation(_route_rows(saved, route), concurrency)) is None:
            continue
        stats[route] = sat
        if sat["median"] < SATURATION_RATIO * concurrency or sat["under_fraction"] > (
            MAX_UNDERSATURATED
        ):
            limit = SATURATION_RATIO * concurrency
            errors.append(
                f"{route}: steady-state starvation (c={concurrency}, med={sat['median']:.1f}, "
                f"p10={sat['p10']:.1f}, {sat['under_fraction']:.1%} < {limit:.1f})"
            )
    return stats, errors


def repetition_fraction(tokens: Sequence[int]) -> float:
    n = len(tokens)
    if n < 2:
        return 0.0
    covered = [False] * n
    for size in (1, 2, 3, 4):
        for i in range(n - 2 * size + 1):
            if tokens[i : i + size] == tokens[i + size : i + 2 * size]:
                for j in range(i, i + 2 * size):
                    covered[j] = True
    return sum(covered) / n


def check_outputs(
    saved: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], list[str], list[str]]:
    new_tokens = saved["workload"].get("new_tokens")
    routes = [r for r in saved["summary"]["routes"] if r != "mix"]
    stats, errors, notes, any_sampled = {}, [], [], False
    for route in routes:
        done = [r for r in _route_rows(saved, route) if counts_as_done(r)]
        if not done:
            continue
        lengths = [len(r["token_times"]) for r in done]
        p10, med = np.percentile(lengths, [10, 50]).tolist()
        stats[route] = {
            "min": float(min(lengths)),
            "p10": float(p10),
            "median": float(med),
            "max": float(max(lengths)),
        }
        if new_tokens is not None and int(new_tokens) >= EARLY_EOS_MIN_TOKENS:
            tiny = sum(n <= 2 for n in lengths) / len(lengths)
            if tiny > MAX_TINY_FRAC:
                errors.append(
                    f"{route}: early termination ({tiny:.1%} <= 2 tokens, new_tokens={new_tokens})"
                )
            if med < MIN_MEDIAN_RATIO * int(new_tokens):
                errors.append(
                    f"{route}: low median output length ({med:.1f} vs new_tokens={new_tokens})"
                )
        if sampled := [r for r in done if "tokens" in r]:
            any_sampled = True
            for i, row in enumerate(sampled):
                tokens = row["tokens"]
                if len(tokens) <= 1 and (new_tokens is None or int(new_tokens) > 1):
                    errors.append(f"{route} sample {i}: empty/1-token output ({len(tokens)})")
                elif len(tokens) >= 4 and (rep := repetition_fraction(tokens)) > MAX_REPETITION:
                    errors.append(f"{route} sample {i}: repetition collapse ({rep:.1%} repeated)")
    if any(counts_as_done(r) for r in saved["requests"]) and not any_sampled:
        notes.append("note: no sampled tokens in JSON (legacy run); skipping token-quality checks")
    return stats, errors, notes


def _show_samples(saved: dict[str, Any]) -> None:
    from transformers import AutoTokenizer

    pinned = pinned_models(saved.get("identity", {}).get("models", ""))
    if not pinned:
        print("  cannot decode samples: no pinned model revision in identity")
        return
    tokenizers: dict[tuple[str, str], Any] = {}
    cluster = saved["cluster"]
    for route in [r for r in saved["summary"]["routes"] if r != "mix"]:
        sampled = [r for r in _route_rows(saved, route) if counts_as_done(r) and "tokens" in r]
        if not sampled:
            continue
        side = cluster["pools"][cluster["routes"][route]["decode"]]["model"]
        if side == "both":
            side = cluster["routes"][route].get("model") or "target"
        key = pinned[0] if side == "source" else pinned[-1]
        tok = tokenizers.setdefault(key, AutoTokenizer.from_pretrained(key[0], revision=key[1]))
        print(f"  samples ({route}):")
        for i, row in enumerate(sampled):
            preview = tok.decode(row["tokens"], skip_special_tokens=False)[:200].replace(
                "\n", "\\n"
            )
            print(f"    [{i}] ({len(row['tokens'])} tok): {preview!r}")


def compare_runs(base: dict[str, Any], cand: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    b_id, c_id = base.get("identity", {}), cand.get("identity", {})
    if b_id.get("gpu") != c_id.get("gpu"):
        errors.append(f"{label}: GPU mismatch ({b_id.get('gpu')} vs {c_id.get('gpu')})")
    b_m, c_m = model_entries(b_id), model_entries(c_id)
    b_tgt, c_tgt = (b_m[-1] if b_m else None), (c_m[-1] if c_m else None)
    if not b_tgt or b_tgt != c_tgt:
        errors.append(f"{label}: target model mismatch ({b_tgt} vs {c_tgt})")
    b_wl, c_wl = base["workload"], cand["workload"]
    for key in ("steady_state", "concurrency", "rate", "new_tokens", "data"):
        if b_wl.get(key) != c_wl.get(key):
            errors.append(f"{label}: workload.{key} mismatch ({b_wl.get(key)} vs {c_wl.get(key)})")
    b_routes, c_routes = list(base["summary"]["routes"]), list(cand["summary"]["routes"])

    def pick(rs: list[str]) -> str:
        return "mix" if "mix" in rs else ("transfer" if "transfer" in rs else rs[0])

    # If either run is a mixed-route run, compare aggregate workloads rather than one sub-route.
    if "mix" in b_routes or "mix" in c_routes:
        pairs = [(pick(b_routes), pick(c_routes))]
    else:
        shared = [r for r in b_routes if r in c_routes]
        pairs = [(r, r) for r in shared]
        for r in c_routes:
            if r not in shared:
                pairs.append((pick(b_routes), r))
    for br, cr in pairs:
        bg, cg = base["summary"]["routes"][br]["gpus"], cand["summary"]["routes"][cr]["gpus"]
        if bg != cg:
            errors.append(f"{label} ({br} vs {cr}): GPU count mismatch ({bg} vs {cg})")
        b_done = [r for r in _route_rows(base, br) if counts_as_done(r)]
        c_done = [r for r in _route_rows(cand, cr) if counts_as_done(r)]
        if not b_done or not c_done:
            continue
        bp, cp = (
            [int(r["prompt_tokens"]) for r in b_done],
            [int(r["prompt_tokens"]) for r in c_done],
        )
        for stat, fn in (("median", np.median), ("mean", np.mean)):
            bv, cv = float(fn(bp)), float(fn(cp))
            if bv > 0 and abs(cv - bv) / bv > PROMPT_TOL:
                errors.append(
                    f"{label} ({br} vs {cr}): prompt {stat} differs ({cv:.1f} vs {bv:.1f})"
                )
        bo = float(np.median([len(r["token_times"]) for r in b_done]))
        co = float(np.median([len(r["token_times"]) for r in c_done]))
        if bo > 0 and abs(co - bo) / bo > OUTPUT_MEDIAN_TOL:
            errors.append(f"{label} ({br} vs {cr}): median output differs ({co:.1f} vs {bo:.1f})")
    return errors


def check_file(
    path: Path, source_export_size: ExportSize | None = None, *, show_samples: bool = False
) -> tuple[dict[str, Any], list[str]]:
    saved = json.loads(path.read_text())
    print(f"{path}\ncommit {saved['commit'][:12]}, workload {saved['workload']}")
    errors = check_summary(saved) + check_transfer_bytes(saved, source_export_size)
    sat_stats, sat_errors = check_saturation(saved)
    out_stats, out_errors, notes = check_outputs(saved)
    errors.extend(sat_errors + out_errors)
    for route, info in saved["summary"]["routes"].items():
        parts = [
            f"{route}: {info['requests']} req ({info['rejected']} rej)",
            f"{info['gpus']} GPU",
            f"{info['output_tokens_per_second']:.1f} tok/s",
        ]
        if route in sat_stats:
            s = sat_stats[route]
            parts.append(f"conc med={s['median']:.1f} p10={s['p10']:.1f}")
        if route in out_stats:
            o = out_stats[route]
            parts.append(f"out {o['min']:.0f}/{o['p10']:.0f}/{o['median']:.0f}/{o['max']:.0f}")
        print("  " + ", ".join(parts))
    for line in notes:
        print(f"  {line}")
    for err in errors:
        print(f"  error: {err}")
    if show_samples:
        _show_samples(saved)
    return saved, errors


def check(
    path: Path, source_export_size: ExportSize | None = None, *, show_samples: bool = False
) -> bool:
    return not check_file(path, source_export_size, show_samples=show_samples)[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--show-samples", action="store_true")
    args = parser.parse_args(argv)
    loaded: list[tuple[Path, dict[str, Any]]] = []
    failed = False
    for path in args.files:
        saved, errors = check_file(path, show_samples=args.show_samples)
        loaded.append((path, saved))
        failed = failed or bool(errors)
    if len(loaded) >= 2:
        base_path, base = loaded[0]
        print(f"\ncomparing against baseline {base_path.name}:")
        for cand_path, cand in loaded[1:]:
            if diffs := compare_runs(base, cand, cand_path.name):
                failed = True
                for diff in diffs:
                    print(f"  error: {diff}")
            else:
                print(f"  {cand_path.name}: comparable")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
