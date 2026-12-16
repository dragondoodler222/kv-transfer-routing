# Cluster serving benchmark under Poisson rate or closed-loop concurrency load.

import json
import random
import statistics
import time
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import msgspec
import numpy as np

from experiments.config import RESULTS, ClusterConfig, load_cluster
from experiments.context import Context
from experiments.data.corpora import corpus, data_identity
from experiments.registry import PromptSource
from experiments.serving.cluster import RunningCluster, chosen_routes, on_node
from kvrelay.alignment import TokenAlignment
from kvrelay.cluster.messages import Sampling
from kvrelay.cluster.router import Router, RouterRequest, Timeline
from kvrelay.corpus import packed
from kvrelay.routes import Route
from kvrelay.text import pair

# Uniform warm-up prompt count so clusters of different sizes time the exact same prompts.
WARM_UP_PROMPTS = 16
WARM_UP_PER_WORKER = 2
MIX = "mix"


def warm_up_count(cluster: ClusterConfig) -> int:
    return max(
        WARM_UP_PROMPTS, WARM_UP_PER_WORKER * max(pool.gpus for pool in cluster.pools.values())
    )


def poisson_arrivals(count: int, rate: float, seed: int) -> list[float]:
    rng, now = random.Random(seed), 0.0
    out: list[float] = []
    for _ in range(count):
        now += rng.expovariate(rate)
        out.append(now)
    return out


def workload_tag(args: Namespace) -> str:
    load = f"rate{args.rate}" if args.rate is not None else f"concurrency{args.concurrency}"
    data = str(args.data).replace(":", "-")
    data += f"-tokens{args.prompt_tokens}" if args.prompt_tokens else ""
    tag = f"{data}-{load}-n{args.requests}-out{args.new_tokens}"
    if getattr(args, "suffix_tokens", 1) != 1:
        tag += f"-suffix{args.suffix_tokens}"
    if getattr(args, "repeat_prompts", False):
        tag += "-repeat"
    if args.seed:
        tag += f"-seed{args.seed}"
    return tag


def _time_requests(
    router: Router,
    requests: list[RouterRequest],
    fillers: list[RouterRequest],
    args: Namespace,
) -> tuple[list[int], float]:
    started = time.perf_counter()
    if args.rate is None:
        sent = drive_steady(router, requests, fillers, args.concurrency)
        wall = steady_wall(
            [router.timelines[req_id] for req_id in sent],
            args.concurrency,
            time.perf_counter() - started,
        )
        return sent, wall
    sent = drive(router, requests, args.rate, args.concurrency, args.seed)
    return sent, time.perf_counter() - started


def run(context: Context, args: Namespace) -> None:
    cluster = load_cluster(args.cluster)
    asked = list(args.mix) if args.mix else args.routes
    routes = chosen_routes(context, cluster, asked)
    replay = cluster.uses_replay(routes)
    node = on_node(context, cluster)
    data: PromptSource = args.data
    uses_mapper = any(cluster.maps(route) for route in routes)
    external = context.pair.source.external_source
    identity = node.identity(node.models, node.recipe if uses_mapper and external is None else None)
    if uses_mapper and external is not None:
        identity |= external.mapper_identity(context)
    identity["cluster"] = cluster.identity
    uses_capture = data.captured or replay
    # check_bench_serve refuses captured prompts or replay pools without an external source.
    if uses_capture:
        assert external is not None
        captured = external.capture_identity(context, data, args.prompt_tokens)
        for key, value in captured.items():
            identity.setdefault(key, value)
    else:
        identity |= data_identity(corpus(data.name))
    name = _name(context, cluster, routes, args)
    path = node.output(RESULTS, "bench-serve", node.models, name, ".json")
    node.check_result(path, identity)

    warm = warm_up_count(cluster)
    counts = [warm] * len(routes) + [args.requests] * (1 if args.mix else len(routes))
    steady = args.rate is None
    repeat = bool(getattr(args, "repeat_prompts", False))
    replay_prompts = None
    if uses_capture:
        assert external is not None
        prompts_file, targets = external.captured_prompts(
            context,
            data,
            sum(counts),
            replay,
            args.suffix_tokens,
            repeat,
            uses_mapper,
            args.prompt_tokens,
        )
        replay_prompts = prompts_file if replay else None
        it = iter(targets)
        prompts = [[next(it) for _ in range(count)] for count in counts]
    else:
        prompts = prompt_sets(context, data.name, counts, args.prompt_tokens)

    gpus = {route: cluster.route_gpus(route) for route in routes}
    with RunningCluster(context, args.cluster, routes, replay_prompts) as served:
        router = served.router

        def build(pairs: Sequence[tuple[str, list[int]]], prefix: str) -> list[RouterRequest]:
            return [
                request(context, served, args, r, p, f"{prefix}-{i}")
                for i, (r, p) in enumerate(pairs)
            ]

        for route, ids in zip(routes, prompts[: len(routes)], strict=True):
            drive(router, build([(route, p) for p in ids], f"warm-{route}"), None, warm)
            print(f"{route}: warm", flush=True)

        timed: dict[str, list[int]] = {}
        walls: dict[str, float] = {}
        if args.mix:
            drawn = random.Random(f"{MIX}-{args.seed}").choices(
                routes, weights=[args.mix[r] for r in routes], k=args.requests
            )
            mixed = build(list(zip(drawn, prompts[len(routes)], strict=True)), MIX)
            filler_count = max(warm, args.concurrency or 0)
            filler_drawn = random.Random(f"{MIX}-fill-{args.seed}").choices(
                routes, weights=[args.mix[r] for r in routes], k=filler_count
            )
            filler_prompts = [
                prompts[routes.index(route)][i % warm] for i, route in enumerate(filler_drawn)
            ]
            fillers = build(list(zip(filler_drawn, filler_prompts, strict=True)), f"{MIX}-fill")
            print(f"mix: timing {args.requests} requests", flush=True)
            sent, wall = _time_requests(router, mixed, fillers, args)
            timed = {route: [] for route in routes}
            for route, req_id in zip(drawn, sent, strict=True):
                timed[route].append(req_id)
            timed[MIX] = sent
            walls = dict.fromkeys(timed, wall)
        else:
            for route, warm_ids, ids in zip(
                routes, prompts[: len(routes)], prompts[len(routes) :], strict=True
            ):
                requests = build([(route, p) for p in ids], route)
                fillers = build([(route, p) for p in warm_ids], f"fill-{route}")
                tokens_label = (
                    f"{args.prompt_tokens}in/{args.new_tokens}out"
                    if args.prompt_tokens is not None
                    else f"{args.new_tokens}out"
                )
                print(f"{route}: timing {args.requests} requests ({tokens_label})", flush=True)
                timed[route], walls[route] = _time_requests(router, requests, fillers, args)

        stats = router.report()
        timelines = {
            route: [router.timelines[req_id] for req_id in ids] for route, ids in timed.items()
        }
        route_gpus = dict.fromkeys(timed, cluster.route_gpus(*routes)) if args.mix else gpus
        summary = summarize(timelines, walls, route_gpus, args)
        print(json.dumps(summary, indent=2), flush=True)
        rows = serialize_rows(timelines, routes)
        saved = {
            "cluster": msgspec.to_builtins(cluster),
            "workload": vars(args) | {"data": str(data), "steady_state": steady},
            "summary": summary,
            "requests": rows,
            "workers": {w: msgspec.to_builtins(s) for w, s in stats.items()},
        }
        node.write_result(path, identity, saved)
        print(f"saved {path}", flush=True)


# Disjoint prompt slices per warm-up and route prevent cross-route prefix cache hits.
def prompt_sets(
    context: Context, data: str, counts: list[int], tokens: int | None = None
) -> list[list[list[int]]]:
    stream = corpus(data).prompts(context.text(context.pair.target).tokenizer)
    if tokens is not None:
        stream = packed(stream, tokens)
    sets: list[list[list[int]]] = []
    for count in counts:
        sets.append([next(stream) for _ in range(count)])
    return sets


def request(
    context: Context,
    served: RunningCluster,
    args: Namespace,
    route: str,
    ids: list[int],
    cache_salt: str | None = None,
) -> RouterRequest:
    target = context.text(context.models[1])
    sampling = Sampling(args.new_tokens)
    plan = served.router.plans[route]
    suffix = args.suffix_tokens

    def check_suffix(prompt: list[int]) -> None:
        if len(prompt) <= suffix:
            raise ValueError(
                f"{route}: prompt of {len(prompt)} tokens isn't longer than {suffix} suffix tokens"
            )

    needs_source = plan.maps or served.cluster.answering(route) == "source"
    if needs_source:
        source = context.text(context.models[0])
        if plan.maps and not source.tokens_match(target):
            both = pair(source, target, ids)
            check_suffix(both.target)
            aligned = both.transfer(len(both.target) - suffix)
            if aligned is None:
                raise ValueError(
                    f"{route}: no source token ends within the prompt's transferred part"
                )
            return RouterRequest(route, both.target, sampling, aligned, cache_salt=cache_salt)
        if not source.tokens_match(target) and served.cluster.answering(route) == "source":
            ids = pair(source, target, ids).source
    if plan.relay_route == Route.TRANSFER and suffix > 1:
        check_suffix(ids)
        return RouterRequest(
            route,
            ids,
            sampling,
            TokenAlignment.identity(ids, len(ids) - suffix),
            cache_salt=cache_salt,
        )
    return RouterRequest(route, ids, sampling, cache_salt=cache_salt)


def drive(
    router: Router,
    requests: Sequence[RouterRequest],
    rate: float | None,
    concurrency: int | None,
    seed: int = 0,
) -> list[int]:
    arrivals = poisson_arrivals(len(requests), rate, seed) if rate is not None else []
    start = time.perf_counter()
    ids: list[int] = []
    while len(ids) < len(requests) or router.in_flight:
        elapsed = time.perf_counter() - start
        # Poll every 16 submissions in bursts so workers start decoding and freeing slots promptly.
        sent_now = 0
        while len(ids) < len(requests):
            due = rate is None or arrivals[len(ids)] <= elapsed
            room = concurrency is None or router.in_flight < concurrency
            if not (due and room):
                break
            ids.append(router.generate(requests[len(ids)]))
            sent_now += 1
            if sent_now >= 16:
                router.poll(0.0)
                sent_now = 0
        # Keep the 50 ms poll wait at the concurrency cap to avoid spinning on overdue arrivals.
        wait = 0.05
        if rate is not None and len(ids) < len(requests):
            room = concurrency is None or router.in_flight < concurrency
            if room:
                elapsed = time.perf_counter() - start
                wait = max(0.0, min(wait, arrivals[len(ids)] - elapsed))
        router.poll(wait)
    return ids


# Copies of a template keep its salt as a prefix. Routes that share a worker pool then can't reuse
# each other's prefix cache.
def _salted(template: RouterRequest, suffix: str) -> str:
    if template.cache_salt is None:
        return suffix
    return f"{template.cache_salt}-{suffix}"


# Ramp-up sizes grow with the slot, so the ramp's requests finish one after another.
def ramp_tokens(slot: int, max_tokens: int, concurrency: int) -> int:
    return max(1, (slot + 1) * max_tokens // concurrency)


# Ramp-up requests first, then the measured ones, then fillers until every measured request has
# finished, so `concurrency` requests stay in flight across the whole measured window.
class SteadyOrder[T]:
    def __init__(self, ramp: Sequence[T], measured: Sequence[T], filler: Callable[[int], T]):
        self._ramp = ramp
        self._measured = measured
        self._filler = filler
        self._ramp_index = 0
        self._measured_index = 0
        self._filler_index = 0
        self._finished = 0

    @property
    def done(self) -> bool:
        return self._finished >= len(self._measured)

    def count_finished(self) -> None:
        self._finished += 1

    # The next request and its index among the measured ones, or None when only waiting is left.
    def next(self) -> tuple[T, int | None] | None:
        if self._ramp_index < len(self._ramp):
            self._ramp_index += 1
            return self._ramp[self._ramp_index - 1], None
        if self._measured_index < len(self._measured):
            self._measured_index += 1
            return self._measured[self._measured_index - 1], self._measured_index - 1
        if not self.done:
            self._filler_index += 1
            return self._filler(self._filler_index - 1), None
        return None


def drive_steady(
    router: Router,
    measured: Sequence[RouterRequest],
    fillers: Sequence[RouterRequest],
    concurrency: int,
) -> list[int]:
    if not measured:
        return []
    if not fillers:
        raise ValueError("steady-state driving needs filler requests")
    ramp: list[RouterRequest] = []
    for i in range(concurrency):
        template = fillers[i % len(fillers)]
        tokens = ramp_tokens(i, template.sampling.max_tokens, concurrency)
        sampling = msgspec.structs.replace(template.sampling, max_tokens=tokens)
        salt = _salted(template, f"ramp-{i}")
        ramp.append(replace(template, sampling=sampling, cache_salt=salt))

    def filler(index: int) -> RouterRequest:
        template = fillers[index % len(fillers)]
        return replace(template, cache_salt=_salted(template, f"fill-{index}"))

    order = SteadyOrder(ramp, measured, filler)
    measured_ids: list[int] = []
    measured_set: set[int] = set()

    def poll_and_count(timeout: float) -> None:
        for finished in router.poll(timeout):
            if finished in measured_set:
                order.count_finished()

    while not order.done or router.in_flight:
        sent_now = 0
        while router.in_flight < concurrency:
            item = order.next()
            if item is None:
                break
            request, index = item
            request_id = router.generate(request)
            if index is not None:
                measured_ids.append(request_id)
                measured_set.add(request_id)
            sent_now += 1
            if sent_now >= 16:
                poll_and_count(0.0)
                sent_now = 0
        poll_and_count(0.05)
    return measured_ids


# A route handler can stream tokens before an error ends the request, which then counts as
# rejected alone. verify/serving.py counts requests the same way.
def counts_as_done(timeline: Timeline) -> bool:
    return bool(timeline.token_times) and timeline.done is not None and timeline.error is None


# Effective wall time for the measured requests alone: since `concurrency` requests run in parallel,
# dividing total measured request time by `concurrency` excludes ramp-up and filler work.
def steady_wall(timelines: Sequence[Timeline], concurrency: int, fallback: float) -> float:
    done = [t for t in timelines if counts_as_done(t)]
    if not done:
        return fallback
    return sum(t.done - t.sent for t in done if t.done is not None) / concurrency


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    p50, p90, p99 = np.percentile(values, [50, 90, 99]).tolist()
    return {"mean": statistics.mean(values), "p50": p50, "p90": p90, "p99": p99}


def _ttft(timeline: Timeline) -> float:
    return timeline.token_times[0] - timeline.sent


def _tpot(timeline: Timeline) -> float | None:
    times = timeline.token_times
    if len(times) < 2:
        return None
    return (times[-1] - times[0]) / (len(times) - 1)


def _good(timeline: Timeline, args: Namespace) -> bool:
    if args.slo_ttft is not None and _ttft(timeline) > args.slo_ttft:
        return False
    tpot = _tpot(timeline)
    return args.slo_tpot is None or tpot is None or tpot <= args.slo_tpot


def summarize(
    timelines: Mapping[str, list[Timeline]],
    walls: Mapping[str, float],
    gpus: Mapping[str, int],
    args: Namespace,
) -> dict[str, Any]:
    routes: dict[str, Any] = {}
    for route, members in timelines.items():
        wall = walls[route]
        done = [t for t in members if counts_as_done(t)]
        ttft = [_ttft(t) for t in done]
        tpot: list[float] = []
        for timeline in done:
            gap = _tpot(timeline)
            if gap is not None:
                tpot.append(gap)
        good = [t for t in done if _good(t, args)]
        tokens = sum(len(t.tokens) for t in done)
        row: dict[str, Any] = {
            "requests": len(done),
            "rejected": sum(1 for t in members if t.error is not None),
            "wall_seconds": wall,
            "gpus": gpus[route],
            "ttft": _percentiles(ttft),
            "tpot": _percentiles(tpot),
            "e2e": _percentiles([t.done - t.sent for t in done if t.done is not None]),
            "output_tokens_per_second": tokens / wall,
            "output_tokens_per_second_per_gpu": tokens / wall / gpus[route],
            "goodput_requests_per_second": len(good) / wall,
        }
        exported = [t.stages["exported"] - t.sent for t in done if "exported" in t.stages]
        if exported:
            row["prefill_exported"] = _percentiles(exported)
            row["transfer_seconds"] = _percentiles(
                [t.transfer.seconds for t in done if t.transfer is not None]
            )
            stages = [t.stages for t in done if {"fetched", "mapped"} <= set(t.stages)]
            row["fetched_to_mapped"] = _percentiles([s["mapped"] - s["fetched"] for s in stages])
            row["mapped_to_first_token"] = _percentiles(
                [t.token_times[0] - t.stages["mapped"] for t in done if "mapped" in t.stages]
            )
        extra = _extra_means(done)
        if extra:
            row["extra"] = extra
        routes[route] = row
    every: list[Timeline] = []
    for route, members in timelines.items():
        if route != MIX:
            every.extend(members)
    return {"routes": routes, "network": network(every)}


# Means of the numbers a route handler reported, over the requests that reported each one.
def _extra_means(timelines: list[Timeline]) -> dict[str, float]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for timeline in timelines:
        for key, value in timeline.extra.items():
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1
    return {key: sums[key] / counts[key] for key in sorted(sums)}


# Per-link NIXL stats; wire bandwidth counts only transfers NIXL timed.
def network(timelines: list[Timeline]) -> dict[str, Any]:
    links: dict[str, list[Timeline]] = {}
    for timeline in timelines:
        if timeline.transfer is not None:
            links.setdefault(f"{timeline.workers[0]}->{timeline.workers[1]}", []).append(timeline)
    result: dict[str, Any] = {}
    for link, members in sorted(links.items()):
        transfers = [t.transfer for t in members if t.transfer is not None]
        total = sum(t.nbytes for t in transfers)
        wire: list[float] = []
        wire_bytes = 0
        for transfer in transfers:
            if transfer.wire_seconds is not None:
                wire.append(transfer.wire_seconds)
                wire_bytes += transfer.nbytes
        result[link] = {
            "transfers": len(transfers),
            "bytes": total,
            "bytes_per_prompt_token": total / sum(t.prompt_tokens for t in members),
            "seconds": _percentiles([t.seconds for t in transfers]),
            "wire_seconds": _percentiles(wire),
            "wire_gb_per_second": wire_bytes / sum(wire) / 1e9 if wire and sum(wire) else None,
        }
    return result


def timeline_row(timeline: Timeline, keep_tokens: bool = False) -> dict[str, Any]:
    row = msgspec.to_builtins(timeline)
    if keep_tokens:
        row["tokens"] = list(timeline.tokens)
    else:
        del row["tokens"]
    if not row["extra"]:
        del row["extra"]
    return row


def serialize_rows(
    timelines: Mapping[str, Sequence[Timeline]],
    routes: Sequence[str],
    sample_tokens: int = 5,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for route in routes:
        kept = 0
        for tl in timelines.get(route, ()):
            keep = kept < sample_tokens and counts_as_done(tl)
            if keep:
                kept += 1
            rows.append(timeline_row(tl, keep_tokens=keep))
    return rows


def _name(context: Context, cluster: ClusterConfig, routes: Sequence[str], args: Namespace) -> str:
    if args.name:
        return args.name
    mappers: list[str] = []
    if any(cluster.maps(route) for route in routes):
        if context.pair.source.external_source is not None:
            assert context.mapper_name is not None
            mappers = [context.mapper_name]
        else:
            mappers = [context.recipe.name]
    served = "+".join(routes)
    if args.mix:
        served = f"{MIX}-" + "+".join(f"{route}={share:g}" for route, share in args.mix.items())
    return "-".join([cluster.name, served, *mappers, workload_tag(args)])
