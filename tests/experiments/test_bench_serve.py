import json
import sys
import tomllib
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.config import ClusterConfig, load_cluster, load_pair, parse
from experiments.context import Context
from experiments.registry import PromptSource, check_bench_serve
from experiments.serving.bench import (  # pyright: ignore[reportPrivateUsage]
    MIX,
    _name,
    drive,
    drive_steady,
    network,
    serialize_rows,
    steady_wall,
    summarize,
    timeline_row,
)
from experiments.serving.bench import request as build_request
from experiments.serving.cluster import chosen_routes, plans
from kvrelay.cluster.dense import DenseBackend
from kvrelay.cluster.messages import Sampling, TransferStats
from kvrelay.cluster.router import RoutePlan, RouterRequest, Timeline
from kvrelay.routes import Route


class FakeRouter:
    def __init__(self, *, staggered: bool = False) -> None:
        self.clock = 0.0
        self.staggered = staggered
        self.timelines: dict[int, Timeline] = {}
        self.durations: dict[int, int] = {}
        self.in_flight_at_poll: list[tuple[float, int]] = []
        self.polls: list[float] = []
        self.peak = 0

    @property
    def in_flight(self) -> int:
        return sum(1 for t in self.timelines.values() if t.done is None)

    def generate(self, request: RouterRequest) -> int:
        req_id = len(self.timelines)
        self.timelines[req_id] = Timeline(request.route, len(request.prompt), self.clock, ("w",))
        self.durations[req_id] = request.sampling.max_tokens if self.staggered else 2
        self.peak = max(self.peak, self.in_flight)
        return req_id

    def poll(self, timeout: float = 0.0) -> list[int]:
        self.polls.append(timeout)
        self.in_flight_at_poll.append((self.clock, self.in_flight))
        self.clock += 1.0
        done = []
        for req_id, timeline in self.timelines.items():
            dur = self.durations[req_id]
            if timeline.done is None and self.clock - timeline.sent >= dur:
                timeline.token_times = [timeline.sent + k for k in range(1, dur + 1)]
                timeline.tokens = [1] * dur
                timeline.done = timeline.sent + dur
                done.append(req_id)
        return done


def _cluster(text: str) -> ClusterConfig:
    return parse(ClusterConfig, tomllib.loads(f'gpu = "B300"\n{text}') | {"name": "c"}, "c")


def test_drive_closed_loop_burst_and_poisson() -> None:
    reqs = [RouterRequest("target", [1, 2, 3], Sampling(2)) for _ in range(5)]
    router = FakeRouter()
    assert drive(router, reqs, None, 2) == list(range(5))  # pyright: ignore[reportArgumentType]
    assert router.peak == 2
    assert all(t.done is not None for t in router.timelines.values())

    burst = [RouterRequest("target", [1, 2], Sampling(2)) for _ in range(20)]
    burst_router = FakeRouter()
    assert drive(burst_router, burst, None, 20) == list(range(20))  # pyright: ignore[reportArgumentType]
    assert 0.0 in burst_router.polls

    poisson = FakeRouter()
    assert drive(poisson, burst[:4], rate=1e6, concurrency=None, seed=1) == [0, 1, 2, 3]  # pyright: ignore[reportArgumentType]


def test_summarize_mix_and_network() -> None:
    timed = Timeline(
        "transfer",
        10,
        0.0,
        ("p", "d"),
        {"exported": 1.0, "fetched": 1.5},
        TransferStats("p", 1000, 0.5, 0.25),
    )
    target_tl = Timeline("target", 10, 0.0, ("d",))
    for tl in (timed, target_tl):
        tl.token_times, tl.tokens, tl.done = [2.0, 3.0, 4.0], [1, 2, 3], 4.0
    timed.extra["accepted"] = 2.0
    summary = summarize(
        {"transfer": [timed], "target": [target_tl]},
        {"transfer": 10.0, "target": 5.0},
        {"transfer": 2, "target": 1},
        Namespace(slo_ttft=1.0, slo_tpot=None),
    )
    row = summary["routes"]["transfer"]
    assert (row["ttft"]["p50"], row["tpot"]["p50"]) == (2.0, 1.0)
    assert row["output_tokens_per_second_per_gpu"] == 3 / 10 / 2
    assert row["goodput_requests_per_second"] == 0.0
    assert (row["prefill_exported"]["p50"], row["transfer_seconds"]["p50"]) == (1.0, 0.5)
    assert "prefill_exported" not in summary["routes"]["target"]
    assert row["extra"] == {"accepted": 2.0}
    assert "extra" not in summary["routes"]["target"]
    assert "extra" not in timeline_row(target_tl)
    assert summary["routes"]["target"]["output_tokens_per_second_per_gpu"] == 3 / 5

    untimed = Timeline("transfer", 10, 0.0, ("p", "d"), {}, TransferStats("p", 3000, 0.5, None))
    link = network([timed, untimed])["p->d"]
    assert link["bytes"] == 4000
    assert link["wire_gb_per_second"] == 1000 / 0.25 / 1e9
    saved = json.loads(json.dumps(timeline_row(timed)))
    assert saved["transfer"]["nbytes"] == 1000
    assert "tokens" not in saved

    mix_tl = Timeline("transfer", 10, 0.0, ("p", "d"), {}, TransferStats("p", 1000, 0.5, 0.25))
    mix_tl.token_times, mix_tl.tokens, mix_tl.done = [1.0], [1], 1.0
    timelines = {"transfer": [mix_tl], "target": [], MIX: [mix_tl]}
    mix_summary = summarize(
        timelines,
        dict.fromkeys(timelines, 1.0),
        dict.fromkeys(timelines, 2),
        Namespace(slo_ttft=None, slo_tpot=None),
    )
    assert mix_summary["network"]["p->d"]["transfers"] == 1
    assert mix_summary["routes"][MIX]["requests"] == 1
    assert mix_summary["routes"]["target"]["requests"] == 0

    # A request that streamed tokens before erroring counts as rejected alone.
    errored = Timeline("target", 10, 0.0, ("d",))
    errored.token_times, errored.tokens, errored.done, errored.error = [1.0], [9], 1.5, "refused"
    err_summary = summarize(
        {"target": [target_tl, errored]},
        {"target": 5.0},
        {"target": 1},
        Namespace(slo_ttft=None, slo_tpot=None),
    )
    assert (
        err_summary["routes"]["target"]["requests"],
        err_summary["routes"]["target"]["rejected"],
    ) == (1, 1)
    assert err_summary["routes"]["target"]["output_tokens_per_second"] == 3 / 5.0


def test_serialize_rows_keeps_sampled_tokens_per_route() -> None:
    def done_tl(route: str, seed: int) -> Timeline:
        tl = Timeline(route, 8, 0.0, ("w",))
        tl.token_times, tl.tokens, tl.done = [0.5, 1.0], [seed, seed + 1], 1.0
        return tl

    failed = Timeline("a", 8, 0.0, ("w",), done=0.5, error="err")
    timelines = {
        "a": [failed, done_tl("a", 10), done_tl("a", 20), done_tl("a", 30)],
        "b": [done_tl("b", 40), done_tl("b", 50)],
    }
    rows = serialize_rows(timelines, ["a", "b"], sample_tokens=2)
    assert len(rows) == 6
    assert "tokens" not in rows[0]
    assert rows[1]["tokens"] == [10, 11]
    assert rows[2]["tokens"] == [20, 21]
    assert "tokens" not in rows[3]
    assert rows[4]["tokens"] == [40, 41]
    assert rows[5]["tokens"] == [50, 51]
    assert timeline_row(done_tl("a", 1), keep_tokens=True)["tokens"] == [1, 2]
    assert "tokens" not in timeline_row(done_tl("a", 1))


def test_cluster_planning_roles_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = _cluster(
        '[pools.prefill]\nmodel = "target"\ngpus = 2\n[pools.decode]\nmodel = "target"\ngpus = 6\n'
        '[routes]\nsplit = { prefill = "prefill", decode = "decode" }\n',
    )
    context = Context(load_pair("qwen3-1.7b-32b"))
    assert plans(context, split, ["split"]) == {
        "split": RoutePlan("decode", Route.TRANSFER, "identity", prefill="prefill")
    }
    assert chosen_routes(context, split, None) == ["split"]
    assert chosen_routes(context, load_cluster("disaggregated-4-4-b300"), None) == [
        "target",
        "source",
    ]

    both = _cluster(
        '[pools.pair]\nmodel = "both"\ngpus = 2\n[pools.big]\nmodel = "target"\ngpus = 1\n'
        "[routes]\n"
        'local = { prefill = "pair", decode = "pair" }\n'
        'small = { decode = "pair", model = "source" }\n'
        'remote = { prefill = "pair", decode = "big" }\n',
    )
    assert both.roles("pair") == {Route.SOURCE: "source", Route.TARGET: "target"}
    assert both.roles("big") == {Route.TARGET: "target"}
    assert [both.relay_route(r) for r in ("local", "small", "remote")] == [
        "transfer",
        "source",
        "transfer",
    ]
    assert [both.answering(r) for r in ("local", "small", "remote")] == [
        "target",
        "source",
        "target",
    ]

    pools = '[pools.a]\nmodel = "target"\ngpus = 1\n[pools.b]\nmodel = "target"\ngpus = 1\n'
    for routes, msg in (
        (
            'split = { prefill = "a", decode = "b" }\nback = { prefill = "b", decode = "a" }',
            "prefills for others",
        ),
        ('local = { prefill = "a", decode = "a" }', "must hold both"),
        ('native = { decode = "a", model = "target" }', "names its model"),
    ):
        with pytest.raises(SystemExit, match=msg):
            _cluster(f"{pools}[routes]\n{routes}\n")

    xyz = "".join(f'[pools.{name}]\nmodel = "both"\ngpus = 1\n' for name in "xyz")
    chain = (
        'one = { prefill = "x", decode = "y" }\n'
        'two = { prefill = "y", decode = "z" }\n'
        'local = { prefill = "z", decode = "z" }\n'
    )
    _cluster(f"{xyz}[routes]\n{chain}")
    with pytest.raises(SystemExit, match="cycle of pools x -> y -> z -> x"):
        _cluster(f'{xyz}[routes]\n{chain}three = {{ prefill = "z", decode = "x" }}\n')


def test_suffix_naming_request_and_checks() -> None:
    ctx = Context(load_pair("qwen3-1.7b-32b"))
    cluster = load_cluster("target-only-8-b300")
    args = Namespace(
        name=None,
        rate=None,
        concurrency=16,
        data=PromptSource("corpus", "format-mix"),
        prompt_tokens=None,
        replay=False,
        requests=64,
        new_tokens=128,
        suffix_tokens=64,
        seed=0,
        mix=None,
    )
    assert "-suffix64" in _name(ctx, cluster, ["target"], args)
    args.suffix_tokens = 1
    assert "-suffix" not in _name(ctx, cluster, ["target"], args)
    args.repeat_prompts = True
    assert "-repeat" in _name(ctx, cluster, ["target"], args)

    class FakeText:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def tokens_match(self, other: "FakeText") -> bool:
            return self.tag == other.tag

    req = build_request(
        SimpleNamespace(models=("src", "tgt"), text=lambda m: FakeText(m)),  # type: ignore[arg-type]
        SimpleNamespace(
            router=SimpleNamespace(
                plans={"split": RoutePlan("decode", Route.TRANSFER, "identity", prefill="prefill")}
            ),
            cluster=SimpleNamespace(answering=lambda _: "target"),
        ),  # type: ignore[arg-type]
        Namespace(new_tokens=4, suffix_tokens=3),
        "split",
        [10, 20, 30, 40, 50],
        cache_salt="s0",
    )
    assert req.aligned is not None
    assert req.aligned.ncaptured_tokens == 2
    assert req.aligned.indices == (0, 1)
    assert req.cache_salt == "s0"

    with pytest.raises(SystemExit, match="repeat-prompts"):
        check_bench_serve(
            ctx,
            Namespace(
                mix=None,
                routes=["target"],
                replay=False,
                data=PromptSource("corpus", "format-mix"),
                prompt_tokens=None,
                repeat_prompts=True,
                cluster="target-only-8-b300",
            ),
        )


def test_dense_backend_metrics_and_steady_drive() -> None:
    relay_stub = SimpleNamespace(
        busy=False,
        submit=lambda t: t,
        export=lambda p, n, cache_salt=None: (p, n, cache_salt),
        cancel=lambda _: False,
        step=list,
        metrics=lambda: {
            Route.TARGET: SimpleNamespace(
                requests={"finished": 4},
                runner=SimpleNamespace(
                    forward_execution_seconds={"decode": 1.5},
                    cuda_graph_passes={"decode_cuda_graph": 10, "prefill_cuda_graph": 2},
                ),
            )
        },
        runtime_stats=lambda: {
            Route.TARGET: {
                "steps": {"decode_steps": 10, "mixed_steps": 2},
                "overlap": {"enqueues": 9, "continuations": 8},
            }
        },
    )
    reported = DenseBackend(relay_stub).metrics()["target"]  # pyright: ignore[reportArgumentType]
    assert reported["cuda_graph_passes"] == {"decode_cuda_graph": 10, "prefill_cuda_graph": 2}
    assert reported["steps"] == {"decode_steps": 10, "mixed_steps": 2}
    assert reported["overlap"] == {"enqueues": 9, "continuations": 8}

    router = FakeRouter(staggered=True)
    concurrency = 4
    measured = [RouterRequest("target", [1, 2, 3], Sampling(4)) for _ in range(8)]
    fillers = [RouterRequest("target", [4, 5, 6], Sampling(4)) for _ in range(4)]
    ids = drive_steady(router, measured, fillers, concurrency)  # pyright: ignore[reportArgumentType]
    assert len(ids) == 8
    assert router.in_flight == 0
    assert [router.durations[i] for i in range(concurrency)] == [1, 2, 3, 4]
    timelines = [router.timelines[i] for i in ids]
    first_sent = min(t.sent for t in timelines)
    last_done = max(t.done for t in timelines if t.done is not None)
    during = [n for t, n in router.in_flight_at_poll if first_sent <= t < last_done]
    assert during
    assert all(n == concurrency for n in during)
    wall = steady_wall(timelines, concurrency, 999.0)
    assert wall == pytest.approx(8 * 4 / concurrency)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "verify"))
    import serving as verify_serving  # pyright: ignore[reportMissingImports]

    summary = summarize(
        {"target": timelines},
        {"target": wall},
        {"target": 1},
        Namespace(slo_ttft=None, slo_tpot=None),
    )
    saved = {
        "cluster": {
            "pools": {"target": {"model": "target", "gpus": 1}},
            "routes": {"target": {"decode": "target", "prefill": None}},
        },
        "workload": {"concurrency": concurrency, "steady_state": True},
        "summary": summary,
        "requests": [timeline_row(t) for t in timelines],
    }
    assert verify_serving.check_summary(saved) == []
