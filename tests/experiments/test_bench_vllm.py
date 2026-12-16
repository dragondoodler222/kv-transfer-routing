import asyncio
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from experiments.baselines.vllm.bench import (
    CompletionChoice,
    CompletionChunk,
    ServerPicker,
    drive_vllm,
    extract_chunk_tokens,
    native_routes,
    parse_extra_args,
    plan_servers,
    result_name,
    server_command,
    server_environment,
)
from experiments.config import load_cluster, load_pair
from experiments.context import Context
from experiments.registry import PromptSource
from experiments.serving.bench import _name as serve_name  # pyright: ignore[reportPrivateUsage]
from kvrelay.cluster.router import Timeline


def test_routes_planning_commands_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mixed = load_cluster("disaggregated-1-3-h200")
    assert native_routes(mixed, None) == ["target", "source"]
    assert native_routes(mixed, ["target"]) == ["target"]
    with pytest.raises(SystemExit, match="cannot benchmark transfer routes"):
        native_routes(mixed, ["transfer"])
    with pytest.raises(SystemExit, match="no routes"):
        native_routes(mixed, ["missing"])

    ctx = Context(load_pair("qwen3-1.7b-32b"))
    four = load_cluster("target-only-4-h200")
    indep = plan_servers(ctx, four, ["target"])
    assert [
        (s.server_id, s.gpus, s.dp_size, s.expert_parallel, s.gpu_memory_utilization) for s in indep
    ] == [(f"target-{i}", (i,), 1, False, 0.95) for i in range(4)]
    assert len({s.port for s in indep}) == 4
    ep_pool = plan_servers(ctx, four, ["target"], expert_parallel=True)
    assert len(ep_pool) == 1
    assert (
        ep_pool[0].gpus,
        ep_pool[0].dp_size,
        ep_pool[0].expert_parallel,
    ) == ((0, 1, 2, 3), 4, True)
    assert [(s.server_id, s.gpus) for s in plan_servers(ctx, mixed, ["target", "source"])] == [
        ("source-0", (0,)),
        ("target-0", (1,)),
        ("target-1", (2,)),
        ("target-2", (3,)),
    ]
    assert [(s.server_id, s.gpus) for s in plan_servers(ctx, mixed, ["target"])] == [
        ("target-0", (0,)),
        ("target-1", (1,)),
        ("target-2", (2,)),
    ]

    single = plan_servers(ctx, four, ["target"], extra_args=parse_extra_args("--max-num-seqs 512"))[
        0
    ]
    cmd = server_command(single, "/ckpt/qwen", python="/usr/bin/python")
    assert cmd[:5] == ["/usr/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", "/ckpt/qwen"]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.95"
    assert "--data-parallel-size" not in cmd
    assert cmd[-2:] == ["--max-num-seqs", "512"]

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env = server_environment((0, 1, 2, 3))
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env

    args = Namespace(
        name=None,
        mix=None,
        rate=None,
        concurrency=64,
        data=PromptSource("corpus", "format-mix"),
        prompt_tokens=4096,
        replay=False,
        requests=256,
        new_tokens=128,
        suffix_tokens=1,
        repeat_prompts=False,
        seed=0,
        ep=False,
        mtp_tokens=None,
    )
    assert result_name(four, ["target"], args) == serve_name(ctx, four, ["target"], args)
    assert extract_chunk_tokens(
        CompletionChunk([CompletionChoice(text="ab", token_ids=[10, 11])])
    ) == [10, 11]
    assert extract_chunk_tokens(CompletionChunk([CompletionChoice(text="x")])) == [0]
    assert extract_chunk_tokens(CompletionChunk([CompletionChoice(text="")])) == []
    assert extract_chunk_tokens(CompletionChunk([])) == []


def test_bench_vllm_imports_without_resin() -> None:
    code = (
        "import sys; from importlib.abc import MetaPathFinder\n"
        "class B(MetaPathFinder):\n"
        "  def find_spec(self, n, p, t=None):\n"
        "    if n == 'resin' or n.startswith('resin.'): raise ModuleNotFoundError(n)\n"
        "sys.meta_path.insert(0, B())\n"
        "import experiments.__main__, experiments.baselines.vllm.bench\n"
        "assert 'resin' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_server_picker_and_drive_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = Context(load_pair("qwen3-1.7b-32b"))
    four = load_cluster("target-only-4-h200")
    servers = plan_servers(ctx, four, ["target"])
    picker = ServerPicker({"target": servers})
    s0 = picker.acquire("target", 100)
    s1 = picker.acquire("target", 100)
    assert s0.server_id != s1.server_id
    picker.release(s0, 100)
    picker.release(s1, 100)

    seen: list[tuple[str, str, int, str]] = []

    async def fake_stream(
        _http: Any,
        server: Any,
        route: str,
        prompt: list[int],
        new_tokens: int,
        cache_salt: str = "",
    ) -> Timeline:
        seen.append((server.server_id, route, len(prompt), cache_salt))
        await asyncio.sleep(0)
        return Timeline(
            route,
            len(prompt),
            sent=0.0,
            workers=(server.server_id,),
            token_times=[0.01] * new_tokens,
            done=0.02,
        )

    monkeypatch.setattr("experiments.baselines.vllm.bench.stream_completion", fake_stream)
    timelines = asyncio.run(
        drive_vllm(
            {"target": servers[:2]},
            four,
            [("target", [1, 2, 3]), ("target", [4, 5, 6, 7])],
            new_tokens=2,
            rate=None,
            concurrency=2,
            session=object(),  # type: ignore[arg-type]
            salt_prefix="run",
            fillers=[("target", [9, 9])],
        )
    )
    assert len(timelines) == 2
    assert all(len(tl.token_times) == 2 for tl in timelines)
    assert {entry[0] for entry in seen} == {"target-0", "target-1"}
