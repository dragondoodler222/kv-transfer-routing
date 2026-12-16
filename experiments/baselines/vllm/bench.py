# Serving benchmark baseline against unmodified `vllm serve` processes on a single-node cluster.
# Reuses SteadyOrder and summarize() from serving/bench.py so latency/throughput metrics match 1:1.

import asyncio
import importlib.metadata
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from argparse import Namespace
from collections.abc import Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any
from urllib.error import URLError
from urllib.request import urlopen

import msgspec

from experiments.config import RESULTS, ClusterConfig, Model, load_cluster
from experiments.context import Context
from experiments.registry import PromptSource
from experiments.serving.bench import (
    SteadyOrder,
    poisson_arrivals,
    prompt_sets,
    ramp_tokens,
    serialize_rows,
    steady_wall,
    summarize,
    warm_up_count,
    workload_tag,
)
from experiments.serving.cluster import ProcessGroup, on_node, worker_environment
from kvrelay.cluster.router import Timeline

if TYPE_CHECKING:
    import aiohttp

    from kvrelay.text import ModelText

HOST = "127.0.0.1"
VLLM_PORT = 8100
DP_RPC_PORT = 13345
STARTUP_TIMEOUT_SECONDS = 2400.0
DEFAULT_VLLM_MEMORY = 0.90


class CompletionChoice(msgspec.Struct):
    text: str = ""
    token_ids: list[int] | None = None


class CompletionChunk(msgspec.Struct):
    choices: list[CompletionChoice] = []


@dataclass(frozen=True, slots=True)
class VLLMServer:
    server_id: str
    pool_name: str
    model: Model
    gpus: tuple[int, ...]
    port: int
    dp_size: int
    expert_parallel: bool
    mtp_tokens: int
    context_length: int
    gpu_memory_utilization: float | None = None
    dp_rpc_port: int | None = None
    extra_args: tuple[str, ...] = ()

    @property
    def base_url(self) -> str:
        return f"http://{HOST}:{self.port}"


def native_routes(cluster: ClusterConfig, asked: Sequence[str] | None) -> list[str]:
    if asked:
        unknown = [name for name in asked if name not in cluster.routes]
        if unknown:
            raise SystemExit(f"{cluster.name} has no routes {unknown}: {', '.join(cluster.routes)}")
        transfers = [name for name in asked if cluster.routes[name].prefill is not None]
        if transfers:
            raise SystemExit(
                f"cannot benchmark transfer routes {transfers} on vllm; pass native routes only"
            )
        return list(asked)
    chosen = [name for name, route in cluster.routes.items() if route.prefill is None]
    if not chosen:
        raise SystemExit(f"{cluster.name} has no native routes to benchmark on vllm")
    return chosen


# Non-EP pools run 1-GPU servers (avoiding vLLM DP lockstep); EP pools run one DP+EP server.
def plan_servers(
    context: Context,
    cluster: ClusterConfig,
    routes: Sequence[str],
    *,
    expert_parallel: bool = False,
    mtp_tokens: int | None = None,
    extra_args: Sequence[str] = (),
) -> list[VLLMServer]:
    used_pools = {cluster.routes[route].decode for route in routes}
    servers: list[VLLMServer] = []
    gpu, port, rpc_port = 0, VLLM_PORT, DP_RPC_PORT
    extra = tuple(extra_args)
    for pool_name, pool in cluster.pools.items():
        if pool_name not in used_pools:
            continue
        gpus = tuple(range(gpu, gpu + pool.gpus))
        gpu += pool.gpus
        if pool.model == "both":
            raise SystemExit(f"{pool_name}: vllm serves one model per pool, not model = 'both'")
        model = context.pair.source if pool.model == "source" else context.pair.target
        external = model.external_source
        if external is not None:
            if pool.gpus % external.gpus != 0:
                raise SystemExit(
                    f"{pool_name}: {model.external} requires a multiple of {external.gpus} GPUs"
                )
            use_ep = True
            mtp = external.vllm_mtp_tokens if mtp_tokens is None else mtp_tokens
            context_length, memory = external.context_length, None
        else:
            use_ep = expert_parallel
            mtp = 0 if mtp_tokens is None else mtp_tokens
            context_length = context.pair.runners.context_length
            memory = max(DEFAULT_VLLM_MEMORY, context.pair.runners.memory)

        groups = [gpus] if use_ep else [(device,) for device in gpus]
        for index, group in enumerate(groups):
            servers.append(
                VLLMServer(
                    f"{pool_name}-{index}",
                    pool_name,
                    model,
                    group,
                    port,
                    len(group) if use_ep else 1,
                    use_ep,
                    mtp,
                    context_length,
                    memory,
                    rpc_port if use_ep else None,
                    extra,
                )
            )
            port += 1
            if use_ep:
                rpc_port += 1
    return servers


def checkpoint_path(context: Context, model: Model) -> str:
    external = model.external_source
    if external is not None and (env_path := os.environ.get(external.checkpoint_env)):
        mounted = Path(env_path)
        if mounted.name != model.revision:
            raise SystemExit(
                f"{external.checkpoint_env}={env_path} does not match revision {model.revision}"
            )
        if not mounted.is_dir():
            raise SystemExit(f"{external.checkpoint_env}={env_path} does not exist")
        return str(mounted)
    return str(context.path(model))


def server_command(server: VLLMServer, checkpoint: str, python: str = sys.executable) -> list[str]:
    command = [
        python,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        checkpoint,
        "--served-model-name",
        server.model.name,
        "--host",
        HOST,
        "--port",
        str(server.port),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(server.context_length),
        "--disable-log-requests",
        "--disable-uvicorn-access-log",
    ]
    if server.gpu_memory_utilization is not None:
        command += ["--gpu-memory-utilization", str(server.gpu_memory_utilization)]
    if server.dp_size > 1:
        rpc_port = DP_RPC_PORT if server.dp_rpc_port is None else server.dp_rpc_port
        command += [
            "--data-parallel-size",
            str(server.dp_size),
            "--data-parallel-address",
            HOST,
            "--data-parallel-rpc-port",
            str(rpc_port),
            "--api-server-count",
            str(server.dp_size),
        ]
    if server.expert_parallel:
        command.append("--enable-expert-parallel")
    external = server.model.external_source
    if external is not None:
        command += external.vllm_args
    if server.mtp_tokens > 0:
        method = external.vllm_draft if external is not None else "mtp"
        spec = json.dumps({"method": method, "num_speculative_tokens": server.mtp_tokens})
        command += ["--speculative-config", spec]
    command.extend(server.extra_args)
    return command


# Drop PYTORCH_CUDA_ALLOC_CONF: expandable segments conflict with vLLM's CuMemAllocator.
def server_environment(gpus: Sequence[int]) -> dict[str, str]:
    env = worker_environment(gpus)
    env.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", str(int(STARTUP_TIMEOUT_SECONDS)))
    return env


def _is_healthy(url: str) -> bool:
    try:
        with urlopen(f"{url}/health", timeout=2) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def wait_until_ready(
    servers: Sequence[VLLMServer],
    group: ProcessGroup,
    timeout: float = STARTUP_TIMEOUT_SECONDS,
) -> None:
    deadline = time.monotonic() + timeout
    labels = [f"vllm server {s.server_id}" for s in servers]
    pending = {server.server_id: server for server in servers}
    while pending:
        group.check_alive(labels)
        for server_id in list(pending):
            if _is_healthy(pending[server_id].base_url):
                print(f"{server_id}: ready on {pending[server_id].base_url}", flush=True)
                del pending[server_id]
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"vllm servers {sorted(pending)} did not become healthy within {timeout:.0f}s"
            )
        time.sleep(1.0)


class VLLMCluster:
    def __init__(self, context: Context, servers: Sequence[VLLMServer]) -> None:
        self.servers_by_pool: dict[str, list[VLLMServer]] = {}
        for server in servers:
            self.servers_by_pool.setdefault(server.pool_name, []).append(server)
        self._ordered = list(servers)
        self._labels = [f"vllm server {s.server_id}" for s in self._ordered]
        self._group = ProcessGroup()
        self._serving = False
        try:
            for server in self._ordered:
                cmd = server_command(server, checkpoint_path(context, server.model))
                print(
                    f"starting {server.server_id} on GPUs {list(server.gpus)}: {' '.join(cmd)}",
                    flush=True,
                )
                self._group.add(
                    subprocess.Popen(cmd, env=server_environment(server.gpus), process_group=0)
                )
        except BaseException:
            self._group.shutdown()
            raise

    def check_alive(self) -> None:
        self._group.check_alive(self._labels)

    def __enter__(self) -> "VLLMCluster":
        try:
            wait_until_ready(self._ordered, self._group)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        self._serving = True
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None = None,
        error: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        def terminate() -> None:
            for process in self._group.processes:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGTERM)

        self._group.shutdown(terminate if kind is None and self._serving else None)


def extract_chunk_tokens(chunk: CompletionChunk) -> list[int]:
    if not chunk.choices:
        return []
    choice = chunk.choices[0]
    if choice.token_ids:
        return list(choice.token_ids)
    return [0] if choice.text else []


async def stream_completion(
    session: "aiohttp.ClientSession",
    server: VLLMServer,
    route: str,
    prompt: list[int],
    new_tokens: int,
    cache_salt: str | None = None,
) -> Timeline:
    timeline = Timeline(route, len(prompt), time.perf_counter(), (server.server_id,))
    body: dict[str, Any] = {
        "model": server.model.name,
        "prompt": prompt,
        "max_tokens": new_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
    }
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    try:
        async with session.post(f"{server.base_url}/v1/completions", json=body) as resp:
            if resp.status != 200:
                timeline.error = f"HTTP {resp.status}: {(await resp.text()).strip()}"
                timeline.done = time.perf_counter()
                return timeline
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                tokens = extract_chunk_tokens(msgspec.json.decode(data, type=CompletionChunk))
                if tokens:
                    now = time.perf_counter()
                    timeline.tokens.extend(tokens)
                    timeline.token_times.extend([now] * len(tokens))
        done = time.perf_counter()
        timeline.done = max(done, timeline.token_times[-1]) if timeline.token_times else done
    except Exception as error:
        timeline.error = str(error)
        timeline.done = time.perf_counter()
    return timeline


class ServerPicker:
    def __init__(self, servers_by_pool: dict[str, list[VLLMServer]]) -> None:
        self._servers = servers_by_pool
        self._load = {s.server_id: 0 for pool in servers_by_pool.values() for s in pool}
        self._tokens = dict.fromkeys(self._load, 0)
        self._cursors: dict[str, int] = {}

    def acquire(self, pool: str, prompt_tokens: int) -> VLLMServer:
        servers = self._servers[pool]
        turn = self._cursors.get(pool, 0)
        self._cursors[pool] = turn + 1
        chosen = servers[
            min(
                range(len(servers)),
                key=lambda i: (
                    self._load[servers[i].server_id],
                    self._tokens[servers[i].server_id],
                    (i - turn) % len(servers),
                ),
            )
        ]
        self._load[chosen.server_id] += 1
        self._tokens[chosen.server_id] += prompt_tokens
        return chosen

    def release(self, server: VLLMServer, prompt_tokens: int) -> None:
        self._load[server.server_id] -= 1
        self._tokens[server.server_id] -= prompt_tokens


@asynccontextmanager
async def _http_session(existing: "aiohttp.ClientSession | None"):
    if existing is not None:
        yield existing
        return
    import aiohttp

    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None),
        trust_env=False,
    ) as owned:
        yield owned


async def drive_vllm(
    servers_by_pool: dict[str, list[VLLMServer]],
    cluster: ClusterConfig,
    requests: Sequence[tuple[str, list[int]]],
    new_tokens: int,
    rate: float | None,
    concurrency: int | None,
    seed: int = 0,
    session: "aiohttp.ClientSession | None" = None,
    salt_prefix: str | None = None,
    fillers: Sequence[tuple[str, list[int]]] | None = None,
) -> list[Timeline]:
    if not requests:
        return []
    results: list[Timeline | None] = [None] * len(requests)
    picker = ServerPicker(servers_by_pool)

    async def send(
        http: "aiohttp.ClientSession", route: str, prompt: list[int], tokens: int, salt: str
    ) -> Timeline:
        server = picker.acquire(cluster.routes[route].decode, len(prompt))
        try:
            return await stream_completion(http, server, route, prompt, tokens, cache_salt=salt)
        finally:
            picker.release(server, len(prompt))

    async with _http_session(session) as http:
        if fillers is not None:
            if not fillers:
                raise ValueError("steady-state driving needs filler requests")
            assert concurrency is not None
            ramp = [
                (
                    *fillers[i % len(fillers)],
                    ramp_tokens(i, new_tokens, concurrency),
                    f"{fillers[i % len(fillers)][0]}-ramp-{i}",
                )
                for i in range(concurrency)
            ]
            timed = [(r, p, new_tokens, f"{r}-{i}") for i, (r, p) in enumerate(requests)]

            def next_filler(index: int) -> tuple[str, list[int], int, str]:
                r, p = fillers[index % len(fillers)]
                return r, p, new_tokens, f"{r}-fill-{index}"

            order = SteadyOrder(ramp, timed, next_filler)

            async def worker() -> None:
                while (item := order.next()) is not None:
                    req, index = item
                    timeline = await send(http, *req)
                    if index is not None:
                        results[index] = timeline
                        order.count_finished()

            await asyncio.gather(*(worker() for _ in range(concurrency)))
        else:
            semaphore = asyncio.Semaphore(concurrency) if concurrency is not None else None
            arrivals = poisson_arrivals(len(requests), rate, seed) if rate is not None else []
            start = time.perf_counter()

            async def execute_one(index: int, route: str, prompt: list[int]) -> None:
                try:
                    results[index] = await send(
                        http, route, prompt, new_tokens, f"{salt_prefix or route}-{index}"
                    )
                finally:
                    if semaphore is not None:
                        semaphore.release()

            tasks: list[asyncio.Task[None]] = []
            for index, (route, prompt) in enumerate(requests):
                if (
                    rate is not None
                    and (delay := arrivals[index] - (time.perf_counter() - start)) > 0
                ):
                    await asyncio.sleep(delay)
                if semaphore is not None:
                    await semaphore.acquire()
                tasks.append(asyncio.create_task(execute_one(index, route, prompt)))
            await asyncio.gather(*tasks)
    return [tl for tl in results if tl is not None]


def vllm_version() -> str:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# Load external tokenizers from the mounted checkpoint when present to avoid HF Hub auth.
def _model_text(context: Context, model: Model) -> "ModelText":
    external = model.external_source
    if (
        external is not None
        and (env_path := os.environ.get(external.checkpoint_env))
        and Path(env_path).is_dir()
    ):
        from transformers import AutoTokenizer

        from kvrelay.text import ModelText

        tokenizer = AutoTokenizer.from_pretrained(env_path)
        eos = tokenizer.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else [int(x) for x in (eos or ())]
        return ModelText(tokenizer, eos_ids)
    return context.text(model)


def _route_prompts(
    source: "ModelText",
    target: "ModelText",
    cluster: ClusterConfig,
    route: str,
    target_prompts: Sequence[list[int]],
) -> list[list[int]]:
    if not source.tokens_match(target) and cluster.answering(route) == "source":
        from kvrelay.text import pair

        return [pair(source, target, ids).source for ids in target_prompts]
    return list(target_prompts)


def result_name(cluster: ClusterConfig, routes: Sequence[str], args: Namespace) -> str:
    if args.name:
        return str(args.name)
    parts = [cluster.name]
    if args.ep:
        parts.append("ep")
    if args.mtp_tokens is not None:
        parts.append(f"mtp{args.mtp_tokens}")
    parts.extend(["+".join(routes), workload_tag(args)])
    return "-".join(parts)


def parse_extra_args(raw: str | None) -> list[str]:
    return shlex.split(raw) if raw else []


def run(context: Context, args: Namespace) -> None:
    from experiments.data.corpora import corpus, data_identity

    cluster = load_cluster(args.cluster)
    routes = native_routes(cluster, args.routes)
    extra_args = parse_extra_args(args.vllm_args)
    servers = plan_servers(
        context,
        cluster,
        routes,
        expert_parallel=args.ep,
        mtp_tokens=args.mtp_tokens,
        extra_args=extra_args,
    )
    node = on_node(context, cluster)
    path = node.output(
        RESULTS, "bench-serve-vllm", node.models, result_name(cluster, routes, args), ".json"
    )
    data: PromptSource = args.data
    identity = node.identity(node.models, None) | {"backend": "vllm", "vllm": vllm_version()}
    identity["cluster"] = cluster.identity
    if any(s.dp_size > 1 for s in servers):
        identity["dp"] = ",".join(str(s.dp_size) for s in servers)
    if any(s.expert_parallel for s in servers):
        identity["ep"] = "true"
    if any(s.mtp_tokens > 0 for s in servers):
        identity["mtp"] = ",".join(str(s.mtp_tokens) for s in servers)
    if extra_args:
        identity["vllm_args"] = " ".join(extra_args)
    identity |= data_identity(corpus(data.name))
    node.check_result(path, identity)

    warm = warm_up_count(cluster)
    counts = [warm] * len(routes) + [args.requests] * len(routes)
    steady_c = args.concurrency if args.rate is None else None
    raw_prompts = prompt_sets(context, data.name, counts, args.prompt_tokens)
    source_text = _model_text(context, context.pair.source)
    target_text = _model_text(context, context.pair.target)
    timelines: dict[str, list[Timeline]] = {}
    walls: dict[str, float] = {}

    async def execute_benchmark(served: VLLMCluster) -> None:
        async with _http_session(None) as session:
            warm_by_route: dict[str, list[tuple[str, list[int]]]] = {}
            for route, ids in zip(routes, raw_prompts[: len(routes)], strict=True):
                warm_reqs = [
                    (route, p)
                    for p in _route_prompts(source_text, target_text, cluster, route, ids)
                ]
                warm_by_route[route] = warm_reqs
                done = await drive_vllm(
                    served.servers_by_pool,
                    cluster,
                    warm_reqs,
                    args.new_tokens,
                    None,
                    warm,
                    session=session,
                    salt_prefix=f"warm-{route}",
                )
                served.check_alive()
                failed = [
                    t.error or "no tokens returned" for t in done if t.error or not t.token_times
                ]
                if failed:
                    raise RuntimeError(f"vllm warm-up failed on {route}: {failed[0]}")
                print(f"{route}: warm", flush=True)
            for route, ids in zip(routes, raw_prompts[len(routes) :], strict=True):
                reqs = [
                    (route, p)
                    for p in _route_prompts(source_text, target_text, cluster, route, ids)
                ]
                print(f"{route}: timing {args.requests} requests", flush=True)
                started = time.perf_counter()
                if steady_c is not None:
                    timelines[route] = await drive_vllm(
                        served.servers_by_pool,
                        cluster,
                        reqs,
                        args.new_tokens,
                        None,
                        steady_c,
                        session=session,
                        fillers=warm_by_route[route],
                    )
                    walls[route] = steady_wall(
                        timelines[route], steady_c, time.perf_counter() - started
                    )
                else:
                    timelines[route] = await drive_vllm(
                        served.servers_by_pool,
                        cluster,
                        reqs,
                        args.new_tokens,
                        args.rate,
                        args.concurrency,
                        args.seed,
                        session=session,
                    )
                    walls[route] = time.perf_counter() - started
                served.check_alive()

    with VLLMCluster(context, servers) as served:
        asyncio.run(execute_benchmark(served))

    summary = summarize(timelines, walls, {r: cluster.route_gpus(r) for r in routes}, args)
    print(json.dumps(summary, indent=2), flush=True)
    saved = {
        "cluster": msgspec.to_builtins(cluster),
        "workload": vars(args) | {"data": str(data), "steady_state": steady_c is not None},
        "summary": summary,
        "requests": serialize_rows(timelines, routes),
        "workers": {
            s.server_id: {
                "pool": s.pool_name,
                "model": s.model.name,
                "gpus": list(s.gpus),
                "dp_size": s.dp_size,
                "expert_parallel": s.expert_parallel,
                "mtp_tokens": s.mtp_tokens,
                "context_length": s.context_length,
                "gpu_memory_utilization": s.gpu_memory_utilization,
            }
            for s in servers
        },
    }
    node.write_result(path, identity, saved)
    print(f"saved {path}")
