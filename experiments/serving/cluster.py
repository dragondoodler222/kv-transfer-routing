# Launches a cluster on this node (Router in-process, workers as subprocesses on 127.0.0.1).
# Each worker leads its own process group so shutdown can cleanly SIGKILL the entire replica tree.

import dataclasses
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from pathlib import Path
from types import FrameType, TracebackType
from typing import TYPE_CHECKING

import msgspec
from msgspec.structs import replace

from experiments.config import ClusterConfig, Model, load_cluster, route_handlers
from experiments.context import Context
from experiments.external import WorkerLaunch
from kvrelay.cluster.pool import dense_export_bytes
from kvrelay.cluster.router import RoutePlan, Router
from kvrelay.cluster.settings import (
    IDENTITY_MAPPER,
    RENDEZVOUS_PORT,
    DenseSettings,
    WorkerConfig,
)
from kvrelay.routes import Route

if TYPE_CHECKING:
    from kvrelay.models import ModelShape

HOST = "127.0.0.1"
ROUTER_PORT = 7000
WORKER_PORT = 7100
DENSE_WORKER = "kvrelay.cluster.dense"
# Pool holds at least POOL_TOKENS (4 chunks) or MIN_POOL_BYTES so compact external captures
# (e.g. compressed external KV at ~720 B/tok) can hold many long-context exports in flight.
POOL_TOKENS = 32768
MIN_POOL_BYTES = 256 * 1024**2
GRACE_SECONDS = 5.0
# Bound SIGKILL reap time so a worker wedged in the GPU driver doesn't hold the node alive.
REAP_SECONDS = 30.0


type SignalHandler = Callable[[int, FrameType | None], object] | int | None


# Raised on SIGTERM (BaseException so `except Exception` skips it) to trigger worker cleanup.
class Terminated(BaseException):
    pass


def raise_terminated(signum: int, frame: FrameType | None) -> None:
    raise Terminated(signal.Signals(signum).name)


class ProcessGroup:
    def __init__(self) -> None:
        self.processes: list[subprocess.Popen[bytes]] = []
        self._stack = ExitStack()
        self._stack.enter_context(sigterm_raises())

    def on_close(self, callback: Callable[[], object]) -> None:
        self._stack.callback(callback)

    def add(self, process: subprocess.Popen[bytes]) -> None:
        self.processes.append(process)

    def check_alive(self, labels: Sequence[str] | None = None) -> None:
        for index, process in enumerate(self.processes):
            if (code := process.poll()) is not None:
                who = labels[index] if labels is not None else "a worker"
                raise RuntimeError(f"{who} exited with {code}; its log above says why")

    def shutdown(self, graceful: Callable[[], None] | None = None) -> None:
        try:
            if graceful is not None:
                graceful()
                wait_for_exits(self.processes, GRACE_SECONDS)
        finally:
            with signals_ignored():
                kill(self.processes)
                self._stack.close()


def plan_cluster(
    context: Context, name: str, asked: Sequence[str] | None
) -> tuple[ClusterConfig, list[str], dict[str, RoutePlan]]:
    cluster = load_cluster(name)
    routes = chosen_routes(context, cluster, asked)
    cluster.validate(context.pair, routes)
    validate_trained_routes(context, cluster, routes)
    return cluster, routes, plans(context, cluster, routes)


class RunningCluster:
    def __init__(
        self,
        context: Context,
        name: str,
        routes: Sequence[str] | None,
        replay_prompts: Path | None = None,
    ) -> None:
        self.cluster, self.routes, chosen = plan_cluster(context, name, routes)
        self.context = on_node(context, self.cluster)
        self._serving = False
        self._group = ProcessGroup()
        try:
            self.router = Router(f"tcp://*:{ROUTER_PORT}", chosen)
            self._group.on_close(self.router.close)
            processes, self._workers = start(context, self.cluster, chosen, replay_prompts)
            self._group.processes.extend(processes)
        except BaseException:
            self._group.shutdown()
            raise

    def __enter__(self) -> "RunningCluster":
        try:
            self.router.start(self._workers, check=self._group.check_alive)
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
        self._group.shutdown(self.router.shutdown if kind is None and self._serving else None)


# Cluster-node context (pair with cluster GPU); touching .device validates the node's GPU.
def on_node(context: Context, cluster: ClusterConfig) -> Context:
    node = Context(replace(context.pair, gpu=cluster.gpu), context.mapper_name, context.replace)
    _ = node.device
    return node


def chosen_routes(
    context: Context, cluster: ClusterConfig, routes: Sequence[str] | None
) -> list[str]:
    if routes:
        return list(routes)
    chosen = [
        name for name in cluster.routes if context.mapper_name is not None or not cluster.maps(name)
    ]
    if not chosen:
        raise SystemExit(f"{cluster.name} has no routes this run can serve")
    return chosen


def model(context: Context, which: str) -> Model:
    return context.pair.source if which == "source" else context.pair.target


def shape(context: Context, which: str) -> "ModelShape":
    return context.shape(model(context, which))


def validate_trained_routes(
    context: Context, cluster: ClusterConfig, routes: Sequence[str]
) -> None:
    if (
        context.mapper_name is None
        or context.pair.source.external_source is not None
        or not any(cluster.maps(route) for route in routes)
    ):
        return
    for role in context.recipe.trained_roles:
        # A trained source runs where transfers prefill (or decode if colocated); a trained target
        # runs where transfers decode.
        trained_pools: set[str] = set()
        for name in routes:
            if cluster.maps(name):
                route = cluster.routes[name]
                pool = (route.prefill or route.decode) if role == Route.SOURCE else route.decode
                trained_pools.add(pool)
        for name in routes:
            if cluster.maps(name):
                continue
            route = cluster.routes[name]
            relay_role = cluster.relay_route(name)
            if role == Route.SOURCE:
                if relay_role == Route.SOURCE and route.decode in trained_pools:
                    raise ValueError(
                        f"route {name!r} shares pool {route.decode!r} with a trained-{role}"
                        f" transfer; serve native {role} and trained transfer apart"
                    )
            elif relay_role != Route.SOURCE and (
                route.decode in trained_pools or route.prefill in trained_pools
            ):
                shared = route.decode if route.decode in trained_pools else route.prefill
                raise ValueError(
                    f"route {name!r} shares pool {shared!r} with a trained-{role} transfer; "
                    f"serve unmapped target routes and trained transfer apart"
                )


def plans(context: Context, cluster: ClusterConfig, routes: Sequence[str]) -> dict[str, RoutePlan]:
    result: dict[str, RoutePlan] = {}
    for name in routes:
        route = cluster.routes[name]
        mapper, prefill = None, None
        if route.prefill is not None:
            if cluster.maps(name):
                if context.pair.source.external_source is not None:
                    if context.mapper_name is None:
                        raise ValueError("a transfer route needs a mapper, not none")
                    mapper = context.mapper_name
                else:
                    mapper = context.recipe.name
            else:
                mapper = IDENTITY_MAPPER
            prefill = None if route.prefill == route.decode else route.prefill
        plan = RoutePlan(
            route.decode, cluster.relay_route(name), mapper, prefill, cluster.maps(name)
        )
        if route.handler is not None:
            build = route_handlers()[route.handler]
            try:
                handler = build(route.options, plan, context)
            except ValueError as error:
                raise ValueError(f"routes.{name}: {error}") from None
            plan = dataclasses.replace(plan, handler=handler)
        result[name] = plan
    return result


# Build all worker settings before spawning any so validation failures leave no processes behind.
def start(
    context: Context,
    cluster: ClusterConfig,
    chosen: Mapping[str, RoutePlan],
    replay_prompts: Path | None = None,
) -> tuple[list[subprocess.Popen[bytes]], int]:
    used: set[str] = set()
    for plan in chosen.values():
        used.add(plan.decode)
        if plan.prefill is not None:
            used.add(plan.prefill)
    router = f"tcp://{HOST}:{ROUTER_PORT}"
    launches: list[WorkerLaunch] = []
    source_external = context.pair.source.external_source
    gpu, port, rendezvous = 0, WORKER_PORT, RENDEZVOUS_PORT
    for name, pool in cluster.pools.items():
        if name not in used:
            continue
        external = source_external if pool.model == "source" else None
        size = pool_bytes(context, cluster, chosen, name)
        if pool.replay:
            if external is None:
                raise ValueError(f"replay pool {name!r} requires an external source")
            if replay_prompts is None:
                raise ValueError(f"replay pool {name!r} needs a stored prompts file")
            gpus: list[int] = []
            # One CPU worker replaces the external pool while keeping a full replica's pool budget.
            worker_count = 1
            worker_size = size * external.gpus
        else:
            gpus = list(range(gpu, gpu + pool.gpus))
            gpu += pool.gpus
            worker_count = pool.gpus
            worker_size = size
        ports = range(port, port + worker_count)
        worker_configs = [
            WorkerConfig(
                f"{name}-{i}", name, router, f"tcp://*:{p}", f"tcp://{HOST}:{p}", worker_size
            )
            for i, p in enumerate(ports)
        ]
        port += worker_count
        if external is not None:
            added = external.launches(
                worker_configs, gpus, rendezvous, replay_prompts if pool.replay else None
            )
            if not pool.replay:
                rendezvous += len(added)
            launches += added
        else:
            receives_external = source_external is not None and any(
                plan.decode == name
                and plan.prefill is not None
                and cluster.mapping(route)[0] == "source"
                for route, plan in chosen.items()
            )
            module = (
                source_external.target_worker
                if receives_external and source_external is not None
                else DENSE_WORKER
            )
            base = dense_settings(context, cluster, chosen, name, worker_configs[0])
            for worker_config, device in zip(worker_configs, gpus, strict=True):
                settings = replace(base, worker=worker_config)
                launches.append(WorkerLaunch(module, settings, [device], sys.executable))
    workers = 0
    processes: list[subprocess.Popen[bytes]] = []
    try:
        for launch in launches:
            workers += max(len(launch.gpus), 1)
            processes.append(
                spawn_worker(launch.module, launch.settings, launch.gpus, launch.python)
            )
    except BaseException:
        kill(processes)
        raise
    return processes, workers


def wait_for_exits(processes: Sequence[subprocess.Popen[bytes]], seconds: float) -> None:
    deadline = time.monotonic() + seconds
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return


# SIGKILL each worker's process group (including exited parents' multi-rank children).
# Ignore ProcessLookupError/PermissionError on empty or reused pgids; bound wait to REAP_SECONDS.
def kill(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    for process in processes:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    deadline = time.monotonic() + REAP_SECONDS
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            print(f"worker {process.pid} is still alive after SIGKILL", file=sys.stderr, flush=True)


@contextmanager
def _signal_handlers(handlers: Mapping[int, SignalHandler]) -> Generator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {number: signal.signal(number, handler) for number, handler in handlers.items()}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def sigterm_raises() -> AbstractContextManager[None]:
    return _signal_handlers({signal.SIGTERM: raise_terminated})


def signals_ignored() -> AbstractContextManager[None]:
    return _signal_handlers({signal.SIGINT: signal.SIG_IGN, signal.SIGTERM: signal.SIG_IGN})


# Transfer pool budget per worker; 0 for pools not involved in remote transfers to save KV cache.
# Uses aligned export layout so the longest export fits.
def pool_bytes(
    context: Context, cluster: ClusterConfig, chosen: Mapping[str, RoutePlan], pool: str
) -> int:
    largest = 0
    for name, plan in chosen.items():
        if plan.prefill is None or pool not in (plan.prefill, plan.decode):
            continue
        exporter = cluster.mapping(name)[0]
        external = model(context, exporter).external_source
        longest = (
            external.context_length if external is not None else context.pair.runners.context_length
        )
        largest = max(largest, _export_layout_bytes(context, exporter, max(POOL_TOKENS, longest)))
    return max(MIN_POOL_BYTES, largest) if largest else 0


def _export_layout_bytes(context: Context, exporter: str, tokens: int) -> int:
    external = model(context, exporter).external_source
    if external is not None:
        return external.export_layout_bytes(tokens)
    return dense_export_bytes(shape(context, exporter).kv_bytes_per_token, tokens)


def dense_settings(
    context: Context,
    cluster: ClusterConfig,
    chosen: Mapping[str, RoutePlan],
    pool: str,
    worker: WorkerConfig,
) -> DenseSettings:
    roles = cluster.roles(pool)
    served: list[tuple[Route, Route]] = []
    for plan in chosen.values():
        if plan.decode == pool and plan.prefill is not None:
            served.append((Route.TARGET, Route.TRANSFER))
        elif plan.decode == pool:
            served += [(role, plan.relay_route) for role in (Route.SOURCE, Route.TARGET)]
        elif plan.prefill == pool:
            served.append((Route.SOURCE, Route.TRANSFER))
    served = [(role, route) for role, route in served if role in roles]
    mappers: dict[str, str] = {}
    mapped: list[ModelShape] = []
    for name, plan in chosen.items():
        if plan.decode != pool or plan.mapper is None:
            continue
        if plan.mapper == IDENTITY_MAPPER:
            mappers[plan.mapper] = IDENTITY_MAPPER
            mapped.append(shape(context, cluster.mapping(name)[0]))
            continue
        exporter = model(context, cluster.mapping(name)[0])
        if (external := exporter.external_source) is not None:
            mappers[plan.mapper] = str(external.saved_mapper(context))
            mapped.append(external.feature_shape())
            continue
        recipe = context.recipe
        # Validate mapper settings without device name since it was fit on the pair's GPU.
        mappers[plan.mapper] = str(recipe.saved(context, device=False))
        mapped.append(context.shapes[0])
    # WorkerTransport.pool is already allocated on CUDA before shared_runners reads mem_get_info(),
    # so we don't need to account for it here.
    from kvrelay.engine.dense.memory import budget

    sized = budget(served, context.pair.runners.context_length, mapped)
    trained: set[Route] = set()
    if context.mapper_name is not None and context.pair.source.external_source is None:
        for role in context.recipe.trained_roles:
            for plan in chosen.values():
                if plan.mapper in (None, IDENTITY_MAPPER):
                    continue
                prefills_here = plan.prefill == pool or (
                    plan.prefill is None and plan.decode == pool
                )
                if prefills_here if role == Route.SOURCE else plan.decode == pool:
                    trained.add(role)

    def checkpoint_for(role: Route) -> str:
        if role in trained and roles[role] == role:
            return str(context.recipe.model_path(context, role, device=False))
        return str(context.path(model(context, roles[role])))

    checkpoints = {role: checkpoint_for(role) for role in sized.shares}
    runners = context.pair.runners
    return DenseSettings(
        worker,
        checkpoints,
        sized.shares,
        memory=runners.memory,
        max_batch=runners.max_batch,
        context_length=runners.context_length,
        cuda_graphs=runners.cuda_graphs,
        mappers=mappers,
        reserves=sized.reserves,
        tokens=sized.tokens,
    )


# Drop PYTORCH_CUDA_ALLOC_CONF so PyTorch uses plain device allocations instead of expandable
# virtual segments, which NIXL cross-process transfers don't support.
def worker_environment(gpus: Sequence[int]) -> dict[str, str]:
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    environment.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    return environment


def spawn_worker(
    module: str, settings: msgspec.Struct, gpus: Sequence[int], python: str = sys.executable
) -> subprocess.Popen[bytes]:
    command = [python, "-m", module]
    return spawn_with_settings(command, settings, worker_environment(gpus))


# Pass worker settings via an inherited unnamed TemporaryFile at /dev/fd/<n>. This avoids
# polluting argv, avoids relying on os.memfd_create (unsupported on Modal), and lets the kernel
# reclaim the file automatically when the parent and child exit or crash.
def spawn_with_settings(
    command: Sequence[str], settings: msgspec.Struct, environment: Mapping[str, str]
) -> subprocess.Popen[bytes]:
    with tempfile.TemporaryFile() as file:
        file.write(msgspec.json.encode(settings))
        file.flush()
        file.seek(0)
        descriptor = file.fileno()
        return subprocess.Popen(
            [*command, f"/dev/fd/{descriptor}"],
            env=environment,
            process_group=0,
            pass_fds=[descriptor],
        )
