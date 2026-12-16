# Modal entrypoints, container image definition, and volume lifecycle for experiments and serving.
# Modal evaluates this module locally before spawning remote containers, so heavy ML imports stay
# inside remote functions. Persistent volumes commit periodically and on container exit.

import json
import os
import queue
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import urlopen

import modal

from experiments.config import DEFAULT_GPU, load_cluster, load_pair
from experiments.provenance import code_is_dirty, git_commit

REPO = "/root/repo"
VENV_PYTHON = "/.uv/.venv/bin/python"
ARTIFACTS = "/cache/artifacts"
RESULTS = f"{REPO}/results"

type Volumes = dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount]


# Mount repo last so code edits don't rebuild base layers; include modal_app.py so
# the other apps can import it (Modal mounts only the active app file at /root).
def with_repo(base: modal.Image) -> modal.Image:
    return (
        base.env({"PYTHONPATH": f"{REPO}/src:{REPO}"})
        .add_local_file("pyproject.toml", f"{REPO}/pyproject.toml")
        .add_local_file("pytest.ini", f"{REPO}/pytest.ini")
        .add_local_file("modal_app.py", f"{REPO}/modal_app.py")
        .add_local_dir("src", f"{REPO}/src", ignore=["**/__pycache__"])
        .add_local_dir("experiments", f"{REPO}/experiments", ignore=["**/__pycache__"])
        .add_local_dir("configs", f"{REPO}/configs")
        .add_local_dir("tests", f"{REPO}/tests", ignore=["**/__pycache__"])
        .add_local_dir("verify", f"{REPO}/verify", ignore=["**/__pycache__"])
    )


# Devel CUDA image is required for FlashInfer/Quack runtime kernel compilation.
def kvrelay_environment(base: modal.Image) -> modal.Image:
    return with_repo(
        # uv_sync builds in /.uv, where the vendored Resin path source must live.
        base.add_local_dir(
            "external/resin",
            "/.uv/external/resin",
            copy=True,
            ignore=["target", ".git", "**/__pycache__"],
        )
        .uv_sync(extras=["cuda"], groups=["dev", "experiments"])
        # Precompiled FlashInfer kernels per arch (--no-deps preserves locked torch); avoids ~25 min
        # runtime MoE compilation and ninja rebuilds caused by Modal volume mtime rounding.
        .run_commands(
            f"{VENV_PYTHON} -m ensurepip",
            f"{VENV_PYTHON} -m pip install --no-deps --index-url https://flashinfer.ai/whl"
            " flashinfer-cubin==0.7.2.post1",
            f"{VENV_PYTHON} -m pip install --no-deps --index-url https://flashinfer.ai/whl/cu130"
            " flashinfer-jit-cache==0.7.2.post1+cu130"
            " flashinfer-jit-cache-sm90a==0.7.2.post1+cu130"
            " flashinfer-jit-cache-sm100a==0.7.2.post1+cu130"
            " flashinfer-jit-cache-sm103a==0.7.2.post1+cu130",
        )
        .env(
            {
                "HF_HOME": "/cache/hf",
                "CUDA_HOME": "/usr/local/cuda",
                "KVRELAY_ARTIFACTS": ARTIFACTS,
                "FLASHINFER_WORKSPACE_BASE": "/cache/compile",
                # Modal's sandbox hides network interfaces from UCX (kvrelay/cluster/transport.py).
                "KVRELAY_UCX_ERROR_HANDLING": "none",
            }
        )
    )


image = kvrelay_environment(
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    # libdw1t64 lets Nsight Systems convert recordings into reports.
    .apt_install("build-essential", "curl", "git", "libdw1t64")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"})
)

app = modal.App("kvrelay-experiment", image=image)
artifacts = modal.Volume.from_name("kvrelay-training-artifacts", create_if_missing=True, version=2)
base_volumes: Volumes = {
    "/cache/hf": modal.Volume.from_name("kvrelay-hf-cache", create_if_missing=True, version=2),
    ARTIFACTS: artifacts,
    RESULTS: modal.Volume.from_name(
        "kvrelay-experiment-results", create_if_missing=True, version=2
    ),
}
volumes: Volumes = {
    **base_volumes,
    "/cache/compile": modal.Volume.from_name(
        "kvrelay-compile-cache", create_if_missing=True, version=2
    ),
}


PORT = 8000
NODE_CPU, NODE_MEMORY = 64, 512 * 1024
CPU_ONLY_CPU, CPU_ONLY_MEMORY = 16, 128 * 1024
WAIT_RETRY_SECONDS = 6 * 60 * 60
# Modal may silently upgrade H100 to H200 without "!", and rejects "!" on other GPUs.
UPGRADABLE = {"H100"}
PERIODIC_COMMIT_SECONDS = 15 * 60
# Serializes periodic, initial-health, and final volume commits across threads.
_committing = threading.Lock()


# Skip read-only mounts (Modal allows client-side commit on them); commit all before raising.
def commit_volumes(volumes: Volumes) -> None:
    failed: Exception | None = None
    with _committing:
        for path, volume in volumes.items():
            if not isinstance(volume, modal.Volume):
                continue
            try:
                volume.commit()
            except Exception as error:
                print(f"committing the volume at {path} failed: {error!r}", flush=True)
                failed = failed or error
    if failed is not None:
        raise failed


def _background(body: Callable[[threading.Event], None]) -> Callable[[], None]:
    stopped = threading.Event()
    thread = threading.Thread(target=body, args=(stopped,), daemon=True)
    thread.start()

    def stop() -> None:
        stopped.set()
        thread.join()

    return stop


def commit_periodically(volumes: Volumes, seconds: float) -> Callable[[], None]:
    if not volumes:
        return lambda: None

    def commit_until_stopped(stopped: threading.Event) -> None:
        while not stopped.wait(seconds):
            try:
                commit_volumes(volumes)
            except Exception as error:
                print(
                    f"a periodic commit failed ({error!r}). The next one tries again.", flush=True
                )

    return _background(commit_until_stopped)


# Partition CuTe DSL and Triton caches by compute capability in case keys omit arch.
def compile_caches(root: str = "/cache/compile") -> dict[str, str]:
    if shutil.which("nvidia-smi") is None:
        return {}
    query = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    try:
        lines = subprocess.check_output(query, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"nvidia-smi failed ({error!r}). Kernels compile without a per-GPU cache.")
        return {}
    if not lines:
        return {}
    arch = lines[0].strip().replace(".", "")
    return {
        "CUTE_DSL_CACHE_DIR": f"{root}/sm{arch}/cute-dsl",
        "TRITON_CACHE_DIR": f"{root}/sm{arch}/triton",
    }


def execute(
    cmd: str,
    commit: str,
    volumes: Volumes = volumes,
    env: dict[str, str] | None = None,
    finished: Callable[[], None] | None = None,
) -> int:
    # Expandable segments prevent OOM fragmentation from varied KL batch shapes on B200.
    env = {
        **os.environ,
        "PATH": f"{Path(VENV_PYTHON).parent}:{os.environ['PATH']}",
        "KVRELAY_GIT_COMMIT": commit,
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        **compile_caches(),
        **(env or {}),
    }
    periodic: Volumes = {}
    for mount in (RESULTS, ARTIFACTS):
        if mount in volumes:
            periodic[mount] = volumes[mount]
    stop_commits = commit_periodically(periodic, PERIODIC_COMMIT_SECONDS)
    try:
        return subprocess.run(cmd, shell=True, cwd=REPO, env=env).returncode
    finally:
        stop_commits()
        if finished is not None:
            finished()
        commit_volumes(volumes)


# Hardware is set via with_options() because Modal cannot unset a decorator GPU.
@app.function(timeout=24 * 60 * 60, volumes=volumes)
def run(cmd: str, commit: str) -> int:
    return execute(cmd, commit)


def _benchmark_has_work(cmd: str) -> bool:
    from experiments.__main__ import context as load_context
    from experiments.__main__ import parse_command_line
    from experiments.benchmark import pending_tasks

    launched = parse_command_line(cmd)
    if launched is None or launched.name != "benchmark":
        return True
    # `--replace` checks the GPU device identity too, which only the GPU worker knows.
    if getattr(launched.args, "replace", False):
        return True
    loaded = load_context(launched.pair, launched.mapper, False)
    _, todo = pending_tasks(loaded, launched.args, device=False)
    return any(todo.values())


@app.function(
    timeout=24 * 60 * 60, volumes={ARTIFACTS: volumes[ARTIFACTS], RESULTS: volumes[RESULTS]}
)
def run_many(cmds: list[str], commit: str, options: dict[str, Any]) -> list[int]:
    if Path(REPO).is_dir():
        os.chdir(REPO)
    # Reload volumes on warm container reuse so pre-checks see recently committed fits/results.
    for mount in (ARTIFACTS, RESULTS):
        volume = volumes[mount]
        if isinstance(volume, modal.Volume):
            volume.reload()
    worker = run.with_options(**options)
    calls: list[tuple[int, str, modal.FunctionCall[int]]] = []
    statuses = [0] * len(cmds)
    for index, cmd in enumerate(cmds):
        try:
            needs_run = _benchmark_has_work(cmd)
        except (Exception, SystemExit) as error:
            print(f"`{cmd}` pre-check failed: {error}", flush=True)
            statuses[index] = 1
            continue
        if not needs_run:
            print(f"skipping `{cmd}`: already saved", flush=True)
            continue
        calls.append((index, cmd, worker.spawn(cmd, commit)))
    for index, cmd, call in calls:
        try:
            statuses[index] = outcome(call)
        except (Exception, SystemExit) as error:
            print(f"`{cmd}` crashed: {error!r}", flush=True)
            statuses[index] = 1
    return statuses


def healthy(url: str) -> bool:
    try:
        with urlopen(f"{url}/health", timeout=10):
            return True
    except OSError:
        return False


# Commit caches once /health passes (stopped servers may miss exit commits); join before final.
def serve_through_tunnel(
    cmd: str,
    commit: str,
    urls: modal.Queue,
    volumes: Volumes = volumes,
    env: dict[str, str] | None = None,
) -> int:
    def save_caches_once_healthy(stopped: threading.Event) -> None:
        while not stopped.is_set():
            if healthy(f"http://127.0.0.1:{PORT}"):
                try:
                    commit_volumes(volumes)
                except Exception as error:
                    print(f"initial cache commit failed ({error!r}).", flush=True)
                return
            stopped.wait(5)

    with modal.forward(PORT) as tunnel:
        urls.put(tunnel.url)
        stop_saver = _background(save_caches_once_healthy)
        return execute(cmd, commit, volumes, env, finished=stop_saver)


@app.function(timeout=12 * 60 * 60, volumes=volumes)
def serve_cluster(cmd: str, commit: str, urls: modal.Queue) -> int:
    return serve_through_tunnel(cmd, commit, urls)


def launch_commit(allow_dirty: bool) -> str:
    if code_is_dirty() and not allow_dirty:
        raise SystemExit("commit your changes first, or pass --allow-dirty")
    return git_commit()


def modal_gpu(gpu: str) -> str:
    if gpu.upper() in UPGRADABLE:
        return f"{gpu}!"
    return gpu


def node(cluster: str, routes: Sequence[str] | None = None) -> dict[str, Any]:
    config = load_cluster(cluster)
    used = config.used_pools(routes)
    gpus = sum(pool.gpus for name, pool in config.pools.items() if name in used)
    if gpus < 1:
        raise SystemExit(f"{cluster} has no GPU pools")
    cpu = min(NODE_CPU, 8 * gpus)
    memory = min(NODE_MEMORY, 64 * 1024 * gpus)
    return {"gpu": f"{modal_gpu(config.gpu)}:{gpus}", "cpu": cpu, "memory": memory}


def node_for_cmd(cluster: str, cmd: str) -> dict[str, Any]:
    from experiments.__main__ import NONE, parse_command_line
    from experiments.config import load_cluster
    from experiments.registry import asked_routes

    launched = parse_command_line(cmd)
    if launched is None:
        raise SystemExit(f"a cluster runs `python -m experiments ...`, not `{cmd}`")
    asked = asked_routes(launched.args)
    if asked is not None:
        routes: list[str] | None = list(asked)
    else:
        config = load_cluster(cluster)
        if launched.name == "bench-vllm":
            routes = [r for r, cfg in config.routes.items() if cfg.prefill is None]
        else:
            routes = [r for r in config.routes if launched.mapper != NONE or not config.maps(r)]
    return node(cluster, routes=routes)


def launch(
    function: modal.Function[..., int, int], cmd: str, options: dict[str, Any], allow_dirty: bool
) -> None:
    call = function.with_options(**options).spawn(cmd, launch_commit(allow_dirty))
    status = outcome(call)
    if status:
        raise SystemExit(f"`{cmd}` failed with status {status}. Its error is above.")


def fanout_cmds(cmd: str, tasks: str) -> list[str]:
    from experiments.__main__ import parse_command_line

    launched = parse_command_line(cmd)
    if launched is not None and getattr(launched.args, "tasks", None):
        raise SystemExit("pass TASKS=... instead of --tasks in ARGS")
    if "--tasks" in shlex.split(cmd):
        raise SystemExit("pass TASKS=... instead of --tasks in ARGS")
    if tasks == "all":
        from experiments.tasks import TASKS, hands_off

        handoff = bool(
            launched is not None and getattr(launched.args, "question_handoff", False)
        ) or ("--question-handoff" in shlex.split(cmd))
        chosen = [task.task for task in TASKS if not handoff or hands_off(task.task)]
    else:
        chosen = list(dict.fromkeys(part.strip() for part in tasks.split(",") if part.strip()))
    if not chosen:
        raise SystemExit("--tasks must name at least one task")
    return [f"{cmd} --tasks {task}" for task in chosen]


@app.local_entrypoint()
def main(
    cmd: str,
    pair: str = "",
    gpu: str = "",
    cluster: str = "",
    tasks: str = "",
    allow_dirty: bool = False,
) -> None:
    if cluster:
        options = node_for_cmd(cluster, cmd)
    elif gpu == "none":
        options = {"cpu": CPU_ONLY_CPU, "memory": CPU_ONLY_MEMORY}
    else:
        if pair:
            wanted = load_pair(pair).gpu
            if gpu and gpu != wanted:
                raise SystemExit(f"{pair} runs on a {wanted}; drop --gpu or change the pair")
            gpu = wanted
        if not gpu:
            gpu = DEFAULT_GPU
        options = {"gpu": modal_gpu(gpu)}
    if not tasks:
        launch(run, cmd, options, allow_dirty)
        return
    cmds = fanout_cmds(cmd, tasks)
    if len(cmds) == 1:
        launch(run, cmds[0], options, allow_dirty)
        return
    statuses = outcome(run_many.spawn(cmds, launch_commit(allow_dirty), options))
    failed = [(c, s) for c, s in zip(cmds, statuses, strict=True) if s]
    if failed:
        lines = "\n".join(f"  status {s}: `{c}`" for c, s in failed)
        raise SystemExit(f"{len(failed)} of {len(cmds)} tasks failed:\n{lines}")


# Spawned detached runs survive client disconnect; retry transient errors while polling.
# Only builtin TimeoutError means still running; Modal's own timeout errors are final.
def outcome[T](call: modal.FunctionCall[T]) -> T:
    lost: float | None = None
    while True:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            lost = None
        except (OSError, modal.exception.ConnectionError, modal.exception.AuthError) as error:
            if lost is None:
                lost = time.monotonic()
            if time.monotonic() - lost > WAIT_RETRY_SECONDS:
                message = f"lost the run ({error!r}). It goes on: see `modal app logs`."
                raise SystemExit(message) from error
            time.sleep(30)


def wait_for[T](call: modal.FunctionCall[int], ready: Callable[[], T | None]) -> T:
    while True:
        value = ready()
        if value is not None:
            return value
        try:
            status = call.get(timeout=5)
        except TimeoutError:
            continue
        raise SystemExit(
            f"The server stopped with status {status} before it was ready. Its error is above."
        )


def tunnel_url(urls: modal.Queue) -> str | None:
    try:
        return urls.get(timeout=10)
    except queue.Empty:
        return None


def serve_until_stopped(
    function: modal.Function[..., int, int], cmd: str, cluster: str, allow_dirty: bool
) -> None:
    # Lazy import: query_cli.py isn't mounted in Modal containers.
    from query_cli import SERVER_FILE

    name = f"`{cmd}` on {cluster}"
    token = secrets.token_urlsafe(16)
    cmd += f" --host 0.0.0.0 --port {PORT} --token {token}"
    commit = launch_commit(allow_dirty)
    with modal.Queue.ephemeral() as urls:
        options = node_for_cmd(cluster, cmd)
        call = function.with_options(**options).spawn(cmd, commit, urls)
        url = wait_for(call, lambda: tunnel_url(urls))
    wait_for(call, lambda: True if healthy(url) else None)
    server = json.dumps({"name": name, "url": url, "token": token})
    SERVER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(SERVER_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(server)
    print(f"\n{name} is ready at {url}. Ask it questions with `python query_cli.py`.\n")
    try:
        status = outcome(call)
        if status:
            raise SystemExit(f"The server stopped with status {status}. Its error is above.")
    finally:
        # Unlink only if a newer server hasn't overwritten SERVER_FILE.
        if SERVER_FILE.exists() and SERVER_FILE.read_text() == server:
            SERVER_FILE.unlink()


@app.local_entrypoint()
def serve(cmd: str, cluster: str, allow_dirty: bool = False) -> None:
    serve_until_stopped(serve_cluster, cmd, cluster, allow_dirty)
