# Modal app for unmodified vLLM serving baselines on single-node clusters.
# Separate image from modal_app.py so vLLM's torch/transformers pins stay isolated from Resin.

import modal

from experiments.config import external_sources

# Modal's CLI puts the repo root, where `make` runs, on sys.path. In the container, PYTHONPATH does.
from modal_app import (
    ARTIFACTS,
    Volumes,
    base_volumes,
    compile_caches,
    execute,
    launch,
    node_for_cmd,
    with_repo,
)

VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"
VLLM_COMPILE = "/cache/vllm-compile"

# Install lightweight benchmark deps into the exact Python that imports vLLM (uv or pip).
_INSTALL_DEPS = (
    'which python >/dev/null 2>&1 || ln -s "$(which python3)" /usr/local/bin/python',
    'py="$(python -c "import sys; print(sys.executable)")"; '
    "if command -v uv >/dev/null 2>&1; then "
    'uv pip install --python "$py" --no-cache msgspec pyzmq datasets; '
    'else "$py" -m pip --version >/dev/null 2>&1 || "$py" -m ensurepip; '
    '"$py" -m pip install --no-cache-dir msgspec pyzmq datasets; fi',
    'python -c "import vllm, aiohttp, msgspec, zmq, datasets"',
)

image = with_repo(
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(*_INSTALL_DEPS)
    .env(
        {
            "HF_HOME": "/cache/hf",
            "KVRELAY_ARTIFACTS": ARTIFACTS,
            "VLLM_CACHE_ROOT": VLLM_COMPILE,
        }
    )
)

app = modal.App("kvrelay-vllm", image=image)
vllm_compile = modal.Volume.from_name(
    "kvrelay-vllm-compile-cache", create_if_missing=True, version=2
)
# Each external source's checkpoint, mounted read-only where its environment variable points.
checkpoints: Volumes = {}
checkpoint_paths: dict[str, str] = {}
for source in external_sources().values():
    checkpoints[source.checkpoint_mount] = modal.Volume.from_name(
        source.checkpoint_volume
    ).read_only()
    checkpoint_paths[source.checkpoint_env] = source.checkpoint

# Never commit the read-only checkpoint mounts.
vllm_writes: Volumes = {**base_volumes, VLLM_COMPILE: vllm_compile}
vllm_volumes: Volumes = {**vllm_writes, **checkpoints}


@app.function(timeout=12 * 60 * 60, volumes=vllm_volumes)
def run_cluster(cmd: str, commit: str) -> int:
    # Partition caches by compute capability inside VLLM_COMPILE so H200 and B300 runs don't clash.
    arch_caches = compile_caches(VLLM_COMPILE)
    triton_dir = arch_caches.get("TRITON_CACHE_DIR")
    arch_root = triton_dir.removesuffix("/triton") if triton_dir else VLLM_COMPILE
    env = {
        **checkpoint_paths,
        "VLLM_CACHE_ROOT": VLLM_COMPILE,
        "TORCHINDUCTOR_CACHE_DIR": f"{arch_root}/inductor",
        "TILELANG_CACHE_DIR": f"{arch_root}/tilelang",
        "DG_JIT_CACHE_DIR": f"{arch_root}/deep_gemm",
        "FLASHINFER_WORKSPACE_BASE": f"{arch_root}/flashinfer",
        **arch_caches,
    }
    return execute(cmd, commit, vllm_writes, env)


@app.local_entrypoint()
def main(cmd: str, cluster: str, allow_dirty: bool = False) -> None:
    launch(run_cluster, cmd, node_for_cmd(cluster, cmd), allow_dirty)
