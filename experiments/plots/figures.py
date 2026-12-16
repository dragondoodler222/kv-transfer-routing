# Concrete figure specifications pointing to saved benchmark, handoff, serving, and vLLM results.

from dataclasses import dataclass

from experiments.baselines.vllm.plot import VLLMWorkloadsFigure, VLLMWorkloadSpec
from experiments.plots.benchmarks import BenchmarkFigure
from experiments.plots.handoff import HandoffFigure
from experiments.plots.serving import (
    ConcurrencyFigure,
    ConcurrencyPoint,
    ServeArm,
    ServingFigure,
    WorkloadSpec,
)

QWEN_KL_MAPPER = "ridge-d2-k8-lam0.01-stride4-tokens2M-kl-r16-d2-tokens10M-knorm"
_WORKLOAD_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("1k in\n128 out", 1024, 128),
    ("1k in\n512 out", 1024, 512),
    ("8k in\n128 out", 8192, 128),
    ("8k in\n512 out", 8192, 512),
)


@dataclass(frozen=True)
class ServeSuite:
    gpu: str
    transfer_prefix: str = ""

    def run(self, route_prefix: str, workload: str) -> str:
        return f"{route_prefix}-{workload}_{self.gpu}.json"

    def transfer(self, workload: str) -> str:
        return self.run(self.transfer_prefix, workload)


QWEN_SERVING = ServeSuite(gpu="h200", transfer_prefix=f"colocated-4-h200-transfer-{QWEN_KL_MAPPER}")
QWEN_DISAGG_SERVING = ServeSuite(
    gpu="h200", transfer_prefix=f"disaggregated-1-3-h200-transfer-{QWEN_KL_MAPPER}"
)

BENCHMARK_FIGURES: tuple[BenchmarkFigure, ...] = (
    BenchmarkFigure(
        name="benchmarks_qwen3-1.7b_qwen3-32b",
        title="Qwen3-1.7B → Qwen3-32B",
        source_label="Source (Qwen3-1.7B)",
        target_label="Target (Qwen3-32B)",
        source_dir="qwen3-1.7b/native_b200",
        target_dir="qwen3-32b/native_b200",
        transfer_dir=f"qwen3-1.7b_qwen3-32b/{QWEN_KL_MAPPER}_b200",
        handoff_dir=f"qwen3-1.7b_qwen3-32b/{QWEN_KL_MAPPER}-question_b200",
    ),
)

HANDOFF_FIGURES: tuple[HandoffFigure, ...] = (
    HandoffFigure(
        name="handoff_sizes_qwen3",
        title="Question-Handoff Recompute Size (Qwen3 Tokenizer)",
        handoff_dir=f"qwen3-1.7b_qwen3-32b/{QWEN_KL_MAPPER}-question_b200",
    ),
)

SERVING_FIGURES: tuple[ServingFigure, ...] = (
    ServingFigure(
        name="serving_workloads_qwen3-1.7b_qwen3-32b",
        title="Qwen3-1.7B → Qwen3-32B Serving by Workload (H200, Format-mix, c=64)",
        directory="qwen3-1.7b_qwen3-32b",
        labels={
            ServeArm.TARGET: "Target (4 GPUs)",
            ServeArm.TRANSFER_LIVE: "Transfer (colocated, 4 GPUs)",
            ServeArm.TRANSFER_DISAGG: "Transfer (1+3 P/D, 4 GPUs)",
        },
        stage_arm=ServeArm.TRANSFER_DISAGG,
        stage_title="(f) Transfer TTFT Breakdown (1+3 P/D)",
        divider_after=1,
        workloads=tuple(
            WorkloadSpec(
                label,
                {
                    ServeArm.TARGET: QWEN_SERVING.run(
                        "target-only-4-h200-target",
                        f"format-mix-tokens{tokens}-concurrency64-n256-out{out}",
                    ),
                    ServeArm.TRANSFER_LIVE: QWEN_SERVING.transfer(
                        f"format-mix-tokens{tokens}-concurrency64-n256-out{out}-suffix32"
                    ),
                    ServeArm.TRANSFER_DISAGG: QWEN_DISAGG_SERVING.transfer(
                        f"format-mix-tokens{tokens}-concurrency64-n256-out{out}-suffix32"
                    ),
                },
            )
            for label, tokens, out in _WORKLOAD_SHAPES
        ),
    ),
)

CONCURRENCY_FIGURES: tuple[ConcurrencyFigure, ...] = (
    ConcurrencyFigure(
        name="serving_concurrency_qwen3-1.7b_qwen3-32b",
        title="Qwen3-1.7B → Qwen3-32B Concurrency Scaling (H200, 4k in / 128 out)",
        directory="qwen3-1.7b_qwen3-32b",
        labels={
            ServeArm.TARGET: "Target (4 GPUs)",
            ServeArm.TRANSFER_LIVE: "Transfer (colocated, 4 GPUs)",
        },
        points=tuple(
            ConcurrencyPoint(
                c,
                {
                    ServeArm.TARGET: QWEN_SERVING.run(
                        "target-only-4-h200-target",
                        f"format-mix-tokens4096-concurrency{c}-n{n}-out128",
                    ),
                    ServeArm.TRANSFER_LIVE: QWEN_SERVING.transfer(
                        f"format-mix-tokens4096-concurrency{c}-n{n}-out128-suffix32"
                    ),
                },
            )
            for c, n in ((8, 128), (16, 128), (32, 128), (64, 256), (128, 512))
        ),
    ),
)


def _vllm_workloads(
    suite: ServeSuite, cluster: str, route: str, concurrency: int, requests: int
) -> tuple[VLLMWorkloadSpec, ...]:
    return tuple(
        VLLMWorkloadSpec(
            label=label,
            filename=suite.run(
                f"{cluster}-{route}",
                f"format-mix-tokens{tokens}-concurrency{concurrency}-n{requests}-out{out}",
            ),
        )
        for label, tokens, out in _WORKLOAD_SHAPES
    )


VLLM_WORKLOAD_FIGURES: tuple[VLLMWorkloadsFigure, ...] = (
    VLLMWorkloadsFigure(
        name="vllm_workloads_qwen3-32b",
        title="Qwen3-32B: Resin vs vLLM by Workload (4xH200, Format-mix, c=64)",
        directory="qwen3-1.7b_qwen3-32b",
        resin_label="Resin (DP=4)",
        vllm_label="vLLM (DP=4)",
        divider_after=1,
        workloads=_vllm_workloads(QWEN_SERVING, "target-only-4-h200", "target", 64, 256),
    ),
)
