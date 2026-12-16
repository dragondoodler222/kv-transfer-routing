import subprocess
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from einops import rearrange
from jaxtyping import Float, Int
from resin import RequestLease, SamplingParams
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    PretrainedConfig,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3MoeConfig,
)

from experiments.serving.cluster import DENSE_WORKER, spawn_worker
from kvrelay import models
from kvrelay.cluster.router import RoutePlan, Router
from kvrelay.cluster.settings import DenseSettings, WorkerConfig
from kvrelay.engine.dense.runner import DenseRunner, Injection
from kvrelay.evaluation.records import Record, TaskRun
from kvrelay.kvcache import RoPE, SequenceKV
from kvrelay.mappers import IdentityMapper, KVMapper
from kvrelay.routes import Route
from kvrelay.training.hf_models import CausalLM

CUDA = torch.device("cuda")
VOCAB = 512
IDENTITY = {"models": "a@1", "gpu": "B200"}

FAMILIES = models.FAMILIES


# Points the config loader at root, holding these files by their path under configs/.
def use_configs(monkeypatch: pytest.MonkeyPatch, root: Path, files: Mapping[str, str]) -> None:
    monkeypatch.setattr("experiments.config.CONFIGS", root)
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def tiny_config(family: str = "qwen3", **overrides: Any) -> PretrainedConfig:
    settings: dict[str, Any] = {
        "vocab_size": 97,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
    }
    if family == "qwen3_moe":
        experts: dict[str, Any] = {"num_experts": 8, "num_experts_per_tok": 2}
        experts |= {"moe_intermediate_size": 128, "norm_topk_prob": True}
        return Qwen3MoeConfig(**(settings | experts | overrides))
    return Qwen3Config(**(settings | overrides))


# Sharpen random MoE router weights so bf16 rounding doesn't flip expert routing.
ROUTER_SCALE = 30.0


def tiny_model(config: PretrainedConfig) -> CausalLM:
    model = cast(CausalLM, AutoModelForCausalLM.from_config(config))  # pyright: ignore[reportUnknownMemberType]
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if name.endswith("mlp.gate.weight"):
                weight.mul_(ROUTER_SCALE)
    return model


def hf_model(path: Path, dtype: torch.dtype, **settings: Any) -> CausalLM:
    loaded = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **settings)  # pyright: ignore[reportUnknownMemberType]
    return cast(CausalLM, loaded).to(CUDA).eval()  # pyright: ignore[reportCallIssue, reportArgumentType]


class Reference:
    def __init__(self, path: Path) -> None:
        settings = {"attn_implementation": "eager", "experts_implementation": "eager"}
        self.model = hf_model(path, torch.float32, **settings)

    def __call__(
        self, tokens: Int[Tensor, " token"]
    ) -> tuple[Float[Tensor, "token vocab"], SequenceKV]:
        with torch.no_grad():
            output = self.model(tokens[None], use_cache=True)
        layers = output.past_key_values.layers
        to_tokens = "layer 1 head token dim -> layer token head dim"
        keys = rearrange(torch.stack([layer.keys for layer in layers]), to_tokens)
        values = rearrange(torch.stack([layer.values for layer in layers]), to_tokens)
        return output.logits[0], SequenceKV(keys, values)


def rotate(
    keys: Float[Tensor, "token head dim"], positions: Int[Tensor, " token"], rope: RoPE
) -> Float[Tensor, "token head dim"]:
    return rope.at(positions, keys.shape[-1], keys.device).apply(keys)


def id_tokenizer(vocab: int = VOCAB, bos: bool = False) -> PreTrainedTokenizerFast:
    words = {str(i): i for i in range(vocab)} | {"<eos>": vocab, "<s>": vocab + 1}
    backend = Tokenizer(WordLevel(words, unk_token="<eos>"))
    backend.pre_tokenizer = WhitespaceSplit()  # pyright: ignore[reportAttributeAccessIssue]
    if bos:
        backend.post_processor = TemplateProcessing(  # pyright: ignore[reportAttributeAccessIssue]
            single="<s> $A", special_tokens=[("<s>", vocab + 1)]
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", bos_token="<s>" if bos else None
    )


def tiny_runner(checkpoint: Path, pages: int = 256) -> DenseRunner:
    return DenseRunner(checkpoint, CUDA, pages=pages, context_length=2048, max_batch_size=32)


def injection(source: SequenceKV, length: int, mapper: KVMapper | None = None) -> Injection:
    return Injection(source, mapper or IdentityMapper(), length, np.arange(length))


def random_prompt(length: int, seed: int = 1) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (length,), generator=generator).tolist()


def greedy(new_tokens: int) -> SamplingParams:
    return SamplingParams(max_output_tokens=new_tokens, temperature=0.0)


def score_targets(prompt: list[int], positions: range) -> list[list[int]]:
    return [[prompt[i]] if i in positions else [] for i in range(len(prompt))]


def scored(request: RequestLease, positions: range) -> Tensor:
    scores = request.prompt_logprobs
    assert scores is not None
    return torch.tensor([scores[i].target_logprobs[0][1] for i in positions])  # pyright: ignore[reportOptionalMemberAccess]


def expected_scores(
    reference: Reference, hf_bf16: CausalLM, prompt: list[int], positions: range
) -> tuple[Tensor, Tensor]:
    tokens = torch.tensor(prompt, device=CUDA)
    exact = reference(tokens)[0].log_softmax(-1)
    with torch.no_grad():
        noisy = hf_bf16(tokens[None]).logits[0].float().log_softmax(-1)
    rows, targets = torch.tensor(positions) - 1, tokens[torch.tensor(positions)]
    return exact[rows, targets].cpu(), noisy[rows, targets].cpu()


# Compare mean and p99 (not max) to avoid single-position bf16 jitter.
def assert_within_bf16_noise(got: Tensor, exact: Tensor, noisy: Tensor) -> None:
    error, floor = (got - exact).abs(), (noisy - exact).abs()
    high, high_floor = error.quantile(0.99), floor.quantile(0.99)
    assert high <= 1.5 * high_floor, (high, high_floor)
    assert error.mean() <= 1.5 * floor.mean(), (error.mean(), floor.mean())


def reference_greedy(reference: Reference, prompt: list[int], new_tokens: int) -> list[int]:
    tokens = list(prompt)
    for _ in range(new_tokens):
        tokens.append(int(reference(torch.tensor(tokens, device=CUDA))[0][-1].argmax()))
    return tokens[len(prompt) :]


def clear_prompts(
    reference: Reference,
    length: int,
    count: int,
    new_tokens: int,
    margin: float = 0.5,
    prefix: list[int] | None = None,
) -> list[list[int]]:
    prompts: list[list[int]] = []
    start = len(prefix or [])
    seed = 0
    while len(prompts) < count:
        seed += 1
        tokens = (prefix or []) + random_prompt(length, seed)
        for _ in range(new_tokens):
            top = reference(torch.tensor(tokens, device=CUDA))[0][-1].topk(2)
            if top.values[0] - top.values[1] < margin:
                break
            tokens.append(int(top.indices[0]))
        else:
            prompts.append(tokens[: start + length])
    return prompts


def record(benchmark: str, question: int, score: float = 1.0) -> Record:
    return Record(
        subtask=benchmark,
        question=question,
        question_id=f"{benchmark}-{question}",
        prompt_tokens=10,
        prompt_token_hashes=["h", "i"],
        source_token_hashes=[None, None],
        transferred_tokens=[0, 0],
        score=score,
        answer=0,
        choice_logprobs=[-1.0, -2.0],
        response=None,
        generation=None,
    )


def task_run(settings: str = "s", commit: str = "c") -> TaskRun:
    return TaskRun(settings, commit, 1.0)


def downgrade_parquet(path: Path, version: bytes, drop: tuple[str, ...] = ()) -> None:
    table = pq.read_table(path).drop_columns(list(drop))
    metadata = {**(table.schema.metadata or {}), b"schema_version": version}
    pq.write_table(table.replace_schema_metadata(metadata), path)


# Starts one dense worker per pool on GPU 0: a source, a target and one holding both models.
@contextmanager
def dense_router(
    checkpoint: Path,
    sockets: Path,
    plans: Mapping[str, RoutePlan],
    mappers: Mapping[str, str] | None = None,
) -> Generator[Router]:
    address = f"ipc://{sockets / 'router'}"
    router = Router(address, plans)
    processes: list[subprocess.Popen[bytes]] = []
    target_mappers = {"identity": "identity"} if mappers is None else dict(mappers)
    for pool, roles in (
        ("source", [Route.SOURCE]),
        ("target", [Route.TARGET]),
        ("both", [Route.SOURCE, Route.TARGET]),
    ):
        inbox = f"ipc://{sockets / pool}"
        worker = WorkerConfig(f"{pool}-0", pool, address, inbox, inbox, 64 * 1024**2)
        settings = DenseSettings(
            worker,
            {role: str(checkpoint) for role in roles},
            dict.fromkeys(roles, 1.0),
            memory=0.9,
            max_pages=128,
            max_batch=32,
            context_length=2048,
            mappers=target_mappers if Route.TARGET in roles else {},
        )
        processes.append(spawn_worker(DENSE_WORKER, settings, [0]))
    try:
        router.start(3, timeout=600.0)
        yield router
    finally:
        router.shutdown()
        for process in processes:
            process.wait(timeout=60)


def wait_for_requests(router: Router, ids: list[int]) -> None:
    left = set(ids)
    for _ in range(6000):
        left -= set(router.poll(0.01))
        if not left:
            return
    raise TimeoutError(f"requests {sorted(left)} didn't finish")
