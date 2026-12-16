from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from resin import Engine
from transformers import Qwen3ForCausalLM

from helpers import (
    CUDA,
    Reference,
    assert_within_bf16_noise,
    expected_scores,
    greedy,
    score_targets,
    scored,
)
from kvrelay.engine.dense.runner import DenseRunner

pytestmark = pytest.mark.gpu


def _cached(name: str) -> Path:
    try:
        return Path(snapshot_download(name, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"{name} is not in the Hugging Face cache")


def test_qwen3_0_6b_scores_match_reference() -> None:
    path = _cached("Qwen/Qwen3-0.6B")
    reference = Reference(path)
    hf_bf16 = Qwen3ForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    hf_bf16 = hf_bf16.cuda().eval()  # pyright: ignore[reportCallIssue]
    prompt = torch.randint(0, 150_000, (400,), generator=torch.Generator().manual_seed(0))
    tokens, positions = prompt.tolist(), range(1, 400)
    runner = DenseRunner(path, CUDA, pages=64)
    with Engine(runner, context_length=2048) as engine:
        request = engine.submit(
            tokens,
            sampling_params=greedy(0),
            prompt_target_logprobs=score_targets(tokens, positions),
            score_targets_only=True,
        )
        while engine.has_work():
            engine.step()
        assert_within_bf16_noise(
            scored(request, positions), *expected_scores(reference, hf_bf16, tokens, positions)
        )
