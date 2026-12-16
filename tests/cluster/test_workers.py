from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from einops import rearrange
from transformers import DynamicCache

from helpers import (
    CUDA,
    Reference,
    clear_prompts,
    dense_router,
    random_prompt,
    reference_greedy,
    wait_for_requests,
)
from kvrelay.cluster.messages import Sampling
from kvrelay.cluster.router import RoutePlan, Router, RouterRequest
from kvrelay.mappers.ridge import RidgeMapper
from kvrelay.models import ModelShape
from kvrelay.routes import Route
from verify.benchmarks import TOL, map_cache

pytestmark = pytest.mark.gpu


@pytest.fixture
def router(checkpoint: Path, sockets: Path) -> Iterator[Router]:
    plans = {
        "target": RoutePlan("target"),
        "split": RoutePlan("target", Route.TRANSFER, "identity", prefill="source"),
        "local": RoutePlan("both", Route.TRANSFER, "identity"),
    }
    with dense_router(checkpoint, sockets, plans) as router:
        yield router


def test_split_answers_natively(router: Router, reference: Reference) -> None:
    prompts = clear_prompts(reference, 150, count=3, new_tokens=10)
    routes = ("split", "target", "local")
    ids = {r: [router.generate(RouterRequest(r, p, Sampling(10))) for p in prompts] for r in routes}
    wait_for_requests(router, [id for each in ids.values() for id in each])
    split = ids["split"]
    for i, prompt in enumerate(prompts):
        for route in routes:
            tokens = router.timelines[ids[route][i]].tokens
            assert tokens == reference_greedy(reference, prompt, 10)
    for id in split:
        timeline = router.timelines[id]
        assert {"exported", "fetched", "mapped"} <= set(timeline.stages)
        assert timeline.stages["fetched"] <= timeline.stages["mapped"] <= timeline.token_times[0]
        assert timeline.transfer is not None
        assert timeline.transfer.wire_seconds is not None
        assert timeline.transfer.nbytes >= 2 * 2 * 2 * 128 * 2 * (timeline.prompt_tokens - 1)
    assert set(router.report()) == {"source-0", "target-0", "both-0"}


def test_split_non_identity_ridge_mapper_matches_hf(
    checkpoint: Path, sockets: Path, tmp_path: Path, reference: Reference
) -> None:
    shape = ModelShape.load(checkpoint)
    width = shape.kv_heads * shape.head_dim
    # Mix both source layers in distinct order per target layer with random weights and key_scale.
    selected = torch.tensor([[1, 0], [0, 1]], dtype=torch.int64)
    gen = torch.Generator().manual_seed(17)
    key_weight = torch.randn((shape.layers, 2 * width, width), generator=gen) * 0.08
    key_bias = torch.randn((shape.layers, width), generator=gen) * 0.1
    value_weight = torch.randn((shape.layers, 2 * width, width), generator=gen) * 0.08
    value_bias = torch.randn((shape.layers, width), generator=gen) * 0.1
    key_scale = torch.linspace(0.5, 2.0, shape.layers * shape.head_dim).reshape(
        shape.layers, shape.head_dim
    )
    key_scale[0, 3] = 1e-5
    mapper_path = tmp_path / "ridge.safetensors"
    RidgeMapper(
        shape, shape, selected, key_weight, key_bias, value_weight, value_bias, key_scale
    ).save(mapper_path)

    plans = {
        "split": RoutePlan("target", Route.TRANSFER, "ridge", prefill="source", maps=True),
    }
    prompts = [random_prompt(150, seed=s) for s in (11, 12)]
    new_tokens = 10
    with dense_router(checkpoint, sockets, plans, mappers={"ridge": str(mapper_path)}) as live:
        req_ids = [live.generate(RouterRequest("split", p, Sampling(new_tokens))) for p in prompts]
        wait_for_requests(live, req_ids)
        timelines = [live.timelines[req_id] for req_id in req_ids]

    for prompt, timeline in zip(prompts, timelines, strict=True):
        assert timeline.error is None
        assert len(timeline.tokens) == new_tokens
        assert {"exported", "fetched", "mapped"} <= set(timeline.stages)
        assert timeline.transfer is not None
        assert timeline.transfer.wire_seconds is not None
        assert timeline.tokens != reference_greedy(reference, prompt, new_tokens)

        prefilled = len(prompt) - 1
        _, src_kv = reference(torch.tensor(prompt[:prefilled], device=CUDA))
        pos = torch.arange(prefilled, device=CUDA)
        mapped_k, mapped_v = map_cache(mapper_path, src_kv.keys, src_kv.values, pos, pos)
        layers = [
            (
                rearrange(k, "t h d -> 1 h t d").bfloat16().float(),
                rearrange(v, "t h d -> 1 h t d").bfloat16().float(),
            )
            for k, v in zip(mapped_k, mapped_v, strict=True)
        ]
        rest = torch.tensor([prompt[prefilled:] + timeline.tokens], device=CUDA)
        with torch.no_grad():
            out = reference.model(rest, past_key_values=DynamicCache(layers), use_cache=False)
        logprobs = out.logits[0].float().log_softmax(-1)
        for step, tok in enumerate(timeline.tokens):
            best = int(logprobs[step].argmax())
            margin = float(logprobs[step, best] - logprobs[step, tok])
            assert margin < TOL, f"step {step}: rival margin {margin:.3f} >= {TOL}"
