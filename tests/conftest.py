import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from helpers import FAMILIES, VOCAB, Reference, hf_model, tiny_config, tiny_model, tiny_runner
from kvrelay.engine.relay import Relay
from kvrelay.mappers import IdentityMapper
from kvrelay.text import ModelText
from kvrelay.training.hf_models import CausalLM

# The real-prompt pins were recorded with this tokenizer revision.
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# (marker, option, description). Tests with a marker are skipped unless its option is given.
PYTEST_OPTIONS = (
    ("gpu", "--run-gpu", "requires a CUDA GPU"),
    ("data", "--run-data", "streams real datasets from HF"),
)


def pytest_addoption(parser: pytest.Parser) -> None:
    for _, opt, desc in PYTEST_OPTIONS:
        parser.addoption(opt, action="store_true", help=f"run tests that {desc}")


def pytest_configure(config: pytest.Config) -> None:
    for marker, opt, desc in PYTEST_OPTIONS:
        config.addinivalue_line("markers", f"{marker}: {desc} (run with {opt})")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for marker, opt, _ in PYTEST_OPTIONS:
        if config.getoption(opt):
            continue
        skip = pytest.mark.skip(reason=f"needs {opt}")
        for item in items:
            if item.get_closest_marker(marker) is not None:
                item.add_marker(skip)


# head_dim=128 satisfies FlashInfer; scaling lm_head keeps greedy margins above bf16 noise.
@pytest.fixture(scope="session", params=FAMILIES)
def checkpoint(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    config = tiny_config(
        request.param,
        vocab_size=VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
    )
    model = tiny_model(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    path = tmp_path_factory.mktemp("checkpoint")
    model.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def reference(checkpoint: Path) -> Reference:
    return Reference(checkpoint)


@pytest.fixture(scope="session")
def hf_bf16(checkpoint: Path) -> CausalLM:
    return hf_model(checkpoint, torch.bfloat16)


@pytest.fixture
def relay(checkpoint: Path) -> Iterator[Relay]:
    source, target = tiny_runner(checkpoint), tiny_runner(checkpoint)
    mappers = {"identity": IdentityMapper(), "copy": IdentityMapper()}
    with Relay(source, target, mappers) as relay:
        yield relay


@pytest.fixture(scope="session")
def qwen() -> ModelText:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision=QWEN_REVISION)
    return ModelText(tokenizer, [0])


# Use /tmp directly so ipc:// paths stay under Linux's 107-byte sun_path limit.
@pytest.fixture
def sockets() -> Iterator[Path]:
    directory = Path(tempfile.mkdtemp(prefix="kvrelay-", dir="/tmp"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
