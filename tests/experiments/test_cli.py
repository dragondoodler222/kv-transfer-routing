import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from msgspec.structs import replace

from experiments.__main__ import main
from experiments.config import config_names, load_pair
from experiments.context import Context, StaleOutputError
from experiments.recipes import load_mapper
from experiments.registry import COMMANDS, resolve
from helpers import use_configs
from kvrelay.files import IdentityError
from kvrelay.routes import Route

REVISION = "0" * 40
MODELS = f"""
[a]
name = "org/a"
revision = "{REVISION}"
[c]
name = "org/c"
revision = "{REVISION}"
"""
VALID = 'source = "a"\ntarget = "c"\ngpu = "B200"\n'
MIX = ["bench-serve", "--cluster", "target-only-8-b300", "--rate", "1", "--mix"]


@pytest.mark.parametrize("name", config_names("pair"))
def test_pairs_load(name: str) -> None:
    pair = load_pair(name)
    assert len(pair.source.revision) == len(pair.target.revision) == 40


def test_config_reads_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match=r"no pair 'nope'\. Pairs: .*qwen3-8b-32b"):
        load_pair("nope")
    with pytest.raises(
        SystemExit, match=r"no mapper 'nope'\. Mappers: .*recolor-kl-format-mix-2m-short"
    ):
        load_mapper("nope")
    use_configs(
        monkeypatch,
        tmp_path,
        {"models.toml": MODELS, "pairs/p.toml": VALID.replace("B200", "A100-80GB")},
    )
    assert load_pair("p").gpu == "A100-80GB"


@pytest.mark.parametrize(
    ("models", "pair", "message"),
    [
        (MODELS, VALID + "[runners]\nmax_batches = 1\n", r"unknown field `max_batches`"),
        (MODELS, VALID.replace('"a"', '"b"'), "source names one of the models: a, c"),
        (MODELS, 'name = "other"\n' + VALID, "takes its name from its file"),
        (MODELS.replace(REVISION, "main", 1), VALID, r"\[a\]: .*matching regex .* `\$.revision`"),
        (MODELS.replace("[c]", "[d]"), VALID, r"\[d\] must be named \[c\]"),
        (MODELS + 'external = "nope"\n', VALID, "external is one of"),
    ],
)
def test_rejects_bad_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: str, pair: str, message: str
) -> None:
    use_configs(monkeypatch, tmp_path, {"models.toml": models, "pairs/p.toml": pair})
    with pytest.raises(SystemExit, match=message):
        load_pair("p")


@pytest.mark.parametrize(
    ("gpu", "device", "ok"),
    [
        ("H100", "NVIDIA H100 80GB HBM3", True),
        ("A100-80GB", "NVIDIA A100-SXM4-80GB", True),
        ("H100", "NVIDIA H200", False),
        ("A100-80GB", "NVIDIA A100-SXM4-40GB", False),
    ],
)
def test_checks_the_device(
    monkeypatch: pytest.MonkeyPatch, gpu: str, device: str, ok: bool
) -> None:
    context = Context(replace(load_pair("qwen3-1.7b-32b"), gpu=gpu))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: device)
    if ok:
        assert context.device == device
    else:
        with pytest.raises(SystemExit, match="asks for"):
            _ = context.device


def test_context_layout_routes_list_and_registry(capsys: pytest.CaptureFixture[str]) -> None:
    pair = load_pair("qwen3-1.7b-32b")
    ctx = Context(pair)
    assert ctx.output(
        Path("results"), "benchmarks", [pair.source, pair.target], "ridge", ".parquet"
    ) == Path("results/benchmarks/qwen3-1.7b_qwen3-32b/ridge_b200.parquet")
    pair8 = load_pair("qwen3-8b-32b")
    assert Context(pair8).routes(None) == [Route.SOURCE, Route.TARGET]
    assert Context(pair8, "recolor-kl-format-mix-2m-short").routes(None) == list(Route)
    with pytest.raises(SystemExit, match="needs a mapper, not none"):
        _ = Context(pair8).recipe

    main(["list"])
    out = capsys.readouterr().out
    assert all(name in out for name in COMMANDS)
    assert "qwen3-8b-32b" in out
    assert "recolor-kl-format-mix-2m-short" in out
    assert all(callable(resolve(cmd.target)) for cmd in COMMANDS.values())


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["nonsense"], "unknown command 'nonsense'"),
        (["benchmark", "--routes", "sideways"], "unknown routes"),
        (["benchmark", "--tasks", "mmlu,nope"], "unknown tasks"),
        (["benchmark", "--tasks", ""], "at least one name"),
        (["serve"], "--cluster"),
        (["benchmark", "--routes", "transfer"], "needs a mapper, not none"),
        (["fit"], "needs a mapper, not none"),
        ([*MIX, "x=1"], "no routes"),
        ([*MIX, "target"], "route=share"),
        ([*MIX, "target=0"], "positive"),
        ([*MIX, "target=1", "--data", "benchmarks:nope"], "a corpus, fit or benchmarks"),
        ([*MIX, "target=1,target=2"], "target has two shares"),
        ([*MIX, "target=1", "--data", "fit"], "reads an external source's captures"),
        (["serve", "--cluster", "nope"], "no cluster 'nope'"),
        ([*MIX, "target=1", "--routes", "target"], "leave out --routes"),
        (["--launch", "run", *MIX, "target=1"], "make run PAIR"),
        (["--launch", "run", "serve", "--cluster", "target-only-8-b300"], "make serve"),
        (["--launch", "run", "report"], "report runs locally"),
        (["--launch", "cluster", "benchmark"], "make benchmark"),
        (
            [
                "bench-vllm",
                "--cluster",
                "disaggregated-1-3-h200",
                "--concurrency",
                "8",
                "--routes",
                "transfer",
            ],
            "cannot benchmark transfer routes",
        ),
        (
            [
                "bench-vllm",
                "--cluster",
                "target-only-4-h200",
                "--concurrency",
                "8",
                "--data",
                "fit",
            ],
            "corpus prompts",
        ),
        (
            [
                "bench-vllm",
                "--cluster",
                "target-only-4-h200",
                "--concurrency",
                "8",
                "--prompt-tokens",
                "32700",
                "--new-tokens",
                "128",
            ],
            "exceeds 32768",
        ),
    ],
)
def test_check_rejects_bad_launches(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["qwen3-8b-32b", "none", "check", *argv])
    out = capsys.readouterr()
    assert message in f"{out.out}{out.err}{exited.value.code}"


def test_check_accepts_good_launches_and_mapper_rules() -> None:
    for argv in (
        ["qwen3-8b-32b", "none", "check", *MIX, "target=1"],
        ["qwen3-8b-32b", "none", "check", "--launch", "cluster", *MIX, "target=1"],
        ["qwen3-8b-32b", "none", "check", "benchmark", "--routes", "target", "--tasks", "mmlu"],
        ["qwen3-8b-32b", "recolor-format-mix", "check", "report", "--limit", "5"],
        ["qwen3-8b-32b", "recolor-kl-format-mix-2m-short", "check"],
    ):
        main(argv)
    with pytest.raises(SystemExit, match="no mapper 'nope'"):
        main(["qwen3-8b-32b", "nope", "check", "fit"])
    for argv in (["benchmark"], ["benchmark", "--limit", "5"]):
        with pytest.raises(SystemExit, match="name a mapper, or none"):
            main(["qwen3-8b-32b", *argv])


def test_cli_starts_without_torch_and_detects_uncached() -> None:
    code = "import sys, experiments.__main__, experiments.report; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)

    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

    from experiments.__main__ import uncached

    assert uncached(ConnectionError("Couldn't reach 'HuggingFaceFW/fineweb-edu' on the Hub"))
    assert uncached(OfflineModeIsEnabled("Cannot reach huggingface.co in offline mode"))
    error = RuntimeError("loading failed")
    error.__cause__ = LocalEntryNotFoundError("not cached")
    assert uncached(error)
    assert not uncached(ValueError("bad settings"))
    assert not uncached(BrokenPipeError("broken pipe"))
    assert not COMMANDS["report"].offline


def test_refused_launches_and_app_routing(capsys: pytest.CaptureFixture[str]) -> None:
    assert "make run PAIR=p MAPPER=m CLUSTER=..." in COMMANDS["bench-serve"].how(
        "p", "m", "bench-serve"
    )
    assert "make serve PAIR=p MAPPER=m CLUSTER=..." in COMMANDS["serve"].how("p", "m", "serve")
    assert "make benchmark PAIR=p MAPPER=m" in COMMANDS["benchmark"].how("p", "m", "benchmark")

    cases = [
        (
            ["qwen3-8b-32b", "none", "check", "--launch", "cluster", *MIX, "target=1"],
            "modal_app.py\n",
        ),
        (
            [
                "qwen3-1.7b-32b",
                "none",
                "check",
                "--launch",
                "cluster",
                "bench-vllm",
                "--cluster",
                "target-only-4-h200",
                "--concurrency",
                "64",
            ],
            "experiments/baselines/vllm/vllm_app.py\n",
        ),
        (["qwen3-8b-32b", "none", "check", *MIX, "target=1"], ""),
    ]
    for argv, expected in cases:
        main(argv)
        assert capsys.readouterr().out == expected


def test_prompt_sources_and_replace_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from argparse import ArgumentTypeError

    from experiments.registry import Command, PromptSource, prompt_source

    assert prompt_source("benchmarks:mmlu") == PromptSource("benchmarks", "mmlu")
    assert not prompt_source("format-mix").captured
    for text in ("format-mix", "fit", "benchmarks:longbench_hotpotqa"):
        assert str(prompt_source(text)) == text
    with pytest.raises(ArgumentTypeError):
        prompt_source("fit:")

    assert {name for name, cmd in COMMANDS.items() if cmd.writes} == {
        "fit",
        "benchmark",
        "bench-serve",
        "bench-vllm",
    }
    main(["qwen3-8b-32b", "none", "check", "benchmark", "--routes", "target", "--replace"])
    main(["qwen3-8b-32b", "recolor-kl-format-mix-2m-short", "check", "fit", "--replace"])
    for argv in (["report"], ["serve", "--cluster", "target-only-8-b300"]):
        with pytest.raises(SystemExit):
            main(["qwen3-8b-32b", "none", "check", *argv, "--replace"])
        assert "unrecognized arguments: --replace" in capsys.readouterr().err

    # A stripped export has no git checkout to read the commit from.
    monkeypatch.setattr("experiments.context.git_commit", lambda: "0" * 40)
    pair = load_pair("qwen3-1.7b-32b")
    path = tmp_path / "result.json"
    old, new = {"models": "a", "gpu": "H100"}, {"models": "a", "gpu": "B200", "mapper": "m"}
    Context(pair).write_result(path, old, {"value": 1})
    with pytest.raises(StaleOutputError, match=r"result\.json was made with other settings"):
        Context(pair).check_result(path, new)
    replacing = Context(pair, replace=True)
    replacing.check_result(path, new)
    replacing.write_result(path, new, {"value": 3})
    printed = capsys.readouterr().out
    assert printed.count(f"replacing {path}") == 1
    assert "gpu: 'H100', want 'B200'" in printed
    assert json.loads(path.read_text())["value"] == 3

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    seen: list[bool] = []
    err: list[Exception] = []

    def fake_run(_: Command, context: Context, __: object) -> None:
        seen.append(context.replace)
        if err:
            raise err[0]

    monkeypatch.setattr(Command, "run", fake_run)
    main(["qwen3-8b-32b", "none", "benchmark"])
    main(["qwen3-8b-32b", "none", "benchmark", "--replace"])
    assert seen == [False, True]
    err.append(StaleOutputError("out.parquet was made with other settings"))
    with pytest.raises(SystemExit, match="rerun with --replace"):
        main(["qwen3-8b-32b", "none", "benchmark"])
    err[0] = IdentityError("mapper.safetensors was made with other settings")
    with pytest.raises(SystemExit, match="move the old files aside") as exited:
        main(["qwen3-8b-32b", "none", "benchmark", "--replace"])
    assert "--replace" not in str(exited.value.code)


def test_check_rejects_trained_target_conflicts() -> None:
    with pytest.raises(SystemExit, match="trained-target transfer"):
        main(
            [
                "qwen3-32b-4b",
                "recolor-kl-d3-tgt-full-qh",
                "check",
                "serve",
                "--cluster",
                "colocated-2-h200",
                "--routes",
                "target,transfer",
            ]
        )
