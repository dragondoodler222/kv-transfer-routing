from pathlib import Path

import pytest

from experiments.config import config_names, load_cluster, load_pair, models
from helpers import use_configs

TARGET = """
name = "target-{ngpus:int}-{gpu:gpu}"
gpu = "{gpu}"
[pools.target]
model = "target"
gpus = "{ngpus}"
[routes]
target = { decode = "target" }
"""
PLAIN = 'gpu = "H100"\n[pools.p]\nmodel = "target"\ngpus = 1\n[routes]\nt = { decode = "p" }\n'


def test_templates_fill_from_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_configs(monkeypatch, tmp_path, {"clusters/target.toml": TARGET, "clusters/one.toml": PLAIN})
    for name in ("target-4-h200", "target-04-H200"):
        cluster = load_cluster(name)
        assert (cluster.name, cluster.gpu, cluster.pools["target"].gpus) == (
            "target-4-h200",
            "H200",
            4,
        )
    hyphenated = load_cluster("target-2-a100-80gb")
    assert (hyphenated.name, hyphenated.gpu) == ("target-2-a100-80gb", "A100-80GB")
    assert load_cluster("one").pools["p"].gpus == 1
    assert config_names("cluster") == ["one", "target-{ngpus:int}-{gpu:gpu}"]
    with pytest.raises(SystemExit, match=r"no cluster 'target-x-h200'\. .*target-\{ngpus:int\}"):
        load_cluster("target-x-h200")
    use_configs(monkeypatch, tmp_path, {"clusters/again.toml": TARGET})
    with pytest.raises(SystemExit, match="matches both"):
        load_cluster("target-4-h200")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("{ngpus:int}", "{ngpus:float}"), r"give \{ngpus\} a type, int or gpu"),
        (("-{gpu:gpu}", "-{ngpus:int}"), "uses ngpus twice"),
        (('gpus = "{ngpus}"', "gpus = 2"), r"no value uses \['ngpus'\]"),
        (('decode = "target"', 'decode = "{card}"'), "names no parameter"),
        (('decode = "target"', 'decode = "x{gpu}"'), "must be a whole reference"),
        (('gpus = "{ngpus}"', 'gpus = "{ngpus:int}"'), r'values use "\{ngpus\}"'),
    ],
)
def test_templates_refuse_mistakes_when_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: tuple[str, str], message: str
) -> None:
    use_configs(monkeypatch, tmp_path, {"clusters/target.toml": TARGET.replace(*change, 1)})
    with pytest.raises(SystemExit, match=message):
        config_names("cluster")


def test_plain_configs_refuse_names_and_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": 'name = "two"\n' + PLAIN})
    with pytest.raises(SystemExit, match="takes its name from its file"):
        load_cluster("one")
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": PLAIN.replace('"H100"', '"{gpu}"')})
    with pytest.raises(SystemExit, match="names no parameter"):
        load_cluster("one")


def test_names_stay_with_the_files_that_declare_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "clusters/target.toml": TARGET,
        "clusters/two.toml": 'base = "target"\ngpu = "H100"\n[pools.target]\ngpus = 2\n',
        "clusters/big.toml": 'base = "target"\nname = "big-{ngpus:int}-{gpu:gpu}"\n',
    }
    use_configs(monkeypatch, tmp_path, files)
    assert config_names("cluster") == [
        "two",
        "big-{ngpus:int}-{gpu:gpu}",
        "target-{ngpus:int}-{gpu:gpu}",
    ]
    two = load_cluster("two")
    assert (two.name, two.gpu, two.pools["target"].gpus) == ("two", "H100", 2)
    assert load_cluster("big-8-b300").pools["target"].gpus == 8
    use_configs(monkeypatch, tmp_path, {"clusters/two.toml": 'base = "target"\n'})
    with pytest.raises(SystemExit, match="names no parameter"):
        config_names("cluster")


def test_base_merges_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "clusters/one.toml": PLAIN,
        "clusters/two.toml": 'base = "one"\n[pools.p]\ngpus = 2\n[routes]\nu = { decode = "p" }\n',
        "clusters/three.toml": 'base = "two"\ngpu = "B300"\n',
    }
    use_configs(monkeypatch, tmp_path, files)
    three = load_cluster("three")
    assert (three.gpu, three.pools["p"].model, three.pools["p"].gpus) == ("B300", "target", 2)
    assert list(three.routes) == ["t", "u"]
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": 'base = "three"\n' + PLAIN})
    with pytest.raises(SystemExit, match="one -> three -> two -> one is a cycle"):
        load_cluster("one")
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": 'base = "nope"\n' + PLAIN})
    with pytest.raises(SystemExit, match="no cluster 'nope' to build on"):
        load_cluster("one")


def test_extension_folders_join_and_never_redefine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = 'name = "org/{0}"\nrevision = "' + "0" * 40 + '"\n'
    files = {
        "models.toml": "[a]\n" + model.format("a"),
        "extra/models.toml": "[b]\n" + model.format("b"),
        "extra/pairs/ab.toml": 'source = "a"\ntarget = "b"\ngpu = "B200"\n',
        "clusters/one.toml": PLAIN,
    }
    use_configs(monkeypatch, tmp_path, files)
    with pytest.raises(SystemExit, match="no pair 'ab'"):
        load_pair("ab")
    monkeypatch.setattr("experiments.config.present_extensions", lambda: ["extra"])
    assert load_pair("ab").target.name == "org/b"
    assert list(models()) == ["a", "b"]
    use_configs(monkeypatch, tmp_path, {"extra/clusters/one.toml": PLAIN})
    with pytest.raises(SystemExit, match="have the same name"):
        load_cluster("one")
    use_configs(monkeypatch, tmp_path, {"extra/models.toml": "[a]\n" + model.format("a")})
    with pytest.raises(SystemExit, match="model 'a' is defined twice"):
        models()


@pytest.mark.parametrize(
    ("route", "message"),
    [
        ('{ decode = "p", handler = "missing" }', "no handler 'missing'. Handlers: stub"),
        ('{ decode = "p", options = { n = 1 } }', "has options but no handler"),
    ],
)
def test_routes_name_known_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, message: str
) -> None:
    monkeypatch.setattr("experiments.config.route_handlers", lambda: {"stub": print})
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": PLAIN + f"h = {route}\n"})
    with pytest.raises(SystemExit, match=message):
        load_cluster("one")


# Saved results carry this identity, so routes without a handler must keep it.
def test_identity_leaves_out_unset_route_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("experiments.config.route_handlers", lambda: {"stub": print})
    handled = PLAIN + 'h = { decode = "p", handler = "stub", options = { n = 1 } }\n'
    use_configs(monkeypatch, tmp_path, {"clusters/one.toml": handled})
    assert load_cluster("one").identity == (
        '{"pools":{"p":{"model":"target","gpus":1}},"routes":{"t":{"decode":"p"},'
        '"h":{"decode":"p","handler":"stub","options":{"n":1}}}}'
    )
