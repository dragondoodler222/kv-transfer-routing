# Per-question benchmark records stored as one Parquet file per task with arm metadata.
# Schema mismatches are refused by load() and treated as missing by ResultDir.tasks().

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from kvrelay.files import check_identity, write_atomically

# Increment whenever the Parquet columns or footer metadata change.
SCHEMA_VERSION = 8

_SCHEMA = pa.schema(
    [
        ("subtask", pa.string()),
        ("question", pa.int64()),
        ("question_id", pa.string()),
        ("prompt_tokens", pa.int64()),
        ("prompt_token_hashes", pa.list_(pa.string())),
        ("source_token_hashes", pa.list_(pa.string())),
        ("transferred_tokens", pa.list_(pa.int64())),
        ("score", pa.float64()),
        ("answer", pa.int64()),
        ("choice_logprobs", pa.list_(pa.float64())),
        ("response", pa.string()),
        ("generation", pa.string()),
        ("generated_tokens", pa.list_(pa.int64())),
        ("native_fallback", pa.bool_()),
    ]
)


@dataclass(frozen=True, slots=True)
class RouteInfo:
    method: str
    source_model: str
    target_model: str


@dataclass(frozen=True, slots=True)
class Record:
    subtask: str
    question: int
    # Hash of unrendered request strings so runs match across models/templates.
    question_id: str
    prompt_tokens: int
    prompt_token_hashes: list[str]
    source_token_hashes: list[str | None]
    transferred_tokens: list[int]
    score: float
    answer: int | None
    choice_logprobs: list[float] | None
    response: str | None
    generation: str | None
    generated_tokens: list[int] | None = None
    # True on transfer arms when any request fell back to a native target ticket.
    native_fallback: bool = False


# First 64 bits of SHA-256 over JSON. Changing this invalidates all saved record hashes.
def json_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]


def metadata(path: Path) -> dict[str, str]:
    raw = pq.read_schema(path).metadata or {}
    return {key.decode(): value.decode() for key, value in raw.items()}


def load(root: Path) -> pl.DataFrame:
    paths = [root] if root.is_file() else sorted(root.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no record files under {root}")
    frames: list[pl.DataFrame] = []
    for path in paths:
        saved = metadata(path)
        _check_version(path, saved)
        shared = {"benchmark": path.stem, **json.loads(saved["route"])}
        constants = {name: pl.lit(value) for name, value in shared.items()}
        frame = pl.read_parquet(path).with_columns(**constants)
        frames.append(frame.select(*shared.keys(), *_SCHEMA.names))
    return pl.concat(frames)


# Arms evaluated in the same Relay run share `seconds` and `retractions`.
@dataclass(frozen=True, slots=True)
class TaskRun:
    settings: str
    commit: str
    seconds: float
    retractions: int = 0


# `keeps(path, saved)` decides whether a saved run counts. By default every run does.
def task_runs(
    directory: Path, keeps: Callable[[Path, Mapping[str, str]], bool] | None = None
) -> dict[str, TaskRun]:
    runs: dict[str, TaskRun] = {}
    for path in sorted(directory.glob("*.parquet")):
        saved = metadata(path)
        if _version(saved) != SCHEMA_VERSION:
            continue
        if keeps is not None and not keeps(path, saved):
            continue
        run = json.loads(saved["run"])
        runs[path.stem] = TaskRun(
            run["settings"], run["commit"], run["seconds"], run["retractions"]
        )
    return runs


# `redo(path, saved)` says whether a run saved with other settings is redone. Without it such a
# run is refused.
class ResultDir:
    def __init__(
        self,
        directory: Path,
        identity: Mapping[str, str],
        route: RouteInfo,
        redo: Callable[[Path, Mapping[str, str]], bool] | None = None,
    ) -> None:
        self.directory, self.identity, self.route = directory, dict(identity), route
        self.redo = redo

    # Version check runs before identity check, so older-schema files are skipped as missing.
    def tasks(self) -> dict[str, TaskRun]:
        return task_runs(self.directory, self._keeps)

    def _keeps(self, path: Path, saved: Mapping[str, str]) -> bool:
        if self.redo is not None:
            return not self.redo(path, saved)
        check_identity(path, saved, self.identity)
        return True

    def records(self, task: str) -> pl.DataFrame:
        path = self.directory / f"{task}.parquet"
        check_identity(path, metadata(path), self.identity)
        return load(path)

    def save(self, task: str, run: TaskRun, records: Sequence[Record]) -> None:
        table = pa.Table.from_pylist([asdict(r) for r in records], schema=_SCHEMA)
        table = table.replace_schema_metadata(
            {
                **self.identity,
                "route": json.dumps(asdict(self.route)),
                "run": json.dumps(asdict(run)),
                "schema_version": str(SCHEMA_VERSION),
            }
        )
        write_atomically(
            self.directory / f"{task}.parquet", lambda path: pq.write_table(table, path)
        )


def _version(saved: Mapping[str, str]) -> int | None:
    version = saved.get("schema_version")
    if version is None or not version.isdigit():
        return None
    return int(version)


def _check_version(path: Path, saved: Mapping[str, str]) -> None:
    if _version(saved) != SCHEMA_VERSION:
        raw = saved.get("schema_version")
        raise ValueError(f"{path} has schema version {raw!r}, want {SCHEMA_VERSION}")
