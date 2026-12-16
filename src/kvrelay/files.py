# Atomic file writes, safetensors metadata loading, and saved-file identity diffing.

import contextlib
import json
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

from safetensors import safe_open


class IdentityError(ValueError):
    pass


def metadata_diff(
    saved: Mapping[str, str], expected: Mapping[str, str]
) -> dict[str, tuple[str | None, str]]:
    diff: dict[str, tuple[str | None, str]] = {}
    for key, want in expected.items():
        old = saved.get(key)
        if old != want:
            diff[key] = (old, want)
    return diff


def format_diff(diff: Mapping[str, tuple[str | None, str]]) -> str:
    return "".join(f"\n  {key}: {old!r}, want {want!r}" for key, (old, want) in diff.items())


def check_identity(path: Path, saved: Mapping[str, str], expected: Mapping[str, str]) -> None:
    diff = metadata_diff(saved, expected)
    if diff:
        raise IdentityError(f"{path} was made with other settings:{format_diff(diff)}")


def safetensors_metadata(path: Path) -> dict[str, str]:
    with safe_open(path, framework="pt") as f:  # pyright: ignore[reportUnknownVariableType]
        return cast(dict[str, str], f.metadata() or {})  # pyright: ignore[reportUnknownMemberType]


# Atomic rename avoids truncated files on writer crash (not fsynced); suffix avoids writer races.
def write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial-{uuid.uuid4().hex[:12]}")
    try:
        write(partial)
        partial.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


def write_json(path: Path, data: object) -> None:
    text = json.dumps(data, indent=2)
    write_atomically(path, lambda partial: partial.write_text(text, encoding="utf-8"))
