# Resolves the run's git commit (via KVRELAY_GIT_COMMIT in Modal containers, which lack .git).
# Kept free of heavy imports because modal_app.py imports it.

import os
import subprocess
from functools import cache

from experiments.config import REPO

# Paths uploaded or built into Modal images; untracked files here also mark runs dirty.
CODE = (
    "src",
    "experiments",
    "tests",
    "verify",
    "configs",
    "external/resin",
    "modal_app.py",
    "pyproject.toml",
    "pytest.ini",
    "uv.lock",
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def code_is_dirty() -> bool:
    return bool(_git("status", "--porcelain", "--", *CODE))


@cache
def git_commit() -> str:
    commit = os.environ.get("KVRELAY_GIT_COMMIT")
    if commit:
        return commit
    commit = _git("rev-parse", "HEAD")
    return f"{commit}-dirty" if code_is_dirty() else commit
