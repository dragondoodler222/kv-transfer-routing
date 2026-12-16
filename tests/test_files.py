from pathlib import Path

import pytest

from kvrelay.files import write_atomically


def test_writes_whole_files_or_none(tmp_path: Path) -> None:
    path = tmp_path / "out" / "report.json"
    write_atomically(path, lambda partial: partial.write_text("first"))

    def fail(partial: Path) -> None:
        partial.write_text("half")
        raise RuntimeError("crashed")

    with pytest.raises(RuntimeError):
        write_atomically(path, fail)
    assert path.read_text() == "first"
    assert [p.name for p in path.parent.iterdir()] == ["report.json"]
