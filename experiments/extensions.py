# Discovery hooks for optional extension packages adding configs, external sources, and handlers.

from importlib import import_module
from importlib.util import find_spec

# Optional extensions: packages in experiments/ that add configs, external sources and route
# handlers.
EXTENSIONS = ("question_routing",)


# A directory holding only __pycache__ still imports, as a namespace package with no origin.
def present_extensions() -> list[str]:
    found: list[str] = []
    for name in EXTENSIONS:
        spec = find_spec(f"experiments.{name}")
        if spec is not None and spec.origin is not None:
            found.append(name)
    return found


# Core's entries plus each present extension's table of the same name.
def collect_table[T](table: str, core: dict[str, T]) -> dict[str, T]:
    result = dict(core)
    for name in present_extensions():
        entries: dict[str, T] = getattr(import_module(f"experiments.{name}"), table, {})
        for key, value in entries.items():
            if key in result:
                raise SystemExit(f"experiments.{name} redefines {table} entry {key!r}")
            result[key] = value
    return result
