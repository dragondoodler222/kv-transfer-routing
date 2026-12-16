# CLI entry point for `python -m experiments`. Supports listing configs, comparing record files,
# pre-flight validation (`check`), and running experiment commands with offline-first Hub loading.
# `check --launch <mode>` prints only the target Modal app path so Makefile targets can dispatch.

import os
import shlex
import shutil
import sys
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path

from experiments.config import NONE, config_names, load_pair, mapper_names
from experiments.context import Context, StaleOutputError
from experiments.registry import COMMANDS, Command
from kvrelay.files import IdentityError

USAGE = """usage: python -m experiments <pair> <mapper> <command> [options]
       python -m experiments <pair> <mapper> check [<command> [options]]
       python -m experiments list
       python -m experiments compare <ours.parquet> <theirs.parquet>"""


def find(name: str) -> Command:
    command = COMMANDS.get(name)
    if command is None:
        raise SystemExit(f"unknown command {name!r}; choose from {', '.join(COMMANDS)}")
    return command


def parse(prog: str, command: Command, argv: list[str]) -> Namespace:
    name, options = argv[0], argv[1:]
    parser = ArgumentParser(prog=f"{prog} {name}", description=command.help)
    command.arguments(parser)
    if command.writes:
        parser.add_argument(
            "--replace",
            action="store_true",
            help="overwrite outputs saved with other settings, after printing what differs "
            "(external sources' captures are never replaced)",
        )
    return parser.parse_args(options)


@dataclass(frozen=True)
class LaunchedCommand:
    pair: str
    mapper: str
    name: str
    args: Namespace


# Reads `python -m experiments <pair> <mapper> <command> [options]` the way `run` does. Modal apps
# use it to size nodes and to skip finished benchmark tasks. Returns None for any other command.
def parse_command_line(cmd: str) -> LaunchedCommand | None:
    parts = shlex.split(cmd)
    if len(parts) < 6 or parts[:3] != ["python", "-m", "experiments"]:
        return None
    pair, mapper, name = parts[3], parts[4], parts[5]
    args = parse(f"python -m experiments {pair} {mapper}", find(name), parts[5:])
    return LaunchedCommand(pair, mapper, name, args)


# Touch cached property `recipe` up front to validate dense Ridge recipes before any work.
def context(pair: str, mapper: str, replace: bool = False) -> Context:
    loaded = Context(load_pair(pair), None if mapper == NONE else mapper, replace)
    if loaded.mapper_name is not None and loaded.pair.source.external_source is None:
        _ = loaded.recipe
    return loaded


# `datasets` raises plain ConnectionError on cache misses; socket subclasses must not trigger rerun.
def uncached(error: BaseException | None) -> bool:
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

    while error is not None:
        if (
            isinstance(error, LocalEntryNotFoundError | OfflineModeIsEnabled)
            or type(error) is ConnectionError
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def check(pair: str, mapper: str, rest: list[str]) -> None:
    checked = context(pair, mapper)
    launch = None
    if rest[:1] == ["--launch"]:
        if len(rest) < 2:
            raise SystemExit(USAGE)
        launch, rest = rest[1], rest[2:]
    if not rest:
        return
    command = find(rest[0])
    if launch is not None and command.launch != launch:
        raise SystemExit(command.how(pair, mapper, rest[0]))
    args = parse(f"python -m experiments {pair} {mapper} check", command, rest)
    command.check(checked, args)
    if launch is not None:
        print(command.app(checked.pair, args, checked.mapper_name))


def run(argv: list[str]) -> None:
    pair, mapper, name = argv[0], argv[1], argv[2]
    command = find(name)
    args = parse(f"python -m experiments {pair} {mapper}", command, argv[2:])
    loaded = context(pair, mapper, getattr(args, "replace", False))
    if command.launch is not None and shutil.which("nvidia-smi") is None:
        raise SystemExit(command.how(pair, mapper, name))
    # Default to offline mode to skip Hub revision checks; fall back online on cache miss.
    offline = command.offline and "HF_HUB_OFFLINE" not in os.environ
    if offline:
        os.environ |= {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    try:
        command.run(loaded, args)
    except StaleOutputError as error:
        raise SystemExit(f"{error}\nRestore those settings, or rerun with --replace.") from None
    except IdentityError as error:
        raise SystemExit(f"{error}\nRestore those settings, or move the old files aside.") from None
    except Exception as error:
        if not offline or not uncached(error):
            raise
        # Re-exec online with HF_HUB_OFFLINE=0 so the pid stays the same and the rerun won't loop.
        print("Something isn't in the Hugging Face cache yet. Rerunning online.", flush=True)
        online = os.environ | {"HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}
        os.execve(sys.executable, [sys.executable, "-m", "experiments", *argv], online)


def main(argv: list[str]) -> None:
    match argv:
        case [] | ["-h" | "--help" | "help"]:
            print(USAGE)
        case ["list"]:
            for name, command in COMMANDS.items():
                where = " (local)" if command.launch is None else ""
                print(f"{name:17} {command.help}{where}")
            print(f"pairs: {', '.join(config_names('pair'))}")
            print(f"mappers: {', '.join(mapper_names())}, or {NONE} for the native routes alone")
            print(f"clusters: {', '.join(config_names('cluster'))}")
        case ["compare", ours, theirs]:
            from experiments.compare_records import main as compare

            compare(Path(ours), Path(theirs))
        case [pair, mapper, "check", *rest]:
            check(pair, mapper, rest)
        # Catch omitted mapper before matching `<pair> <mapper> <command>`.
        case [pair, mapper, *_] if mapper in COMMANDS:
            raise SystemExit(
                f"name a mapper, or none for the natives: python -m experiments {pair} "
                f"<mapper> {' '.join(argv[1:])}. Mappers: {', '.join(mapper_names())}"
            )
        case [_, _, _, *_]:
            run(argv)
        case _:
            raise SystemExit(USAGE)


if __name__ == "__main__":
    main(sys.argv[1:])
