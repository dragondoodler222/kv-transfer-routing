# TOML config schemas, base inheritance, typed name templates, and cluster route validation
# for models, pairs, mappers, and clusters under configs/.

import os
import re
import tomllib
from collections.abc import Callable, Collection, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import msgspec
from msgspec import Meta, Struct

from experiments.extensions import collect_table, present_extensions
from experiments.external import ExternalSource
from kvrelay.cluster.router import RouteHandler, RoutePlan, check_acyclic
from kvrelay.routes import Route

if TYPE_CHECKING:
    from experiments.context import Context

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs"
NONE = "none"
RESULTS = Path(os.environ.get("KVRELAY_RESULTS", REPO / "results"))
ARTIFACTS = Path(os.environ.get("KVRELAY_ARTIFACTS", REPO / "artifacts"))
DEFAULT_GPU = "H100"


@cache
def external_sources() -> dict[str, ExternalSource]:
    return collect_table("EXTERNAL_SOURCES", {})


# Builds a route's handler from its options. A ValueError refuses the route.
type RouteHandlerFactory = Callable[[dict[str, Any], RoutePlan, Context], RouteHandler]


@cache
def route_handlers() -> dict[str, RouteHandlerFactory]:
    return collect_table("ROUTE_HANDLERS", {})


PositiveInt = Annotated[int, Meta(gt=0)]
PositiveFloat = Annotated[float, Meta(gt=0)]
Count = Annotated[int, Meta(ge=0)]
GPU = Annotated[str, Meta(pattern=r"^[A-Za-z0-9-]+$")]


# Subclasses repeat frozen=True because type checkers don't inherit it.
class Config(Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    pass


class Model(Config, frozen=True):
    name: Annotated[str, Meta(min_length=1)]
    revision: Annotated[str, Meta(pattern=r"^[0-9a-f]{40}$")]
    external: str | None = None

    def __post_init__(self) -> None:
        known = external_sources()
        if self.external is not None and self.external not in known:
            raise ValueError(f"external is one of {sorted(known)}, got {self.external!r}")

    @property
    def short(self) -> str:
        return self.name.split("/")[-1].lower()

    @property
    def external_source(self) -> ExternalSource | None:
        return None if self.external is None else external_sources()[self.external]

    @property
    def pinned(self) -> str:
        source = self.external_source
        extra = "" if source is None else source.identity_suffix
        return f"{self.name}@{self.revision}{extra}"


class RunnerSettings(Config, frozen=True):
    memory: Annotated[float, Meta(gt=0, lt=1)] = 0.95
    max_batch: PositiveInt = 1024
    context_length: Annotated[int, Meta(ge=2)] = 32768
    cuda_graphs: bool = True


class Pair(Config, frozen=True):
    name: str
    source: Model
    target: Model
    gpu: GPU
    runners: RunnerSettings = msgspec.field(default_factory=RunnerSettings)

    def __post_init__(self) -> None:
        if self.target.external is not None:
            raise ValueError("only a source can be external")


def parse[T](kind: type[T], table: object, where: object) -> T:
    try:
        return msgspec.convert(table, kind)
    except msgspec.ValidationError as error:
        raise SystemExit(f"{where}: {error}") from None


def read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"{path}: {error}") from None


# Supported placeholder types for config name templates (e.g. "target-only-{ngpus:int}-{gpu:gpu}").
# Each entry maps a type name to (regex, value_parser, canonical_formatter). GPU placeholders
# parse to uppercase for config fields and identities, and format to lowercase for file names.
PARAM_TYPES: dict[str, tuple[str, Callable[[str], int | str], Callable[[Any], str]]] = {
    "int": ("[0-9]+", int, str),
    "gpu": ("[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", str.upper, str.lower),
}
REFERENCE = re.compile(r"\{(\w+)\}")
TYPED_REFERENCE = re.compile(r"\{(\w+):\w*\}")
PARAM = re.compile(r"\{(\w+(?::\w*)?)\}")


def _walk_strings(value: Any, on_str: Callable[[str], Any]) -> Any:
    if isinstance(value, dict):
        return {key: _walk_strings(item, on_str) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk_strings(item, on_str) for item in value]
    return on_str(value) if isinstance(value, str) else value


def referenced_params(value: Any, declared: Collection[str], where: Path) -> set[str]:
    found: set[str] = set()

    def check(text: str) -> str:
        if (typed := TYPED_REFERENCE.search(text)) is not None:
            raise SystemExit(f'{where}: values use "{{{typed[1]}}}", not {typed[0]!r}')
        if REFERENCE.search(text):
            match = REFERENCE.fullmatch(text)
            if match is None:
                raise SystemExit(f'{where}: {text!r} must be a whole reference, like "{{gpus}}"')
            if match[1] not in declared:
                raise SystemExit(f"{where}: {text!r} names no parameter of the name pattern")
            found.add(match[1])
        return text

    _walk_strings(value, check)
    return found


class ConfigTemplate:
    def __init__(self, path: Path, raw: dict[str, Any]) -> None:
        self.path = path
        pattern = raw.pop("name")
        if not isinstance(pattern, str):
            raise SystemExit(f'{path}: name is a pattern, like name = "target-{{ngpus:int}}"')
        self.pattern = pattern
        self.raw = raw
        # Even parts are literal text. Odd parts are `name:type` declarations.
        self.parts = PARAM.split(self.pattern)
        self.types: dict[str, str] = {}
        for i in range(1, len(self.parts), 2):
            name, _, kind = self.parts[i].partition(":")
            if not name.isidentifier():
                raise SystemExit(f"{path}: {{{name}}} needs a parameter name, like {{ngpus:int}}")
            if kind not in PARAM_TYPES:
                types = " or ".join(PARAM_TYPES)
                raise SystemExit(f"{path}: give {{{name}}} a type, {types}, like {{{name}:int}}")
            if name in self.types:
                raise SystemExit(f"{path}: the name {self.pattern!r} uses {name} twice")
            self.types[name] = kind
            self.parts[i] = name
        if not self.types:
            raise SystemExit(f"{path}: a config takes its name from its file. Remove `name`.")
        unused = set(self.types) - referenced_params(raw, self.types, path)
        if unused:
            raise SystemExit(f"{path}: no value uses {sorted(unused)}")
        regex = "".join(
            re.escape(part) if i % 2 == 0 else f"(?P<{part}>{PARAM_TYPES[self.types[part]][0]})"
            for i, part in enumerate(self.parts)
        )
        self.regex = re.compile(regex)

    def fill(self, name: str) -> tuple[str, dict[str, Any]] | None:
        match = self.regex.fullmatch(name)
        if match is None:
            return None
        params = {
            key: PARAM_TYPES[self.types[key]][1](text) for key, text in match.groupdict().items()
        }
        canonical = "".join(
            part if i % 2 == 0 else PARAM_TYPES[self.types[part]][2](params[part])
            for i, part in enumerate(self.parts)
        )
        return canonical, _walk_strings(
            self.raw, lambda s: params[m[1]] if (m := REFERENCE.fullmatch(s)) else s
        )


def merge_tables(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_tables(result[key], value)
        else:
            result[key] = value
    return result


def read_with_bases(
    kind: str, files: dict[str, Path], name: str, chain: tuple[str, ...] = ()
) -> dict[str, Any]:
    path = files[name]
    raw = read_toml(path)
    base = raw.pop("base", None)
    if base is None:
        return raw
    if not isinstance(base, str):
        raise SystemExit(f'{path}: base names another {kind}, like base = "<name>"')
    if base in (*chain, name):
        raise SystemExit(f"{path}: {' -> '.join((*chain, name, base))} is a cycle")
    if base not in files:
        raise SystemExit(f"{path}: no {kind} {base!r} to build on")
    # A name belongs to the file that declares it. A child without one is a plain config.
    inherited = read_with_bases(kind, files, base, (*chain, name))
    inherited.pop("name", None)
    return merge_tables(inherited, raw)


type PlainConfigs = dict[str, tuple[Path, dict[str, Any]]]


def config_roots() -> list[Path]:
    return [CONFIGS, *(CONFIGS / name for name in present_extensions())]


# Each kind has a folder in configs/ and in the folder of each extension present.
def scan_configs(kind: str) -> tuple[PlainConfigs, list[ConfigTemplate]]:
    files: dict[str, Path] = {}
    for root in config_roots():
        for path in sorted((root / f"{kind}s").glob("*.toml")):
            if path.stem in files:
                raise SystemExit(f"{path} and {files[path.stem]} have the same name")
            files[path.stem] = path
    plain: PlainConfigs = {}
    templates: list[ConfigTemplate] = []
    for name, path in files.items():
        raw = read_with_bases(kind, files, name)
        if "name" in raw:
            templates.append(ConfigTemplate(path, raw))
        else:
            referenced_params(raw, (), path)
            plain[name] = (path, raw)
    return plain, templates


def config_names(kind: str) -> list[str]:
    plain, templates = scan_configs(kind)
    return sorted(plain) + sorted(template.pattern for template in templates)


def read_config(kind: str, name: str) -> tuple[Path, str, dict[str, Any]]:
    plain, templates = scan_configs(kind)
    matches: list[tuple[Path, str, dict[str, Any]]] = []
    if name in plain:
        path, raw = plain[name]
        matches.append((path, name, raw))
    for template in templates:
        fill = template.fill(name)
        if fill is not None:
            matches.append((template.path, *fill))
    if not matches:
        names = ", ".join(config_names(kind))
        raise SystemExit(f"no {kind} {name!r}. {kind.capitalize()}s: {names}")
    if len(matches) > 1:
        paths = " and ".join(str(path) for path, _, _ in matches)
        raise SystemExit(f"{name!r} matches both {paths}")
    return matches[0]


def load_config[T](struct: type[T], kind: str, name: str) -> T:
    path, canonical, raw = read_config(kind, name)
    return parse(struct, raw | {"name": canonical}, path)


def mapper_names() -> list[str]:
    names = config_names("mapper")
    if NONE in names:
        raise SystemExit(f"a mapper is named {NONE}, which means no mapper. Rename it.")
    return names


# Keyed by short name, which result paths use. Extensions may add their own models.toml.
def models() -> dict[str, Model]:
    table: dict[str, Model] = {}
    for root in config_roots():
        path = root / "models.toml"
        if not path.is_file():
            continue
        for key, raw in read_toml(path).items():
            if key in table:
                raise SystemExit(f"{path}: model {key!r} is defined twice")
            model = parse(Model, raw, f"{path} [{key}]")
            if model.short != key:
                raise SystemExit(f"{path}: [{key}] must be named [{model.short}], its short name")
            table[key] = model
    return table


def load_pair(name: str) -> Pair:
    path, canonical, raw = read_config("pair", name)
    known = models()
    for role in ("source", "target"):
        key = raw.get(role)
        if not isinstance(key, str) or key not in known:
            raise SystemExit(f"{path}: {role} names one of the models: {', '.join(known)}")
        raw[role] = known[key]
    return parse(Pair, raw | {"name": canonical}, path)


class Pool(Config, frozen=True):
    model: Literal["source", "target", "both"]
    gpus: Count
    replay: bool = False

    def __post_init__(self) -> None:
        if self.replay:
            if self.model != "source":
                raise ValueError("only a source pool can replay captures")
            if self.gpus != 0:
                raise ValueError("a replay pool runs on CPU and sets gpus = 0")
        elif self.gpus < 1:
            raise ValueError("a non-replay pool needs at least one GPU")


class RouteConfig(Config, frozen=True):
    decode: str
    prefill: str | None = None
    model: Literal["source", "target"] | None = None
    # A handler from an extension takes over the route's requests.
    handler: str | None = None
    options: dict[str, Any] = {}


class ClusterConfig(Config, frozen=True):
    name: str
    gpu: GPU
    pools: Annotated[dict[str, Pool], Meta(min_length=1)]
    routes: Annotated[dict[str, RouteConfig], Meta(min_length=1)]

    def __post_init__(self) -> None:
        for name, route in self.routes.items():
            unknown = {route.decode, route.prefill} - {None, *self.pools}
            if unknown:
                raise ValueError(f"routes.{name} names unknown pools {sorted(unknown)}")
            both = self.pools[route.decode].model == "both"
            if route.prefill is None and both != (route.model is not None):
                raise ValueError(
                    f"routes.{name}: a native route names its model on a pool holding both, only"
                )
            if route.prefill is not None and route.model is not None:
                raise ValueError(f"routes.{name}: a transfer's model is its decode pool's target")
            if route.options and route.handler is None:
                raise ValueError(f"routes.{name} has options but no handler to take them")
            handlers = route_handlers()
            if route.handler is not None and route.handler not in handlers:
                known = ", ".join(sorted(handlers)) or "none"
                raise ValueError(f"routes.{name}: no handler {route.handler!r}. Handlers: {known}")
            if route.prefill is None and self.pools[route.decode].replay:
                raise ValueError(
                    f"routes.{name}: a replay pool only exports captures and can't answer natively"
                )
            if route.prefill == route.decode and not both:
                raise ValueError(
                    f"routes.{name} prefills and decodes on one pool, which must hold both models"
                )
        # Second pass: roles() relies on the route checks above.
        for name, route in self.routes.items():
            remote = route.prefill not in (None, route.decode)
            if remote and Route.TARGET not in self.roles(route.decode):
                raise ValueError(
                    f"routes.{name} decodes on pool {route.decode!r}, which prefills for others"
                )
            if route.prefill is not None and self.mapping(name) == ("target", "source"):
                raise ValueError(f"routes.{name} maps the target's cache into the source")
        # Check all routes for cycles up front so `check` catches bad configs before launch.
        edges: list[tuple[str, str]] = []
        for route in self.routes.values():
            if route.prefill is not None and route.prefill != route.decode:
                edges.append((route.prefill, route.decode))
        check_acyclic(edges)

    @property
    def gpus(self) -> int:
        return sum(pool.gpus for pool in self.pools.values())

    @property
    def has_replay(self) -> bool:
        return any(pool.replay for pool in self.pools.values())

    def uses_replay(self, routes: Sequence[str] | None = None) -> bool:
        return any(self.pools[pool].replay for pool in self.used_pools(routes))

    # Unset optional fields stay out, so new defaults leave old identities alone.
    @property
    def identity(self) -> str:
        pools = {
            name: {
                key: value
                for key, value in msgspec.to_builtins(pool).items()
                if not (key == "replay" and not value)
            }
            for name, pool in self.pools.items()
        }
        routes: dict[str, dict[str, Any]] = {}
        for name, route in self.routes.items():
            fields = msgspec.to_builtins(route)
            routes[name] = {key: value for key, value in fields.items() if value not in (None, {})}
        return msgspec.json.encode({"pools": pools, "routes": routes}).decode()

    # A pool that prefills for another takes Route.SOURCE even for the target model (split).
    def roles(self, pool: str) -> dict[Route, str]:
        model = self.pools[pool].model
        if model == "both":
            return {Route.SOURCE: "source", Route.TARGET: "target"}
        exports = any(r.prefill == pool and r.decode != pool for r in self.routes.values())
        role = Route.SOURCE if exports else Route.TARGET
        return {role: model}

    def relay_route(self, name: str) -> Route:
        route = self.routes[name]
        if route.prefill is not None:
            return Route.TRANSFER
        roles = self.roles(route.decode)
        if route.model is not None:
            return next(role for role, model in roles.items() if model == route.model)
        return next(iter(roles))

    def answering(self, name: str) -> str:
        route = self.routes[name]
        role = Route.TARGET if route.prefill is not None else self.relay_route(name)
        return self.roles(route.decode)[role]

    def mapping(self, name: str) -> tuple[str, str]:
        route = self.routes[name]
        assert route.prefill is not None
        return self.roles(route.prefill)[Route.SOURCE], self.roles(route.decode)[Route.TARGET]

    def maps(self, name: str) -> bool:
        return self.routes[name].prefill is not None and len(set(self.mapping(name))) == 2

    def used_pools(self, routes: Sequence[str] | None = None) -> set[str]:
        if not routes:
            return set(self.pools)
        pools: set[str] = set()
        for name in routes:
            route = self.routes.get(name)
            if route is None:
                return set(self.pools)
            pools.add(route.decode)
            if route.prefill is not None:
                pools.add(route.prefill)
        return pools

    def route_gpus(self, *routes: str) -> int:
        return sum(self.pools[pool].gpus for pool in self.used_pools(routes))

    def validate(self, pair: Pair, routes: Sequence[str]) -> None:
        unknown = [route for route in routes if route not in self.routes]
        if unknown:
            raise ValueError(f"{self.name} has no routes {unknown}: {', '.join(self.routes)}")
        external = pair.source.external_source
        if external is None:
            if self.has_replay:
                raise ValueError(f"{self.name}: a replay pool requires an external source")
            return
        # Decode pools use one cache unpacker, so they can't mix external and dense prefill.
        unpackers: dict[str, set[bool]] = {}
        for route in routes:
            spec = self.routes[route]
            if spec.prefill is None or spec.prefill == spec.decode:
                continue
            exporter = self.mapping(route)[0]
            unpackers.setdefault(spec.decode, set()).add(exporter == "source")
        for pool_name, kinds in unpackers.items():
            if len(kinds) > 1:
                raise ValueError(
                    f"{pool_name}: a decode pool can't mix transfers from an external source and a"
                    " dense prefill pool"
                )
        for pool_name, pool in self.pools.items():
            if pool.model == "both":
                raise ValueError(
                    f"{pool_name}: an external source runs in its own image, sharing no GPU"
                )
            if pool.model == "source" and not pool.replay and pool.gpus % external.gpus != 0:
                raise ValueError(
                    f"{pool_name}: {pair.source.external} runs in {external.gpus}-GPU replicas"
                )


def load_cluster(name: str) -> ClusterConfig:
    return load_config(ClusterConfig, "cluster", name)
