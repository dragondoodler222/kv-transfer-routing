# Shared experiment context that lazily loads model snapshots, shapes, and tokenizers, builds
# canonical output paths, and enforces identity checks before reusing or overwriting saved files.

import errno
import json
from collections.abc import Collection, Mapping, Sequence
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING, cast

from experiments.config import Model, Pair, mapper_names
from experiments.provenance import git_commit
from experiments.recipes import Recipe, load_mapper
from kvrelay.files import IdentityError, format_diff, metadata_diff, write_json
from kvrelay.routes import Route

if TYPE_CHECKING:
    from kvrelay.models import ModelShape
    from kvrelay.text import ModelText


class StaleOutputError(IdentityError):
    pass


class Context:
    def __init__(self, pair: Pair, mapper_name: str | None = None, replace: bool = False) -> None:
        self.pair, self.mapper_name, self.replace = pair, mapper_name, replace
        self._replacing: set[Path] = set()
        self._shapes: dict[Model, ModelShape] = {}

    def path(self, model: Model) -> Path:
        return _snapshot(model.name, model.revision)

    def shape(self, model: Model) -> "ModelShape":
        from kvrelay.models import ModelShape

        if "shapes" in self.__dict__:
            cached = cast(tuple[ModelShape, ModelShape], self.__dict__["shapes"])
            return cached[0] if model == self.pair.source else cached[1]
        loaded = self._shapes.get(model)
        if loaded is None:
            loaded = ModelShape.load(self.file(model, "config.json").parent)
            self._shapes[model] = loaded
        return loaded

    @cached_property
    def shapes(self) -> "tuple[ModelShape, ModelShape]":
        return self.shape(self.pair.source), self.shape(self.pair.target)

    @cached_property
    def recipe(self) -> Recipe:
        if self.mapper_name is None:
            names = ", ".join(mapper_names())
            raise SystemExit(f"this needs a mapper, not none. Mappers: {names}")
        return load_mapper(self.mapper_name)

    def text(self, model: Model) -> "ModelText":
        return _model_text(model.name, model.revision)

    def file(self, model: Model, name: str) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(model.name, name, revision=model.revision))

    @property
    def commit(self) -> str:
        return git_commit()

    @property
    def models(self) -> list[Model]:
        return [self.pair.source, self.pair.target]

    def output(
        self, root: Path, kind: str, models: Sequence[Model], name: str, suffix: str = ""
    ) -> Path:
        scope = "_".join(model.short for model in models)
        return root / kind / scope / f"{name}_{self.pair.gpu.lower()}{suffix}"

    # device=False omits the GPU name so another node can validate files made on the pair's GPU.
    def identity(
        self, models: Sequence[Model], mapper: Recipe | None = None, device: bool = True
    ) -> dict[str, str]:
        identity: dict[str, str] = {}
        if models:
            identity["models"] = ",".join(model.pinned for model in models)
        identity["gpu"] = self.pair.gpu
        if device:
            identity["device"] = self.device
        if mapper is not None:
            identity["mapper"] = mapper.name
            identity |= {f"mapper.{key}": value for key, value in mapper.metadata().items()}
        return identity

    # Reuse a saved output if its settings match, refuse if they differ, or redo with --replace.
    # Captures never use this, since a new prompts file would orphan their shards.
    def replaces(
        self,
        path: Path,
        saved: Mapping[str, str],
        identity: Mapping[str, str],
        *,
        quiet: bool = False,
    ) -> bool:
        diff = metadata_diff(saved, identity)
        if not diff:
            return False
        if not self.replace:
            described = format_diff(diff)
            raise StaleOutputError(f"{path} was made with other settings:{described}")
        if not quiet and path not in self._replacing:
            self._replacing.add(path)
            described = format_diff(diff)
            print(f"replacing {path}, made with other settings:{described}", flush=True)
        return True

    # Returns True when `path` already exists with matching identity.
    def check_result(self, path: Path, identity: Mapping[str, str]) -> bool:
        if not path.exists():
            return False
        saved = json.loads(path.read_text()).get("identity", {})
        return not self.replaces(path, saved, identity)

    def write_result(
        self, path: Path, identity: Mapping[str, str], fields: Mapping[str, object]
    ) -> None:
        self.check_result(path, identity)
        write_json(path, {"identity": dict(identity), "commit": self.commit, **fields})

    # Match each dash-separated GPU token as a whole word (e.g. A100-80GB in A100-SXM4-80GB).
    @cached_property
    def device(self) -> str:
        import torch

        device = torch.cuda.get_device_name()
        words = device.lower().replace("-", " ").split()
        if any(part not in words for part in self.pair.gpu.lower().split("-")):
            raise SystemExit(f"{self.pair.name} asks for a {self.pair.gpu}, not a {device}")
        return device

    def routes(self, asked: list[Route] | None) -> list[Route]:
        if asked is not None:
            return asked
        routes = [Route.SOURCE, Route.TARGET]
        if self.mapper_name is not None:
            routes.append(Route.TRANSFER)
        if self.pair.source.external:
            routes = [route for route in routes if route != Route.SOURCE]
        return routes

    def transfer_mapper(self, routes: Collection[Route]) -> str | None:
        return self.recipe.name if Route.TRANSFER in routes else None


@cache
def _snapshot(name: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, revision=revision))


@cache
def _model_text(name: str, revision: str) -> "ModelText":
    from transformers import AutoTokenizer

    from kvrelay.text import ModelText

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    eos = _generation_eos(name, revision)
    if eos is None:
        eos = tokenizer.eos_token_id
    return ModelText(tokenizer, [eos] if isinstance(eos, int) else list(cast(list[int], eos)))


# Return None only when generation_config.json is absent; propagate fetch/offline
# failures so offline runs retry online instead of silently dropping extra EOS IDs.
def _generation_eos(name: str, revision: str) -> int | list[int] | None:
    from transformers import GenerationConfig

    try:
        config = GenerationConfig.from_pretrained(name, revision=revision)
    except OSError as error:
        if _failed_fetch(error):
            raise
        return None
    return cast(int | list[int] | None, config.eos_token_id)


# Check LocalEntryNotFoundError before EntryNotFoundError (its superclass).
def _failed_fetch(error: BaseException) -> bool:
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

    link: BaseException | None = error
    while link is not None:
        if isinstance(link, LocalEntryNotFoundError | ConnectionError | PermissionError):
            return True
        if isinstance(link, OSError) and link.errno == errno.EROFS:
            return True
        if isinstance(link, HfHubHTTPError) and not isinstance(link, EntryNotFoundError):
            return True
        link = link.__cause__ or link.__context__
    return False
