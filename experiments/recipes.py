# Mapper recipe schemas (configs/mappers/*.toml), canonical names, artifact paths, and saved-file
# identity verification. Names and metadata() are pinned by test_recipes.py because any change
# invalidates saved fits and captures.

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NoReturn

from msgspec import Meta
from msgspec.structs import replace

from experiments.config import (
    ARTIFACTS,
    Config,
    Count,
    PositiveFloat,
    PositiveInt,
    parse,
    read_config,
)
from experiments.data.corpora import corpus, data_identity
from kvrelay.corpus import Corpus, shared_streams
from kvrelay.files import IdentityError, check_identity, safetensors_metadata
from kvrelay.routes import Route

if TYPE_CHECKING:
    import torch

    from experiments.config import Model
    from experiments.context import Context
    from kvrelay.mappers.ridge import RidgeMapper

FIT = "fit"
HELD_OUT = 1000
# Held-out KL prompts affect only the report, so they stay out of mapper metadata.
KL_HELD_OUT, EVALS = 100, 8


# select="first-token" picks lowest first-token KL; select="loss" picks lowest held-out KL.
# weight_decay (default 0.0) stays in identity to reject older fits trained with PyTorch's 0.01.
class Residual(Config, frozen=True):
    rank: PositiveInt
    data: str | list[str]
    tokens: PositiveInt
    new_tokens: PositiveInt
    batch: PositiveInt
    lr: PositiveFloat
    warmup: Count
    select: Literal["end", "first-token", "loss"] = "end"
    weight_decay: Annotated[float, Meta(ge=0)] = 0.0
    native: bool = False
    handoff: Literal["none", "mixed"] = "none"
    key_norm: bool = False
    train_bias: bool = False
    stratify: bool = False
    cache_teacher: bool = False
    source_train: Literal["frozen", "attn", "full"] = "frozen"
    source_lr: PositiveFloat | None = None
    source_warmup: Count | None = None
    source_weight_decay: Annotated[float, Meta(ge=0)] = 0.0
    teacher: Literal["target", "source"] = "target"
    target_train: Literal["frozen", "attn", "full"] = "frozen"
    target_lr: PositiveFloat | None = None
    target_warmup: Count | None = None
    target_weight_decay: Annotated[float, Meta(ge=0)] = 0.0
    native_share: Annotated[float, Meta(gt=0, lt=1)] | None = None

    def __post_init__(self) -> None:
        if self.data != "base":
            corpus(self.data)
        if self.teacher == "source" and not self.cache_teacher:
            raise ValueError("teacher='source' requires cache_teacher=true")
        if self.key_norm and self.target_train != "frozen":
            raise ValueError("key_norm=true requires target_train='frozen'")
        for role in ("source", "target"):
            mode = getattr(self, f"{role}_train")
            lr = getattr(self, f"{role}_lr")
            warmup = getattr(self, f"{role}_warmup")
            weight_decay = getattr(self, f"{role}_weight_decay")
            if mode == "frozen":
                if lr is not None or warmup is not None or weight_decay != 0.0:
                    raise ValueError(f"{role}_* training fields require {role}_train != 'frozen'")
            else:
                if role == "target" and not self.cache_teacher:
                    raise ValueError("target_train != 'frozen' requires cache_teacher=true")
                if lr is None:
                    raise ValueError(f"{role}_train={mode!r} requires {role}_lr")
        if self.native_share is not None and (self.source_train == "frozen") == (
            self.target_train == "frozen"
        ):
            raise ValueError("native_share requires exactly one of source_train and target_train")

    def effective_warmup(self, role: Literal["source", "target"]) -> int:
        explicit = getattr(self, f"{role}_warmup")
        return self.warmup * 2 if explicit is None else explicit

    @property
    def evals(self) -> int:
        return EVALS if self.select == "end" else EVALS * 2


# With solve="recolor", lam only selects the k source layers.
class Recipe(Config, frozen=True):
    data: str | list[str]
    k: PositiveInt
    lam: PositiveFloat
    stride: PositiveInt
    tokens: PositiveInt
    solve: Literal["ridge", "recolor"] = "ridge"
    residual: Residual | None = None

    def __post_init__(self) -> None:
        corpus(self.data)
        if self.shares_base and self.residual is not None and self.residual.tokens > self.tokens:
            raise ValueError(
                f'a KL update with data = "base" trains on at most the base\'s {self.tokens} '
                f"tokens, not {self.residual.tokens}"
            )
        # Reject a different KL corpus that shares an unpooled dataset with the base (it would read
        # the base's held-out items from the start; pooled datasets isolate held-out items safely).
        if self.residual is not None and not self.shares_base and not self.after_base:
            shared = shared_streams(self.kl_corpus, self.corpus)
            if shared:
                raise ValueError(
                    f"the KL data reads {sorted(shared)} like the base's data without being the"
                    " same corpus, and it would train on the base's held-out items. Use data ="
                    ' "base", the base\'s corpus, or a corpus with no dataset in common'
                )

    @property
    def corpus(self) -> Corpus:
        return corpus(self.data)

    @property
    def base(self) -> "Recipe":
        return replace(self, residual=None)

    @property
    def kl_corpus(self) -> Corpus:
        assert self.residual is not None
        return self.corpus if self.shares_base else corpus(self.residual.data)

    @property
    def shares_base(self) -> bool:
        return self.residual is not None and self.residual.data == "base"

    @property
    def after_base(self) -> bool:
        if self.residual is None or self.shares_base:
            return False
        data = self.kl_corpus
        return (data.name, data.metadata()) == (self.corpus.name, self.corpus.metadata())

    @property
    def name(self) -> str:
        settings = f"k{self.k}-lam{self.lam}-stride{self.stride}-tokens{_count(self.tokens)}"
        name = f"{self.solve}-{self.corpus.name}-{settings}"
        residual = self.residual
        if residual is None:
            return name
        data = "base" if self.shares_base else self.kl_corpus.name
        best = "" if residual.select == "end" else f"-best-{residual.select}"
        knorm = "-knorm" if residual.key_norm else ""
        bias = "-bias" if residual.train_bias else ""
        qh = f"-qh-{residual.handoff}" if residual.handoff != "none" else ""
        src = "" if residual.source_train == "frozen" else f"-src-{residual.source_train}"
        tchr = "-tchr-src" if residual.teacher == "source" else ""
        tgt = "" if residual.target_train == "frozen" else f"-tgt-{residual.target_train}"
        share = residual.native_share
        native = "" if share is None else f"-native{share:g}"
        return (
            f"{name}-kl-r{residual.rank}-{data}-tokens{_count(residual.tokens)}"
            f"{best}{knorm}{bias}{qh}{src}{tchr}{tgt}{native}"
        )

    # Roles whose weights this recipe trains with the mapper, source first.
    @property
    def trained_roles(self) -> tuple[Route, ...]:
        residual = self.residual
        if residual is None:
            return ()
        roles: list[Route] = []
        if residual.source_train != "frozen":
            roles.append(Route.SOURCE)
        if residual.target_train != "frozen":
            roles.append(Route.TARGET)
        return tuple(roles)

    def teacher_model(self, context: "Context") -> "Model":
        if self.residual is not None and self.residual.teacher == "source":
            return context.pair.source
        return context.pair.target

    def metadata(self) -> dict[str, str]:
        residual = self.residual
        if residual is not None:
            schedule = "one pass, linear warmup then cosine decay to zero, keep the end"
            if residual.select == "first-token":
                schedule = (
                    "one pass, linear warmup then cosine decay to zero, keep the best of "
                    f"{residual.evals} held-out checks and the start by first continuation token KL"
                )
            elif residual.select == "loss":
                schedule = (
                    "one pass, linear warmup then cosine decay to zero, keep the best of "
                    f"{residual.evals} held-out checks and the start by held-out KL"
                )
            settings = {
                "new_tokens": str(residual.new_tokens),
                "batch": str(residual.batch),
                "lr": str(residual.lr),
                "warmup": str(residual.warmup),
                "schedule": schedule,
                "weight_decay": str(residual.weight_decay),
            }
            if residual.native:
                settings["native"] = "the chat suffix of chat prompts, else the last token"
            if residual.handoff != "none":
                settings["handoff"] = "mixed 50/50 full-prompt and question/tail native suffix"
            if residual.key_norm:
                settings["key_norm"] = "the target's, over weights at least a tenth of the median"
            if residual.train_bias:
                settings["train_bias"] = "true"
            if residual.stratify:
                settings["stratify"] = "length buckets (<=4k, 4k-16k, >16k)"
            for role in ("source", "target"):
                mode = getattr(residual, f"{role}_train")
                if mode != "frozen":
                    settings[f"{role}_train"] = mode
                    settings[f"{role}_lr"] = str(getattr(residual, f"{role}_lr"))
                    settings[f"{role}_warmup"] = str(residual.effective_warmup(role))
                    if wd := getattr(residual, f"{role}_weight_decay"):
                        settings[f"{role}_weight_decay"] = str(wd)
            if residual.teacher != "target":
                settings["teacher"] = residual.teacher
            if residual.native_share is not None:
                settings["native_share"] = (
                    f"{residual.native_share:g} of training prompts read whole by the trained"
                    " model, by KL to its stock self"
                )
            if self.after_base:
                settings["data.after"] = "the base ridge's training and held-out prompts"
            if self.shares_base:
                settings["data.prompts"] = "the base ridge's own training and held-out prompts"
            return (
                {f"base.{key}": value for key, value in self.base.metadata().items()}
                | data_identity(self.kl_corpus)
                | settings
            )
        # Keep `"features": "kv"` in metadata for compatibility with saved Ridge/Recolor mappers.
        return self.corpus.metadata() | {"solve": self.solve, "features": "kv"}

    def path(self, context: "Context") -> Path:
        return context.output(ARTIFACTS, "mappers", context.models, self.name, ".safetensors")

    def source_path(self, context: "Context") -> Path:
        return context.output(ARTIFACTS, "sources", context.models, self.name)

    def target_path(self, context: "Context") -> Path:
        return context.output(ARTIFACTS, "targets", context.models, self.name)

    def _trained_model_path(self, context: "Context", directory: Path, device: bool = True) -> Path:
        weights = directory / "model.safetensors"
        if not weights.exists():
            unfit(context)
        mapper_fit = self.fit_id(context, device)
        saved = safetensors_metadata(weights)
        check_identity(weights, saved, self.identity(context, device))
        if saved.get(FIT) != mapper_fit:
            raise IdentityError(
                f"{weights} fit {saved.get(FIT)!r} does not match mapper fit {mapper_fit!r}"
            )
        return directory

    # The role's weights: trained ones if this recipe trains them, else the stock model's.
    def model_path(self, context: "Context", role: Route, device: bool = True) -> Path:
        source = role == Route.SOURCE
        if role not in self.trained_roles:
            return context.path(context.pair.source if source else context.pair.target)
        weights = self.source_path(context) if source else self.target_path(context)
        return self._trained_model_path(context, weights, device)

    def identity(self, context: "Context", device: bool = True) -> dict[str, str]:
        return context.identity(context.models, self, device)

    def fit_id(self, context: "Context", device: bool = True) -> str | None:
        path = self.path(context)
        if not path.exists():
            return None
        metadata = self._checked_metadata(context, device)
        if FIT not in metadata:
            raise IdentityError(f"{path} has no fit id. Only experiments/fit.py saves mappers.")
        return metadata[FIT]

    def _checked_metadata(self, context: "Context", device: bool = True) -> dict[str, str]:
        if self.residual is not None and self.base.path(context).exists():
            self.base._checked_metadata(context, device)
        path = self.path(context)
        metadata = safetensors_metadata(path)
        check_identity(path, metadata, self.identity(context, device))
        return metadata

    def saved(self, context: "Context", device: bool = True) -> Path:
        path = self.path(context)
        if not path.exists():
            unfit(context)
        self._checked_metadata(context, device)
        return path

    def load(self, context: "Context", dtype: "torch.dtype | None" = None) -> "RidgeMapper":
        import torch

        from kvrelay.mappers.ridge import RidgeMapper

        path = self.saved(context)
        return RidgeMapper.load(path).to(torch.device("cuda"), dtype or torch.bfloat16)


def unfit(context: "Context") -> NoReturn:
    pair, mapper = context.pair.name, context.mapper_name
    raise SystemExit(
        f"{mapper} isn't fit for {pair} yet. Fit it with `make fit PAIR={pair} MAPPER={mapper}`, "
        "or leave out the transfer route (--routes source,target)."
    )


def load_mapper(name: str) -> Recipe:
    path, _, raw = read_config("mapper", name)
    kind = raw.pop("type", None)
    if kind not in ("ridge", "ridge-kl"):
        raise SystemExit(f'{path}: a mapper needs a type: "ridge" or "ridge-kl"')
    recipe = parse(Recipe, raw, path)
    if (recipe.residual is not None) != (kind == "ridge-kl"):
        raise SystemExit(
            f"{path}: a ridge-kl recipe has a [residual] table, and a ridge recipe none"
        )
    return recipe


def _count(n: int) -> str:
    for unit, size in (("M", 1_000_000), ("k", 1_000)):
        if n >= size and n % size == 0:
            return f"{n // size}{unit}"
    return str(n)
