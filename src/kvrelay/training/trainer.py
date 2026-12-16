# Single-pass AdamW training loop with fp32 master weights, cosine LR decay, and best checkpointing.

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class ParamGroup:
    params: list[nn.Parameter]
    lr: float
    warmup: int
    weight_decay: float = 0.0


def _cosine_rate(step: int, steps: int, warmup: int) -> float:
    w = max(warmup, 1)
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w + 1) / max(1, steps - w + 1)))


@dataclass(frozen=True, slots=True)
class TrainSettings:
    batch: int
    lr: float
    warmup: int
    evals: int = 8
    # Off by default (unlike PyTorch's 0.01).
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if min(self.batch, self.evals) < 1 or self.warmup < 0:
            raise ValueError(f"training settings must be positive: {self}")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError(f"lr must be finite and positive, got {self.lr}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError(f"weight_decay must be finite and at least 0, got {self.weight_decay}")

    # Kept instead of transformers' cosine warmup because theirs starts step 0 at lr=0, and
    # switching would shift refits of saved recipes. warmup=0 behaves like 1.
    def rate(self, step: int, steps: int) -> float:
        return _cosine_rate(step, steps, self.warmup)


# Keeps an fp32 master copy of every bf16 trainable parameter for AdamW.
# bf16 has only 7 mantissa bits (step size ~0.008 near 1.0), so small updates like lr=1e-5 * grad
# round to zero if applied directly to bf16 weights. Storing fp32 masters lets forward/backward
# run in fast bf16 (e.g. FlashAttention SDPA) while AdamW accumulates small updates accurately.
class MasterWeights:
    def __init__(self) -> None:
        self._pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def register(self, params: list[nn.Parameter]) -> list[nn.Parameter]:
        optimizer_params: list[nn.Parameter] = []
        for param in params:
            if param.dtype == torch.bfloat16:
                master = nn.Parameter(param.detach().float().clone())
                self._pairs.append((param, master))
                optimizer_params.append(master)
            else:
                optimizer_params.append(param)
        return optimizer_params

    def copy_grads_to_masters(self) -> None:
        for model_param, master in self._pairs:
            master.grad = None if model_param.grad is None else model_param.grad.float()
            model_param.grad = None

    def copy_masters_to_model(self) -> None:
        with torch.no_grad():
            for model_param, master in self._pairs:
                model_param.copy_(master)

    def zero_model_grads(self) -> None:
        for model_param, _ in self._pairs:
            model_param.grad = None


def _resolve_order(count: int, batch_order: Sequence[int] | None) -> list[int]:
    if batch_order is None:
        perm = torch.randperm(count, generator=torch.Generator().manual_seed(0))
        return [int(i) for i in perm]
    order = list(batch_order)
    if len(order) != count:
        raise ValueError(f"batch_order length ({len(order)}) must match examples ({count})")
    return order


def _eval_steps(steps: int, evals: int, max_steps: int | None) -> set[int]:
    checks = {round(k * steps / evals) for k in range(1, evals + 1)}
    if max_steps is not None:
        checks.add(min(steps, max_steps))
    checks.discard(0)
    return checks


# Runs one epoch of AdamW with micro-batch gradient accumulation (`parts`). When `evaluate` is
# given, tracks the lowest-scoring held-out checkpoint on CPU and restores it at the end.
def train[T](
    module: nn.Module,
    loss: Callable[[Sequence[T]], Float[Tensor, ""]],
    examples: Sequence[T],
    held_out: Sequence[T],
    settings: TrainSettings,
    log: Callable[[str], None] = print,
    parts: Callable[[Sequence[T]], list[Sequence[T]]] = lambda batch: [batch],
    evaluate: Callable[[Sequence[T]], tuple[float, float]] | None = None,
    *,
    param_groups: Sequence[ParamGroup] | None = None,
    batch_order: Sequence[int] | None = None,
    on_check: Callable[[int], dict[str, float]] | None = None,
    max_steps: int | None = None,
) -> tuple[float, list[dict[str, int | float]]]:
    steps = len(examples) // settings.batch
    if steps == 0 or not held_out:
        raise ValueError("training needs a batch of examples and held-out examples")
    if max_steps is None and max(settings.warmup, 1) >= steps:
        raise ValueError(f"warmup of {settings.warmup} steps leaves none of the {steps} to decay")

    groups = (
        [
            ParamGroup(
                [p for p in module.parameters() if p.requires_grad],
                settings.lr,
                settings.warmup,
                settings.weight_decay,
            )
        ]
        if param_groups is None
        else list(param_groups)
    )
    if max_steps is None:
        for group in groups:
            if max(group.warmup, 1) >= steps:
                raise ValueError(
                    f"group warmup of {group.warmup} steps leaves none of the {steps} to decay"
                )

    masters = MasterWeights()
    registered = [(masters.register(group.params), group) for group in groups]
    all_params = [param for group_params, _ in registered for param in group_params]
    opt_groups = [
        {"params": group_params, "lr": group.lr, "weight_decay": group.weight_decay}
        for group_params, group in registered
    ]
    optimizer = torch.optim.AdamW(opt_groups)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        [lambda step, w=group.warmup: _cosine_rate(step, steps, w) for group in groups],
    )

    order = _resolve_order(len(examples), batch_order)
    run_steps = steps if max_steps is None else min(steps, max_steps)
    checks = _eval_steps(steps, settings.evals, max_steps)

    def split(batch: Sequence[T]) -> list[Sequence[T]]:
        pieces = parts(batch)
        if any(not piece for piece in pieces) or sum(map(len, pieces)) != len(batch):
            raise ValueError("parts must split a batch into nonempty pieces")
        return pieces

    # Python 3.12's compensated sum keeps held-out metrics reproducible across refits.
    def held_out_check() -> tuple[float, float | None]:
        loss_total, score_total = 0.0, 0.0
        with torch.no_grad():
            for start in range(0, len(held_out), settings.batch):
                batch = held_out[start : start + settings.batch]
                if evaluate is None:
                    loss_total += sum(loss(part).item() * len(part) for part in split(batch))
                else:
                    measured = [(evaluate(part), len(part)) for part in split(batch)]
                    loss_total += sum(vals[0] * size for vals, size in measured)
                    score_total += sum(vals[1] * size for vals, size in measured)
        scored = None if evaluate is None else score_total / len(held_out)
        return loss_total / len(held_out), scored

    # Best checkpoint snapshots only trainable parameters on CPU, reusing its buffers in place so
    # full-model fine-tuning doesn't hold frozen weights or two simultaneous CPU copies.
    snapshot_params = list(dict.fromkeys(p for group in groups for p in group.params))
    best: tuple[dict[str, int | float], list[Tensor]] | None = None

    def record_checkpoint(
        step: int,
        held: float,
        scored: float | None,
        train_loss: float | None = None,
        grad_norm: float | None = None,
    ) -> dict[str, int | float]:
        nonlocal best
        entry: dict[str, int | float] = {"step": step}
        if train_loss is not None:
            entry["train"] = train_loss
        if grad_norm is not None:
            entry["grad_norm"] = grad_norm
        entry["held_out"] = held
        extra = on_check(step) if on_check is not None else {}
        entry.update(extra)
        scored_text = ""
        if scored is not None:
            entry["score"] = scored
            if best is None:
                best = (entry, [p.detach().to("cpu", copy=True) for p in snapshot_params])
            elif _better(scored, best[0]["score"]):
                for buf, p in zip(best[1], snapshot_params, strict=True):
                    buf.copy_(p.detach())
                best = (entry, best[1])
            scored_text = f", score {scored:.4f}"
        extra_text = "".join(f", {k} {v:.4f}" for k, v in extra.items())
        train_text = "" if train_loss is None else f"train loss {train_loss:.4f}, "
        log(
            f"step {step} of {steps}: {train_text}held-out loss {held:.4f}{scored_text}{extra_text}"
        )
        return entry

    initial_loss, initial_score = held_out_check()
    history = [record_checkpoint(0, initial_loss, initial_score)]

    # Clear any stale gradients left by the caller.
    optimizer.zero_grad()
    masters.zero_model_grads()

    for step in range(1, run_steps + 1):
        batch = [examples[i] for i in order[(step - 1) * settings.batch : step * settings.batch]]
        # Keep micro-batch losses on GPU to avoid per-step host syncs, reading them only at evals.
        pieces: list[Tensor] = []
        for part in split(batch):
            piece = loss(part) * (len(part) / len(batch))
            piece.backward()  # pyright: ignore[reportUnknownMemberType]
            pieces.append(piece.detach())
        masters.copy_grads_to_masters()
        norm = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]
        schedule.step()
        masters.copy_masters_to_model()
        optimizer.zero_grad()

        if step in checks:
            train_loss = sum(piece.item() for piece in pieces)
            held, check_score = held_out_check()
            history.append(record_checkpoint(step, held, check_score, train_loss, norm.item()))

    if best is None:
        return history[-1]["held_out"], history
    entry, state = best
    with torch.no_grad():
        for param, saved in zip(snapshot_params, state, strict=True):
            param.copy_(saved)
    log(f"kept step {entry['step']}, score {entry['score']:.4f}")
    return entry["held_out"], history


def _better(score: float, best: float) -> bool:
    if math.isnan(best):
        return not math.isnan(score)
    return score < best
