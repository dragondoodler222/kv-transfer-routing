from collections.abc import Callable, Sequence
from itertools import pairwise

import pytest
import torch
from torch import Tensor, nn

from kvrelay.training.trainer import ParamGroup, TrainSettings, train

type Parts = Callable[[Sequence[Tensor]], list[Sequence[Tensor]]]
type History = list[dict[str, int | float]]


def _problem(
    n: int, *, zero: bool = False
) -> tuple[nn.Linear, list[Tensor], Callable[[Sequence[Tensor]], Tensor]]:
    torch.manual_seed(0)
    module = nn.Linear(1, 1, bias=False)
    if zero:
        nn.init.zeros_(module.weight)
    xs = [torch.randn(1) for _ in range(n)]

    def loss(batch: Sequence[Tensor]) -> Tensor:
        x = torch.stack(list(batch))
        return (module(x) - 3 * x).square().mean()

    return module, xs, loss


def _fit(parts: Parts = lambda batch: [batch]) -> tuple[nn.Linear, float, History]:
    module, xs, loss = _problem(210)
    settings = TrainSettings(batch=4, lr=0.3, warmup=2, evals=4)
    final, history = train(module, loss, xs[:200], xs[200:], settings, lambda _: None, parts)
    assert loss(xs[200:]).item() == pytest.approx(final)
    return module, final, history


def test_lowers_the_loss_in_one_pass() -> None:
    _, final, history = _fit()
    assert [check["step"] for check in history] == [0, 12, 25, 38, 50]
    assert final < history[0]["held_out"] / 100


def test_parts_add_up_to_the_batch() -> None:
    whole, *_ = _fit()
    split, *_ = _fit(lambda batch: [p for p in (batch[:1], batch[1:3], batch[3:]) if p])
    torch.testing.assert_close(whole.weight, split.weight)


def test_warms_up_then_decays_along_a_cosine() -> None:
    settings = TrainSettings(batch=1, lr=1.0, warmup=2)
    rates = [settings.rate(step, 10) for step in range(11)]
    assert rates[:2] == [0.5, 1.0]
    assert rates[2] < 1.0
    assert rates[10] == pytest.approx(0.0)
    assert all(a > b for a, b in pairwise(rates[1:]))


def test_evaluate_runs_one_pass_per_check() -> None:
    module, xs, loss = _problem(28)
    calls = 0

    def evaluate(batch: Sequence[Tensor]) -> tuple[float, float]:
        nonlocal calls
        calls += 1
        return loss(batch).item(), module.weight.abs().item()

    settings = TrainSettings(batch=4, lr=0.1, warmup=1, evals=2)
    train(module, loss, xs[:20], xs[20:], settings, lambda _: None, evaluate=evaluate)
    assert calls == 6


def test_rejects_bad_settings_schedules_and_parts() -> None:
    for kwargs, msg in (
        ({"batch": 0, "lr": 0.1, "warmup": 0}, "positive"),
        ({"batch": 8, "lr": 0.0, "warmup": 0}, "lr"),
        ({"batch": 8, "lr": 0.1, "warmup": 0, "weight_decay": -0.01}, "weight_decay"),
    ):
        with pytest.raises(ValueError, match=msg):
            TrainSettings(**kwargs)  # type: ignore[arg-type]
    module, xs, loss = _problem(9)
    with pytest.raises(ValueError, match="none of the 2 to decay"):
        train(module, loss, xs[:8], xs[8:], TrainSettings(batch=4, lr=0.1, warmup=2))
    with pytest.raises(ValueError, match="none of the 1 to decay"):
        train(module, loss, xs[:4], xs[4:5], TrainSettings(batch=4, lr=0.1, warmup=0))
    with pytest.raises(ValueError, match="nonempty"):
        train(
            module,
            loss,
            xs[:8],
            xs[8:],
            TrainSettings(batch=4, lr=0.1, warmup=0),
            parts=lambda b: [b[:2]],
        )


def test_keeps_the_best_scoring_check() -> None:
    module, xs, loss = _problem(210, zero=True)
    settings = TrainSettings(batch=4, lr=0.3, warmup=2, evals=4)
    final, history = train(
        module,
        loss,
        xs[:200],
        xs[200:],
        settings,
        lambda _: None,
        evaluate=lambda batch: (loss(batch).item(), module.weight.abs().item()),
    )
    assert module.weight.item() == 0
    assert final == pytest.approx(history[0]["held_out"])
    assert history[-1]["score"] > history[0]["score"]


def _scored_fit(scores: list[float], stale: bool) -> nn.Linear:
    module, xs, loss = _problem(30, zero=True)
    remaining = iter(scores)
    if stale:
        module.weight.grad = torch.full_like(module.weight, 1e6)
    settings = TrainSettings(batch=8, lr=0.1, warmup=1, evals=3)
    train(
        module,
        loss,
        xs[:24],
        xs[24:],
        settings,
        lambda _: None,
        evaluate=lambda batch: (loss(batch).item(), next(remaining)),
    )
    return module


def test_nan_scores_never_count_as_best_and_stale_gradients_drop() -> None:
    scores = [float("nan"), 2.0, 1.0, 3.0]
    kept = _scored_fit(scores, stale=True)
    assert kept.weight.item() != 0
    assert torch.equal(kept.weight, _scored_fit(scores, stale=False).weight)


def test_weight_decay_is_off_by_default() -> None:
    def trained(settings: TrainSettings) -> float:
        module, xs, _ = _problem(9)
        nn.init.ones_(module.weight)
        train(
            module,
            lambda batch: (module(torch.stack(list(batch))) * 0).sum(),
            xs[:8],
            xs[8:],
            settings,
            lambda _: None,
        )
        return module.weight.item()

    assert TrainSettings(batch=2, lr=0.1, warmup=1).weight_decay == 0
    assert trained(TrainSettings(batch=2, lr=0.1, warmup=1)) == 1.0
    decayed = TrainSettings(batch=2, lr=0.1, warmup=1, weight_decay=0.5)
    expected = 1.0
    for step in range(4):
        expected *= 1 - 0.1 * decayed.rate(step, 4) * 0.5
    assert trained(decayed) == pytest.approx(expected)


def test_bf16_master_weights_and_param_groups_update_at_small_lr() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(4, 1, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    xs = [torch.ones(4, dtype=torch.bfloat16) for _ in range(120)]

    def loss(batch: Sequence[Tensor]) -> Tensor:
        x = torch.stack(list(batch))
        return (layer(x).float() - 0.0).square().mean()

    checks: list[int] = []

    def on_check(step: int) -> dict[str, float]:
        checks.append(step)
        return {"probe": float(step)}

    # Raw bf16 updates at lr=1e-3 around weight=1.0 underflow bf16 ULP (~7.8e-3) every single step,
    # whereas fp32 master weights accumulate across steps and move the bf16 weight cleanly.
    settings = TrainSettings(batch=4, lr=1e-3, warmup=2, evals=2)
    groups = [ParamGroup(list(layer.parameters()), lr=1e-3, warmup=2, weight_decay=0.0)]
    _, history = train(
        layer,
        loss,
        xs[:100],
        xs[100:],
        settings,
        lambda _: None,
        param_groups=groups,
        batch_order=list(range(100)),
        on_check=on_check,
        max_steps=20,
    )
    assert checks == [0, 12, 20]
    assert history[-1]["probe"] == 20.0
    assert layer.weight.float().mean().item() < 0.995
    with pytest.raises(ValueError, match="batch_order length"):
        train(layer, loss, xs[:100], xs[100:], settings, lambda _: None, batch_order=[0, 1])


def test_teacher_cache_and_kl_per_example_validation() -> None:
    from kvrelay.alignment import TokenAlignment
    from kvrelay.training.losses import kl_to_teacher, kl_to_teacher_per_example
    from kvrelay.training.residual_fit import FitExample, scored_mask
    from kvrelay.training.teacher_cache import TeacherCache

    hiddens = torch.randn(6, 4)
    with pytest.raises(ValueError, match="expected 3 offsets"):
        TeacherCache.from_tensors(["a", "b"], [0, 6], hiddens)
    with pytest.raises(ValueError, match="outside"):
        TeacherCache.from_tensors(["a"], [0, 7], hiddens)
    from jaxtyping import TypeCheckError

    with pytest.raises(ValueError, match="duplicate"):
        TeacherCache.from_tensors(["a", "a"], [0, 3, 6], hiddens)
    with pytest.raises((ValueError, TypeCheckError)):
        TeacherCache.from_tensors(["a"], [0, 6], hiddens, taps={0: torch.randn(4, 4)})

    torch.manual_seed(0)
    s_logits = torch.randn(3, 5, 11)
    t_logprobs = torch.log_softmax(torch.randn(3, 5, 11), dim=-1)
    mask = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
            [False, True, False, True, False],
        ]
    )
    per_ex = kl_to_teacher_per_example(s_logits, t_logprobs, mask)
    assert torch.allclose(per_ex.mean(), kl_to_teacher(s_logits, t_logprobs, mask), atol=1e-6)
    for row in range(3):
        expected = kl_to_teacher(
            s_logits[row : row + 1], t_logprobs[row : row + 1], mask[row : row + 1]
        )
        assert torch.allclose(per_ex[row], expected, atol=1e-6)

    aligned = TokenAlignment.identity([1, 2, 3], 2)
    real = torch.ones((1, 3), dtype=torch.bool)
    short_scored = FitExample([1, 2, 3], aligned, 2, continuation=[4, 5, 6], scored=[True, False])
    with pytest.raises(ValueError, match="scored mask length"):
        scored_mask([short_scored], real)
    empty_scored = FitExample(
        [1, 2, 3], aligned, 2, continuation=[4, 5, 6], scored=[False, False, False]
    )
    with pytest.raises(ValueError, match="no active tokens"):
        scored_mask([empty_scored], real)
