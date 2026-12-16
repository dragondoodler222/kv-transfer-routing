from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from experiments.question_routing import frontiers
from experiments.question_routing.frontiers import measured_costs
from kvrelay.routes import Route


def _priced() -> tuple[Any, pl.DataFrame]:
    context = SimpleNamespace()
    table = pl.DataFrame(
        {
            "task": ["mmlu", "gsm8k_cot"],
            "group": ["mmlu:a", "gsm8k_cot:1"],
            "requests": [4, 1],
            "prompt_tokens": [900, 1500],
            "transferred": [880.0, 1400.0],
            "scored": [4, 0],
            "generated:stay": [0, 200],
            "generated:transfer": [0, 170],
            "generated:handoff": [0, 180],
            "generated:recompute": [0, 150],
            "transferred:transfer": [880.0, 1400.0],
            "transferred:handoff": [800.0, 1200.0],
        }
    )
    return context, table


# Recompute adds the source's prefill of the transferable prompt; a handoff pays the transfer
# route's rates on its own tokens and the target's prefill of the question it computes.
def test_measured_costs_price_handoffs_from_the_transfer_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rates = {Route.SOURCE: (1.0, 10.0), Route.TRANSFER: (2.0, 20.0), Route.TARGET: (3.0, 30.0)}
    monkeypatch.setattr(frontiers, "_rates", lambda context, cluster, route: rates[route])
    context, table = _priced()
    _, actual = measured_costs(context, table, "cluster")
    prefilled = np.array([4 * 900 + 4, 1500])
    np.testing.assert_allclose(actual["cost:stay"], prefilled + 10 * np.array([0, 200]))
    np.testing.assert_allclose(
        actual["cost:recompute"],
        3 * prefilled + 30 * np.array([0, 150]) + np.array([4 * 880, 1400]),
    )
    question = np.array([4 * 80, 200])
    np.testing.assert_allclose(
        actual["cost:handoff"], 2 * prefilled + 20 * np.array([0, 180]) + 3 * question
    )
