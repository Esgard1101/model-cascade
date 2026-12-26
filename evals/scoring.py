"""Pure scoring functions for the order task."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from evals.orders import Order

FIELDS = ("items", "delivery", "needs_human")


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """One case as it ran. `actual` is None when no model produced a valid order."""

    case_id: str
    expected: Order
    actual: Order | None
    cost_usd: float
    latency_s: float
    used_fallback: bool


@dataclass(frozen=True, slots=True)
class Summary:
    """Aggregate over cases. Rates and latency are None when there are no cases."""

    cases: int
    failures: int
    exact_match_rate: float | None
    field_accuracy: dict[str, float | None]
    total_cost_usd: float
    median_latency_s: float | None
    fallback_rate: float | None


def _same_items(expected: Order, actual: Order) -> bool:
    # The schema forbids repeated products, so a mapping by id loses nothing.
    want = {item.product_id: item.quantity for item in expected.items}
    got = {item.product_id: item.quantity for item in actual.items}
    return want.keys() == got.keys() and all(math.isclose(want[key], got[key]) for key in want)


def field_matches(expected: Order, actual: Order | None) -> dict[str, bool]:
    """Compare field by field, ignoring item order. A missing answer matches nothing."""
    if actual is None:
        return dict.fromkeys(FIELDS, False)
    return {
        "items": _same_items(expected, actual),
        "delivery": expected.delivery == actual.delivery,
        "needs_human": expected.needs_human == actual.needs_human,
    }


def exact_match(expected: Order, actual: Order | None) -> bool:
    return all(field_matches(expected, actual).values())


def summarize(outcomes: Sequence[CaseOutcome]) -> Summary:
    """Aggregate outcomes. Failed cases stay in every denominator and count as wrong."""
    total = len(outcomes)
    matches = [field_matches(o.expected, o.actual) for o in outcomes]

    def rate(hits: int) -> float | None:
        return hits / total if total else None

    return Summary(
        cases=total,
        failures=sum(o.actual is None for o in outcomes),
        exact_match_rate=rate(sum(all(m.values()) for m in matches)),
        field_accuracy={name: rate(sum(m[name] for m in matches)) for name in FIELDS},
        total_cost_usd=math.fsum(o.cost_usd for o in outcomes),
        median_latency_s=median(o.latency_s for o in outcomes) if outcomes else None,
        fallback_rate=rate(sum(o.used_fallback for o in outcomes)),
    )
