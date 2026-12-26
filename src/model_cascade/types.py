"""Data that crosses module boundaries. Everything here is immutable."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel


def _is_amount(value: float) -> bool:
    return math.isfinite(value) and value >= 0


class Outcome(StrEnum):
    """What happened in one attempt."""

    OK = "ok"
    RATE_LIMITED = "rate_limited"
    UNAVAILABLE = "unavailable"
    REJECTED = "rejected"
    INVALID_OUTPUT = "invalid_output"
    SKIPPED_COOLDOWN = "skipped_cooldown"
    SKIPPED_BUDGET = "skipped_budget"


@dataclass(frozen=True, slots=True)
class Step:
    """One model to try. Prices are USD per million tokens and come from your configuration."""

    provider: str
    model: str
    input_price: float
    output_price: float

    def __post_init__(self) -> None:
        # A NaN or negative price would silently disable the cost limit.
        if not (_is_amount(self.input_price) and _is_amount(self.output_price)):
            raise ValueError(f"Prices of '{self.model}' must be finite and not negative")


@dataclass(frozen=True, slots=True)
class Route:
    """The ordered models for one task, plus its limits."""

    steps: tuple[Step, ...]
    max_output_tokens: int = 1024
    timeout_s: float = 30.0
    max_cost_usd: float | None = None

    def __post_init__(self) -> None:
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if not self.timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        if self.max_cost_usd is not None and not _is_amount(self.max_cost_usd):
            raise ValueError("max_cost_usd must be finite and not negative")


@dataclass(frozen=True, slots=True)
class Completion:
    """A raw provider answer."""

    text: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class Attempt:
    """One line of the trace. Skipped steps are recorded too, with zero cost."""

    provider: str
    model: str
    outcome: Outcome
    latency_s: float
    cost_usd: float
    is_repair: bool = False
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Result[T: BaseModel]:
    """A validated answer and the full path that produced it."""

    value: T
    provider: str
    model: str
    cost_usd: float
    attempts: tuple[Attempt, ...]


class Provider(Protocol):
    """Anything that can complete a prompt. Raise errors from `model_cascade.errors` only."""

    async def complete(
        self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
    ) -> Completion: ...
