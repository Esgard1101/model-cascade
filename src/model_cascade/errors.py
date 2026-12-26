"""Provider failures, split by what the cascade should do next."""

from __future__ import annotations

from collections.abc import Sequence

from model_cascade.types import Attempt


class ProviderError(Exception):
    """Base class. The cascade moves to the next step for every subclass."""


class RateLimited(ProviderError):
    """The provider asked us to slow down. The step cools down before it is used again."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class Unavailable(ProviderError):
    """Timeout, network failure or 5xx."""


class Rejected(ProviderError):
    """The provider refused the request (4xx other than 429). Repeating it there is pointless."""


class CascadeExhausted(Exception):
    """No step produced a valid answer. `attempts` explains why, step by step."""

    def __init__(self, task: str, attempts: Sequence[Attempt]) -> None:
        self.task = task
        self.attempts = tuple(attempts)
        path = ", ".join(f"{a.provider}/{a.model}={a.outcome}" for a in self.attempts)
        super().__init__(f"No model could complete '{task}': {path or 'no steps configured'}")
