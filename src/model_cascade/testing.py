"""A provider that needs no network, for tests and offline examples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from model_cascade.errors import ProviderError
from model_cascade.types import Completion


class ScriptedProvider:
    """Plays back prepared answers and errors, in order, for each model.

    `calls` lists every call as `(model, prompt)`. A call beyond the end of the script raises
    `AssertionError`, which the cascade does not catch.
    """

    def __init__(self, script: Mapping[str, Sequence[Completion | ProviderError]]) -> None:
        self._script = {model: iter(items) for model, items in script.items()}
        self.calls: list[tuple[str, str]] = []

    async def complete(
        self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
    ) -> Completion:
        self.calls.append((model, prompt))
        item = next(self._script.get(model, iter(())), None)
        if item is None:
            raise AssertionError(f"No scripted answer left for model '{model}'")
        if isinstance(item, ProviderError):
            raise item
        return item
