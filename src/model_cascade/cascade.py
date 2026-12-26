"""Runs a task through its ordered steps until one returns valid data."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from model_cascade.errors import CascadeExhausted, ProviderError, RateLimited, Rejected
from model_cascade.types import Attempt, Completion, Outcome, Provider, Result, Route, Step

_MAX_PROBLEMS = 5
_CODE_FENCE = re.compile(r"```[\w-]*[ \t]*\r?\n(.*)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class _InvalidAnswer:
    """An answer that failed validation, kept to build the repair prompt."""

    text: str
    error: str


class Cascade:
    """Tries the models of a route in order and returns the first valid answer.

    One instance can serve concurrent tasks. They share cooldowns, so a rate limit found by one
    task is respected by the others.
    """

    def __init__(
        self,
        providers: Mapping[str, Provider],
        routes: Mapping[str, Route],
        *,
        default_cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Raise `ValueError` if a route uses a provider that is not in `providers`."""
        # Copied so that later changes by the caller cannot bypass the check below.
        self._providers = dict(providers)
        self._routes = dict(routes)
        self._default_cooldown_s = default_cooldown_s
        self._clock = clock
        self._cooldown_ends: dict[tuple[str, str], float] = {}

        for task, route in self._routes.items():
            for step in route.steps:
                if step.provider not in self._providers:
                    raise ValueError(f"Route '{task}' uses unknown provider '{step.provider}'")

    async def run[T: BaseModel](self, task: str, prompt: str, schema: type[T]) -> Result[T]:
        """Return the first answer that validates against `schema`.

        The prompt is sent as given, so it must describe the expected JSON. Raise `ValueError` for
        an unknown task and `CascadeExhausted` when no step produces a valid answer.
        """
        route = self._routes.get(task)
        if route is None:
            raise ValueError(f"Unknown task '{task}'")

        attempts: list[Attempt] = []
        for step in route.steps:
            value = await self._run_step(step, route, prompt, schema, attempts)
            if value is not None:
                return Result(
                    value=value,
                    provider=step.provider,
                    model=step.model,
                    cost_usd=_spent(attempts),
                    attempts=tuple(attempts),
                )
        raise CascadeExhausted(task, attempts)

    async def _run_step[T: BaseModel](
        self, step: Step, route: Route, prompt: str, schema: type[T], attempts: list[Attempt]
    ) -> T | None:
        """Call one model, with a single repair if its answer is invalid."""
        answer = await self._attempt(step, route, prompt, schema, attempts)
        if isinstance(answer, _InvalidAnswer):
            repair = _repair_prompt(prompt, answer)
            answer = await self._attempt(step, route, repair, schema, attempts, is_repair=True)
        return None if isinstance(answer, _InvalidAnswer) else answer

    async def _attempt[T: BaseModel](
        self,
        step: Step,
        route: Route,
        prompt: str,
        schema: type[T],
        attempts: list[Attempt],
        *,
        is_repair: bool = False,
    ) -> T | _InvalidAnswer | None:
        """Make at most one call and add exactly one line to the trace.

        Return `None` when the step was skipped or the provider failed.
        """

        def record(
            outcome: Outcome, *, latency_s: float = 0.0, cost_usd: float = 0.0, detail: str = ""
        ) -> None:
            attempts.append(
                Attempt(step.provider, step.model, outcome, latency_s, cost_usd, is_repair, detail)
            )

        if self._is_cooling_down(step):
            record(Outcome.SKIPPED_COOLDOWN)
            return None
        if _may_exceed_budget(step, route, prompt, _spent(attempts)):
            record(Outcome.SKIPPED_BUDGET)
            return None

        started = self._clock()
        try:
            completion = await self._providers[step.provider].complete(
                step.model,
                prompt,
                max_output_tokens=route.max_output_tokens,
                timeout_s=route.timeout_s,
            )
        except ProviderError as error:
            if isinstance(error, RateLimited):
                self._start_cooldown(step, error.retry_after_s)
            record(_outcome_of(error), latency_s=self._clock() - started, detail=str(error))
            return None

        latency_s = self._clock() - started
        cost_usd = _actual_cost(step, completion)
        try:
            value = schema.model_validate_json(_strip_code_fence(completion.text))
        except ValidationError as error:
            detail = _describe(error)
            record(Outcome.INVALID_OUTPUT, latency_s=latency_s, cost_usd=cost_usd, detail=detail)
            return _InvalidAnswer(completion.text, detail)
        record(Outcome.OK, latency_s=latency_s, cost_usd=cost_usd)
        return value

    def _is_cooling_down(self, step: Step) -> bool:
        ends = self._cooldown_ends.get((step.provider, step.model))
        return ends is not None and self._clock() < ends

    def _start_cooldown(self, step: Step, retry_after_s: float | None) -> None:
        duration = self._default_cooldown_s if retry_after_s is None else retry_after_s
        key = (step.provider, step.model)
        ends = self._clock() + duration
        # Concurrent calls can be limited with different delays. The longest one wins.
        self._cooldown_ends[key] = max(ends, self._cooldown_ends.get(key, ends))


def _spent(attempts: list[Attempt]) -> float:
    return sum((attempt.cost_usd for attempt in attempts), 0.0)


def _cost(step: Step, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * step.input_price + output_tokens * step.output_price) / 1_000_000


def _actual_cost(step: Step, completion: Completion) -> float:
    return _cost(step, completion.input_tokens, completion.output_tokens)


def _may_exceed_budget(step: Step, route: Route, prompt: str, spent_usd: float) -> bool:
    if route.max_cost_usd is None:
        return False
    # A token covers at least one byte, so the byte count is a tokenizer-free upper bound.
    worst_case = _cost(step, len(prompt.encode()), route.max_output_tokens)
    return spent_usd + worst_case > route.max_cost_usd


def _outcome_of(error: ProviderError) -> Outcome:
    if isinstance(error, RateLimited):
        return Outcome.RATE_LIMITED
    if isinstance(error, Rejected):
        return Outcome.REJECTED
    return Outcome.UNAVAILABLE


def _strip_code_fence(text: str) -> str:
    """Remove a code fence only when it wraps the whole answer."""
    text = text.strip()
    fenced = _CODE_FENCE.fullmatch(text)
    return fenced.group(1) if fenced else text


def _describe(error: ValidationError) -> str:
    """List the first problems without repeating the answer, which may hold private data."""
    problems = error.errors(include_url=False, include_context=False, include_input=False)
    lines: list[str] = []
    for problem in problems[:_MAX_PROBLEMS]:
        path = problem["loc"]
        if problem["type"] == "extra_forbidden":
            path = path[:-1]  # The last part is a field name invented by the model.
        lines.append(f"{'.'.join(map(str, path)) or 'answer'}: {problem['msg']}")
    if len(problems) > _MAX_PROBLEMS:
        lines.append(f"and {len(problems) - _MAX_PROBLEMS} more")
    return "; ".join(lines)


def _repair_prompt(prompt: str, answer: _InvalidAnswer) -> str:
    return (
        f"{prompt}\n\n"
        f"Your previous answer was not valid.\n\n"
        f"Previous answer:\n{answer.text}\n\n"
        f"Validation errors:\n{answer.error}\n\n"
        f"Reply with the corrected JSON only."
    )
