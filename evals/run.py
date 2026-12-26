"""Run the order cases through a cascade.

uv run python -m evals.run --offline
uv run python -m evals.run config.json --max-total-usd 0.50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evals.orders import Delivery, Order, build_prompt
from evals.scoring import CaseOutcome, Summary, exact_match, field_matches, summarize
from model_cascade import Cascade, GeminiProvider, OpenAICompatibleProvider
from model_cascade.errors import (
    CascadeExhausted,
    ProviderError,
    RateLimited,
    Rejected,
    Unavailable,
)
from model_cascade.providers import OutputLimitField
from model_cascade.testing import ScriptedProvider
from model_cascade.types import Attempt, Completion, Outcome, Provider, Route, Step

SKIPPED = {Outcome.SKIPPED_BUDGET, Outcome.SKIPPED_COOLDOWN}
CASES_PATH = Path(__file__).parent / "cases.jsonl"
REPORTS_DIR = Path(__file__).parent / "reports"
OFFLINE_NOTICE = (
    "OFFLINE: answers, errors and prices are scripted. These numbers test the harness, "
    "not the quality or cost of any model."
)


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    message: str
    expected: Order
    tags: list[str]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OpenAICompatibleConfig(_Strict):
    type: Literal["openai_compatible"]
    base_url: str = Field(pattern=r"^https?://")
    api_key_env: str
    output_limit_field: OutputLimitField = "max_completion_tokens"


class GeminiConfig(_Strict):
    type: Literal["gemini"]
    api_key_env: str


Price = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class StepConfig(_Strict):
    provider: str
    model: str
    input_price: Price
    output_price: Price


class RouteConfig(_Strict):
    steps: list[StepConfig] = Field(min_length=1)
    max_output_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=30.0, gt=0)
    max_cost_usd: Price | None = None

    def to_route(self) -> Route:
        return Route(
            steps=tuple(Step(**step.model_dump()) for step in self.steps),
            max_output_tokens=self.max_output_tokens,
            timeout_s=self.timeout_s,
            max_cost_usd=self.max_cost_usd,
        )


class Config(_Strict):
    providers: dict[str, OpenAICompatibleConfig | GeminiConfig]
    routes: dict[str, RouteConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def known_providers(self) -> Config:
        used = {step.provider for route in self.routes.values() for step in route.steps}
        if unknown := used - set(self.providers):
            raise ValueError(f"routes use unknown providers: {sorted(unknown)}")
        return self


class BudgetExceeded(Exception):
    """The next call could cross the run's ceiling. Not a ProviderError, so nothing retries it."""


@dataclass
class Budget:
    """Upper bound of what the run may have been billed, shared by every provider."""

    limit_usd: float
    prices: Mapping[tuple[str, str], tuple[float, float]]
    used_usd: float = 0.0


class BudgetedProvider:
    """Checks the worst case of each call, repairs included, before it is sent."""

    def __init__(self, name: str, inner: Provider, budget: Budget) -> None:
        self._name = name
        self._inner = inner
        self._budget = budget

    async def complete(
        self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
    ) -> Completion:
        budget = self._budget
        input_price, output_price = budget.prices[self._name, model]
        prompt_bytes = len(prompt.encode())
        worst = (prompt_bytes * input_price + max_output_tokens * output_price) / 1_000_000
        if budget.used_usd + worst > budget.limit_usd:
            raise BudgetExceeded
        try:
            answer = await self._inner.complete(
                model, prompt, max_output_tokens=max_output_tokens, timeout_s=timeout_s
            )
        except (RateLimited, Rejected):
            raise
        except ProviderError:
            # A timeout or 5xx may still be billed and reports no usage.
            budget.used_usd += worst
            raise
        budget.used_usd += (
            answer.input_tokens * input_price + answer.output_tokens * output_price
        ) / 1_000_000
        return answer


@dataclass(frozen=True)
class CaseRun:
    outcome: CaseOutcome
    tags: list[str]
    attempts: tuple[Attempt, ...]


@dataclass(frozen=True)
class RouteRun:
    route: str
    summary: Summary
    not_run: int
    cases: list[CaseRun]


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip()]


async def run_route(
    cascade: Cascade,
    name: str,
    route: Route,
    cases: Sequence[Case],
    after_case: Callable[[], None] = lambda: None,
) -> RouteRun:
    """Run cases in order. Stops early, and says so, when the budget would be exceeded."""
    first = (route.steps[0].provider, route.steps[0].model)
    runs: list[CaseRun] = []
    for case in cases:
        actual: Order | None
        started = time.perf_counter()
        try:
            result = await cascade.run(name, build_prompt(case.message), Order)
            actual, attempts = result.value, result.attempts
        except CascadeExhausted as error:
            actual, attempts = None, error.attempts
        except BudgetExceeded:
            break
        outcome = CaseOutcome(
            case_id=case.id,
            expected=case.expected,
            actual=actual,
            cost_usd=math.fsum(a.cost_usd for a in attempts),
            latency_s=time.perf_counter() - started,
            used_fallback=any(
                (a.provider, a.model) != first and a.outcome not in SKIPPED for a in attempts
            ),
        )
        runs.append(CaseRun(outcome, case.tags, attempts))
        after_case()
    summary = summarize([run.outcome for run in runs])
    return RouteRun(name, summary, len(cases) - len(runs), runs)


class _Clock:
    """Simulated time, so the offline run shows a cooldown without sleeping."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def tick(self) -> None:
        self.now += 20.0


def offline_script(cases: Sequence[Case]) -> dict[str, list[Completion | ProviderError]]:
    """Scripted answers per model, in the order the cascade will ask for them."""
    small: list[Completion | ProviderError] = []
    large: list[Completion | ProviderError] = []

    def reply(text: str) -> Completion:
        return Completion(text=text, input_tokens=500, output_tokens=60)

    invalid = reply('{"items": [{"product_id": "cement-bag", "quantity": 0}]}')
    for case in cases:
        good = reply(case.expected.model_dump_json())
        match case.id:
            case "case-03":
                small.append(RateLimited("scripted rate limit", retry_after_s=30.0))
                large.append(good)
            case "case-04":
                # The small model is still cooling down, so it is not asked.
                large.append(good)
            case "case-07":
                small += [invalid, good]
            case "case-11":
                small.append(Unavailable("scripted timeout"))
                large.append(good)
            case "case-14":
                wrong = case.expected.model_copy(update={"delivery": Delivery.UNKNOWN})
                small.append(reply(wrong.model_dump_json()))
            case "case-17":
                small += [invalid, invalid]
                large.append(good)
            case "case-19":
                small.append(Rejected("scripted rejection"))
                large += [invalid, invalid]
            case _:
                small.append(good)
    return {"small-model": small, "large-model": large}


async def run_offline(cases: Sequence[Case]) -> list[RouteRun]:
    # Fictional prices, only to exercise the cost accounting.
    route = Route(
        steps=(
            Step("scripted", "small-model", input_price=1.0, output_price=2.0),
            Step("scripted", "large-model", input_price=10.0, output_price=20.0),
        ),
        max_output_tokens=512,
    )
    clock = _Clock()
    provider = ScriptedProvider(offline_script(cases))
    cascade = Cascade({"scripted": provider}, {"orders": route}, clock=clock)
    return [await run_route(cascade, "orders", route, cases, clock.tick)]


async def run_live(
    config: Config,
    cases: Sequence[Case],
    max_total_usd: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[RouteRun], float]:
    """Return the runs and the upper bound of what was spent."""
    keys: dict[str, str] = {}
    for name, provider_config in config.providers.items():
        key = os.environ.get(provider_config.api_key_env)
        if not key:
            # The value of api_key_env is not shown: someone may paste the key there by mistake.
            raise SystemExit(f"The environment variable for provider '{name}' is not set")
        keys[name] = key

    prices: dict[tuple[str, str], tuple[float, float]] = {}
    for route_config in config.routes.values():
        for step in route_config.steps:
            # The same model may be priced in two routes; the guard keeps the higher price.
            old = prices.get((step.provider, step.model), (0.0, 0.0))
            prices[step.provider, step.model] = (
                max(old[0], step.input_price),
                max(old[1], step.output_price),
            )
    if any(0.0 in price for price in prices.values()):
        print("WARNING: a price is 0, so --max-total-usd cannot limit that usage.", file=sys.stderr)

    budget = Budget(max_total_usd, prices)
    routes = {name: route.to_route() for name, route in config.routes.items()}
    async with httpx.AsyncClient(transport=transport) as client:
        providers: dict[str, Provider] = {}
        for name, provider_config in config.providers.items():
            inner: Provider
            if isinstance(provider_config, OpenAICompatibleConfig):
                inner = OpenAICompatibleProvider(
                    provider_config.base_url,
                    keys[name],
                    client,
                    output_limit_field=provider_config.output_limit_field,
                )
            else:
                inner = GeminiProvider(keys[name], client)
            providers[name] = BudgetedProvider(name, inner, budget)
        cascade = Cascade(providers, routes)
        runs = [await run_route(cascade, name, route, cases) for name, route in routes.items()]
    return runs, budget.used_usd


def format_table(runs: Sequence[RouteRun]) -> str:
    def percent(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    header = (
        f"{'route':<12}{'cases':>6}{'failed':>7}{'exact':>7}{'items':>7}{'delivery':>9}"
        f"{'human':>7}{'cost USD':>10}{'p50 ms':>8}{'fallback':>9}"
    )
    lines = [header]
    for run in runs:
        s = run.summary
        p50 = "n/a" if s.median_latency_s is None else f"{s.median_latency_s * 1000:.1f}"
        lines.append(
            f"{run.route:<12}{s.cases:>6}{s.failures:>7}{percent(s.exact_match_rate):>7}"
            f"{percent(s.field_accuracy['items']):>7}"
            f"{percent(s.field_accuracy['delivery']):>9}"
            f"{percent(s.field_accuracy['needs_human']):>7}"
            f"{s.total_cost_usd:>10.5f}{p50:>8}{percent(s.fallback_rate):>9}"
        )
    for run in runs:
        if run.not_run:
            lines.append(
                f"INCOMPLETE: {run.route} stopped with {run.not_run} cases left to stay under the "
                "budget. An interrupted case counts only in the budget used."
            )
        missed = [
            r.outcome.case_id
            for r in run.cases
            if not exact_match(r.outcome.expected, r.outcome.actual)
        ]
        if missed:
            lines.append(f"Not exact in {run.route}: {', '.join(missed)}")
    return "\n".join(lines)


def write_report(
    directory: Path, runs: Sequence[RouteRun], *, offline: bool, budget_used_usd: float | None
) -> Path:
    report = {
        "mode": "offline" if offline else "live",
        "notice": OFFLINE_NOTICE if offline else None,
        "budget_used_upper_bound_usd": budget_used_usd,
        "routes": [
            {
                "route": run.route,
                "summary": asdict(run.summary),
                "not_run": run.not_run,
                "cases": [
                    {
                        "id": r.outcome.case_id,
                        "tags": r.tags,
                        "matches": field_matches(r.outcome.expected, r.outcome.actual),
                        "actual": r.outcome.actual.model_dump(mode="json")
                        if r.outcome.actual
                        else None,
                        "cost_usd": r.outcome.cost_usd,
                        "latency_s": r.outcome.latency_s,
                        "used_fallback": r.outcome.used_fallback,
                        "attempts": [asdict(attempt) for attempt in r.attempts],
                    }
                    for r in run.cases
                ],
            }
            for run in runs
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _positive_usd(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive amount")
    return value


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, help="JSON config for a live run")
    parser.add_argument("--offline", action="store_true", help="use scripted answers")
    parser.add_argument("--max-total-usd", type=_positive_usd, help="required for a live run")
    parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    if args.offline:
        if args.config:
            parser.error("--offline does not take a config")
    elif not args.config or args.max_total_usd is None:
        parser.error("a live run needs a config path and --max-total-usd")

    cases = load_cases()
    used: float | None = None
    if args.offline:
        print(OFFLINE_NOTICE)
        runs = asyncio.run(run_offline(cases))
    else:
        try:
            config = Config.model_validate_json(args.config.read_text(encoding="utf-8"))
        except ValidationError as error:
            # Without the input values, because a key may be in the file by mistake.
            problems = "; ".join(
                f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}"
                for problem in error.errors(include_input=False)
            )
            parser.error(f"invalid config: {problems}")
        except (OSError, UnicodeDecodeError) as error:
            parser.error(f"cannot read config: {error}")
        try:
            runs, used = asyncio.run(run_live(config, cases, args.max_total_usd))
        except ValueError as error:
            parser.error(str(error))

    print(format_table(runs))
    if used is not None:
        print(f"Budget used (upper bound): {used:.5f} of {args.max_total_usd:.5f} USD")
    path = write_report(args.report_dir, runs, offline=args.offline, budget_used_usd=used)
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
