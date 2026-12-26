"""One section per numbered rule in DESIGN.md."""

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from model_cascade import (
    Cascade,
    CascadeExhausted,
    Completion,
    Outcome,
    ProviderError,
    RateLimited,
    Rejected,
    Result,
    Route,
    Step,
    Unavailable,
)
from model_cascade.testing import ScriptedProvider


class Item(BaseModel):
    name: str
    quantity: int


VALID = '{"name": "hammer", "quantity": 2}'
INVALID = '{"name": "hammer", "quantity": "many"}'
HAMMER = Item(name="hammer", quantity=2)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def answer(text: str = VALID, input_tokens: int = 0, output_tokens: int = 0) -> Completion:
    return Completion(text, input_tokens, output_tokens)


def step(model: str, input_price: float = 0.0, output_price: float = 0.0) -> Step:
    return Step("main", model, input_price, output_price)


def run(cascade: Cascade, task: str = "task", prompt: str = "prompt") -> Result[Item]:
    return asyncio.run(cascade.run(task, prompt, Item))


def outcomes(result: Result[Item] | CascadeExhausted) -> list[tuple[str, Outcome]]:
    return [(attempt.model, attempt.outcome) for attempt in result.attempts]


# Rule 1: order and configuration errors


def test_first_valid_answer_wins_and_later_steps_are_not_called() -> None:
    provider = ScriptedProvider({"a": [answer()], "b": [answer()]})
    result = run(Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}))

    assert result.value == HAMMER
    assert (result.provider, result.model) == ("main", "a")
    assert provider.calls == [("a", "prompt")]


def test_unregistered_provider_fails_when_built() -> None:
    routes = {"task": Route((step("a"), Step("missing", "b", 0, 0)))}
    with pytest.raises(ValueError, match="missing"):
        Cascade({"main": ScriptedProvider({})}, routes)


def test_unknown_task_fails_before_any_call() -> None:
    provider = ScriptedProvider({"a": [answer()]})
    with pytest.raises(ValueError, match="other"):
        run(Cascade({"main": provider}, {"task": Route((step("a"),))}), task="other")
    assert provider.calls == []


def test_route_limits_reach_the_provider() -> None:
    received: list[tuple[int, float]] = []

    class Recorder:
        async def complete(
            self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
        ) -> Completion:
            received.append((max_output_tokens, timeout_s))
            return answer()

    route = Route((step("a"),), max_output_tokens=77, timeout_s=5.0)
    run(Cascade({"main": Recorder()}, {"task": route}))
    assert received == [(77, 5.0)]


# Rule 2: provider errors


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (RateLimited("slow down"), Outcome.RATE_LIMITED),
        (Unavailable("down"), Outcome.UNAVAILABLE),
        (Rejected("bad request"), Outcome.REJECTED),
        (ProviderError("other"), Outcome.UNAVAILABLE),
    ],
)
def test_provider_error_moves_on_without_a_retry(error: ProviderError, outcome: Outcome) -> None:
    provider = ScriptedProvider({"a": [error, answer()], "b": [answer()]})
    result = run(Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}))

    assert result.model == "b"
    assert provider.calls == [("a", "prompt"), ("b", "prompt")]
    assert outcomes(result) == [("a", outcome), ("b", Outcome.OK)]
    assert result.attempts[0].detail == str(error)


# Rule 3: cooldown


@pytest.mark.parametrize(("retry_after_s", "expected_s"), [(12.0, 12.0), (None, 30.0)])
def test_cooldown_lasts_until_its_end(retry_after_s: float | None, expected_s: float) -> None:
    clock = FakeClock()
    provider = ScriptedProvider(
        {"a": [RateLimited("slow down", retry_after_s), answer()], "b": [answer(), answer()]}
    )
    cascade = Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}, clock=clock)
    run(cascade)

    clock.now += expected_s - 0.5
    assert outcomes(run(cascade)) == [("a", Outcome.SKIPPED_COOLDOWN), ("b", Outcome.OK)]
    clock.now += 0.5
    assert outcomes(run(cascade)) == [("a", Outcome.OK)]


def test_retry_after_zero_is_not_replaced_by_the_default() -> None:
    provider = ScriptedProvider({"a": [RateLimited("again", 0.0), answer()], "b": [answer()]})
    routes = {"task": Route((step("a"), step("b")))}
    cascade = Cascade({"main": provider}, routes, clock=FakeClock())
    run(cascade)
    assert run(cascade).model == "a"


def test_cooldown_is_shared_between_tasks() -> None:
    provider = ScriptedProvider({"a": [RateLimited("slow down")], "b": [answer(), answer()]})
    route = Route((step("a"), step("b")))
    cascade = Cascade({"main": provider}, {"one": route, "two": route}, clock=FakeClock())
    run(cascade, "one")
    assert outcomes(run(cascade, "two"))[0] == ("a", Outcome.SKIPPED_COOLDOWN)


def test_cooldown_is_per_provider_and_model() -> None:
    limited = ScriptedProvider({"a": [RateLimited("slow down")], "b": [answer()]})
    other = ScriptedProvider({"a": [answer()]})
    routes = {
        "limit": Route((step("a"), step("b"))),
        "same_model": Route((Step("other", "a", 0, 0),)),
    }
    cascade = Cascade({"main": limited, "other": other}, routes, clock=FakeClock())

    assert run(cascade, "limit").model == "b"
    assert run(cascade, "same_model").provider == "other"


def test_shorter_concurrent_limit_does_not_shorten_the_cooldown() -> None:
    clock = FakeClock()
    both_started = asyncio.Barrier(2)
    delays = iter([60.0, 1.0])
    calls = 0

    class Limited:
        async def complete(
            self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
        ) -> Completion:
            nonlocal calls
            calls += 1
            await both_started.wait()
            raise RateLimited("slow down", next(delays))

    cascade = Cascade({"main": Limited()}, {"task": Route((step("a"),))}, clock=clock)

    async def two_at_once() -> None:
        tasks = (cascade.run("task", "prompt", Item) for _ in range(2))
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(two_at_once())
    clock.now += 30
    with pytest.raises(CascadeExhausted) as caught:
        run(cascade)
    assert outcomes(caught.value) == [("a", Outcome.SKIPPED_COOLDOWN)]
    assert calls == 2


def test_repair_respects_a_cooldown_started_by_another_task() -> None:
    """The first answer is invalid, and meanwhile another task hits the rate limit."""

    class Interleaved:
        def __init__(self) -> None:
            self.limited = asyncio.Event()
            self.calls: list[str] = []

        async def complete(
            self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
        ) -> Completion:
            self.calls.append(prompt)
            if prompt == "limited":
                self.limited.set()
                raise RateLimited("slow down")
            await self.limited.wait()
            return answer(INVALID)

    provider = Interleaved()
    cascade = Cascade({"main": provider}, {"task": Route((step("a"),))}, clock=FakeClock())

    async def both() -> list[BaseException | Result[Item]]:
        prompts = ("invalid", "limited")
        tasks = (cascade.run("task", prompt, Item) for prompt in prompts)
        return await asyncio.gather(*tasks, return_exceptions=True)

    invalid, _ = asyncio.run(both())
    assert isinstance(invalid, CascadeExhausted)
    assert outcomes(invalid) == [("a", Outcome.INVALID_OUTPUT), ("a", Outcome.SKIPPED_COOLDOWN)]
    assert provider.calls == ["invalid", "limited"]


# Rule 4: validation


@pytest.mark.parametrize(
    "text",
    [
        VALID,
        f"\n  {VALID}\n",
        f"```json\n{VALID}\n```",
        f"```\n{VALID}\n```\n",
        f"```json\r\n{VALID}\r\n```",
    ],
)
def test_json_is_accepted_with_or_without_a_code_fence(text: str) -> None:
    provider = ScriptedProvider({"a": [answer(text)]})
    assert run(Cascade({"main": provider}, {"task": Route((step("a"),))})).value == HAMMER


@pytest.mark.parametrize(
    "text",
    [
        "",
        f"Here it is: {VALID}",
        f"{VALID} Anything else?",
        f"Sure:\n```json\n{VALID}\n```",
        f"```json\n{VALID}\n```\nAnything else?",
        f"```json\n{VALID}\n```\n```json\n{VALID}\n```",
        INVALID,
    ],
)
def test_other_text_and_wrong_types_are_rejected(text: str) -> None:
    provider = ScriptedProvider({"a": [answer(text), answer(text)]})
    with pytest.raises(CascadeExhausted) as caught:
        run(Cascade({"main": provider}, {"task": Route((step("a"),))}))
    assert outcomes(caught.value) == [("a", Outcome.INVALID_OUTPUT)] * 2


# Rule 5: repair


def test_repair_uses_the_same_model_with_the_error_and_the_previous_answer() -> None:
    provider = ScriptedProvider({"a": [answer(INVALID), answer()], "b": [answer()]})
    result = run(Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}))

    assert result.value == HAMMER
    assert [(a.model, a.outcome, a.is_repair) for a in result.attempts] == [
        ("a", Outcome.INVALID_OUTPUT, False),
        ("a", Outcome.OK, True),
    ]
    repair = provider.calls[1][1]
    assert repair.startswith("prompt")
    assert INVALID in repair
    assert result.attempts[0].detail in repair
    assert "quantity" in result.attempts[0].detail


@pytest.mark.parametrize("second", [answer(INVALID), Unavailable("down")])
def test_failed_repair_moves_on_with_the_original_prompt(
    second: Completion | ProviderError,
) -> None:
    provider = ScriptedProvider({"a": [answer(INVALID), second], "b": [answer()]})
    result = run(Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}))

    assert [model for model, _ in provider.calls] == ["a", "a", "b"]
    assert provider.calls[2] == ("b", "prompt")
    assert result.model == "b"


# Rule 6: budget. With a price of 1,000,000 per million, one token costs 1 USD.


def test_budget_skips_an_expensive_step_and_uses_a_cheaper_one() -> None:
    provider = ScriptedProvider({"expensive": [answer()], "cheap": [answer()]})
    steps = (step("expensive", output_price=1_000_000), step("cheap", output_price=1))
    route = Route(steps, max_output_tokens=10, max_cost_usd=9.0)
    result = run(Cascade({"main": provider}, {"task": route}))

    assert outcomes(result) == [("expensive", Outcome.SKIPPED_BUDGET), ("cheap", Outcome.OK)]
    assert [model for model, _ in provider.calls] == ["cheap"]


@pytest.mark.parametrize(("limit", "allowed"), [(8.0, True), (7.9, False)])
def test_worst_case_is_utf8_bytes_plus_the_output_limit(limit: float, allowed: bool) -> None:
    provider = ScriptedProvider({"a": [answer()]})
    steps = (step("a", input_price=1_000_000, output_price=1_000_000),)
    route = Route(steps, max_output_tokens=3, max_cost_usd=limit)
    cascade = Cascade({"main": provider}, {"task": route})

    prompt = "año!"  # 4 characters, 5 bytes
    if allowed:
        assert run(cascade, prompt=prompt).value == HAMMER
    else:
        with pytest.raises(CascadeExhausted):
            run(cascade, prompt=prompt)
        assert provider.calls == []


def test_repair_respects_the_budget() -> None:
    provider = ScriptedProvider(
        {"a": [answer(INVALID, output_tokens=6), answer()], "free": [answer()]}
    )
    steps = (step("a", output_price=1_000_000), step("free"))
    route = Route(steps, max_output_tokens=10, max_cost_usd=15.0)
    result = run(Cascade({"main": provider}, {"task": route}))

    assert [(a.model, a.outcome, a.is_repair) for a in result.attempts] == [
        ("a", Outcome.INVALID_OUTPUT, False),
        ("a", Outcome.SKIPPED_BUDGET, True),
        ("free", Outcome.OK, False),
    ]
    assert [model for model, _ in provider.calls] == ["a", "free"]


# Rule 7: cost


def test_cost_uses_reported_tokens_and_includes_both_calls_of_a_repair() -> None:
    provider = ScriptedProvider({"a": [answer(INVALID, 1000, 100), answer(VALID, 2000, 200)]})
    route = Route((step("a", input_price=2.0, output_price=10.0),))
    result = run(Cascade({"main": provider}, {"task": route}))

    assert [a.cost_usd for a in result.attempts] == pytest.approx([0.003, 0.006])
    assert result.cost_usd == pytest.approx(0.009)


def test_failed_and_skipped_steps_cost_zero() -> None:
    provider = ScriptedProvider({"down": [Unavailable("down")], "ok": [answer(output_tokens=1)]})
    steps = (
        step("down", output_price=1_000_000),
        step("expensive", output_price=2_000_000),
        step("ok", output_price=1_000_000),
    )
    route = Route(steps, max_output_tokens=2, max_cost_usd=2.0)
    result = run(Cascade({"main": provider}, {"task": route}))

    assert outcomes(result) == [
        ("down", Outcome.UNAVAILABLE),
        ("expensive", Outcome.SKIPPED_BUDGET),
        ("ok", Outcome.OK),
    ]
    assert [a.cost_usd for a in result.attempts] == [0.0, 0.0, 1.0]
    assert result.cost_usd == 1.0


# Rule 9: trace


def test_exhausted_cascade_carries_every_attempt_and_skip() -> None:
    clock = FakeClock()
    provider = ScriptedProvider(
        {
            "limited": [RateLimited("slow down")],
            "invalid": [answer(INVALID)] * 4,
            "down": [Unavailable("down")] * 2,
        }
    )
    steps = (
        step("limited"),
        step("expensive", output_price=1_000_000),
        step("invalid"),
        step("down"),
    )
    cascade = Cascade({"main": provider}, {"task": Route(steps, max_cost_usd=1.0)}, clock=clock)
    with pytest.raises(CascadeExhausted):
        run(cascade)
    with pytest.raises(CascadeExhausted) as caught:
        run(cascade)

    assert caught.value.task == "task"
    assert outcomes(caught.value) == [
        ("limited", Outcome.SKIPPED_COOLDOWN),
        ("expensive", Outcome.SKIPPED_BUDGET),
        ("invalid", Outcome.INVALID_OUTPUT),
        ("invalid", Outcome.INVALID_OUTPUT),
        ("down", Outcome.UNAVAILABLE),
    ]


def test_latency_is_recorded_for_answers_and_errors() -> None:
    clock = FakeClock()

    class Slow:
        async def complete(
            self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
        ) -> Completion:
            clock.now += 2.5
            if model == "a":
                raise Unavailable("down")
            return answer()

    routes = {"task": Route((step("a"), step("b")))}
    result = run(Cascade({"main": Slow()}, routes, clock=clock))
    assert [a.latency_s for a in result.attempts] == [2.5, 2.5]


# Rule 10: cancellation and programming errors


def test_cancellation_propagates() -> None:
    calls: list[str] = []

    async def scenario() -> None:
        started = asyncio.Event()

        class Hanging:
            async def complete(
                self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
            ) -> Completion:
                calls.append(model)
                started.set()
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

        cascade = Cascade({"main": Hanging()}, {"task": Route((step("a"), step("b")))})
        task = asyncio.create_task(cascade.run("task", "prompt", Item))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert calls == ["a"]


def test_programming_error_in_a_provider_propagates() -> None:
    calls: list[str] = []

    class Broken:
        async def complete(
            self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
        ) -> Completion:
            calls.append(model)
            raise KeyError("bug")

    with pytest.raises(KeyError, match="bug"):
        run(Cascade({"main": Broken()}, {"task": Route((step("a"), step("b")))}))
    assert calls == ["a"]


def test_script_that_runs_out_fails_the_test_instead_of_falling_back() -> None:
    provider = ScriptedProvider({"b": [answer()]})
    with pytest.raises(AssertionError, match="'a'"):
        run(Cascade({"main": provider}, {"task": Route((step("a"), step("b")))}))
    assert provider.calls == [("a", "prompt")]


# Configuration values and what the trace may show


@pytest.mark.parametrize("price", [-1.0, float("nan"), float("inf")])
def test_prices_that_would_disable_the_budget_are_refused(price: float) -> None:
    with pytest.raises(ValueError, match="Prices"):
        step("model", input_price=price)
    with pytest.raises(ValueError, match="Prices"):
        step("model", output_price=price)


@pytest.mark.parametrize(
    "limits",
    [
        {"max_output_tokens": 0},
        {"max_output_tokens": -1},
        {"timeout_s": 0},
        {"timeout_s": float("nan")},
        {"max_cost_usd": -1},
        {"max_cost_usd": float("nan")},
    ],
)
def test_route_limits_are_checked(limits: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(limits))):
        Route(steps=(), **limits)


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantities: list[int]


def test_trace_is_short_and_does_not_repeat_the_answer() -> None:
    invalid = json.dumps({"quantities": ["private"] * 100, "private field": 1})
    provider = ScriptedProvider({"model": [answer(invalid), answer(invalid)]})
    cascade = Cascade({"main": provider}, {"task": Route(steps=(step("model"),))})
    with pytest.raises(CascadeExhausted) as caught:
        asyncio.run(cascade.run("task", "prompt", Order))
    detail = caught.value.attempts[0].detail
    assert "private" not in detail
    assert "and 96 more" in detail
    assert len(detail) < 1000


def test_invented_field_names_stay_out_of_the_trace() -> None:
    invalid = json.dumps({"quantities": [], "private field": 1})
    provider = ScriptedProvider({"model": [answer(invalid), answer(invalid)]})
    cascade = Cascade({"main": provider}, {"task": Route(steps=(step("model"),))})
    with pytest.raises(CascadeExhausted) as caught:
        asyncio.run(cascade.run("task", "prompt", Order))
    assert "private" not in caught.value.attempts[0].detail
