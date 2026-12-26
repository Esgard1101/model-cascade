import asyncio
import json
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from model_cascade import (
    Completion,
    GeminiProvider,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    RateLimited,
    Rejected,
    Unavailable,
)

KEY = "secret-key"
BODY_MARKER = "private-body"

CHAT_BODY: dict[str, Any] = {
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
}
GEMINI_BODY: dict[str, Any] = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "hel"}, {"text": "lo"}]}}],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10},
}

MakeProvider = Callable[[httpx.AsyncClient], Provider]


def chat(client: httpx.AsyncClient) -> Provider:
    return OpenAICompatibleProvider("https://llm.test/v1/", KEY, client)


def gemini(client: httpx.AsyncClient) -> Provider:
    return GeminiProvider(KEY, client)


both_providers = pytest.mark.parametrize("make", [chat, gemini])


def complete(
    make: MakeProvider, handler: Callable[[httpx.Request], Any], timeout_s: float = 30.0
) -> Completion:
    async def call() -> Completion:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await make(client).complete(
                "model-1", "hi", max_output_tokens=50, timeout_s=timeout_s
            )

    return asyncio.run(call())


def respond(status: int = 200, **kwargs: Any) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, **kwargs)


# Requests and answers


def test_chat_can_use_the_older_output_limit_field() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=CHAT_BODY)

    def older(client: httpx.AsyncClient) -> Provider:
        return OpenAICompatibleProvider(
            "https://llm.test/v1", KEY, client, output_limit_field="max_tokens"
        )

    complete(older, handler)
    assert payloads[0]["max_tokens"] == 50
    assert "max_completion_tokens" not in payloads[0]


def test_chat_request_and_answer() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=CHAT_BODY)

    assert complete(chat, handler) == Completion("hello", 7, 3)
    [request] = requests
    assert (request.method, str(request.url)) == ("POST", "https://llm.test/v1/chat/completions")
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "model": "model-1",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 50,
    }


def test_gemini_request_and_answer() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=GEMINI_BODY)

    assert complete(gemini, handler) == Completion("hello", 7, 3)
    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/model-1:generateContent"
    )
    assert request.headers["x-goog-api-key"] == KEY
    assert json.loads(request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {"maxOutputTokens": 50},
    }


def test_gemini_thinking_is_billed_but_not_part_of_the_text() -> None:
    body = {
        "candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}, {"text": "ok"}]}}],
        "usageMetadata": {
            "promptTokenCount": 7,
            "candidatesTokenCount": 3,
            "thoughtsTokenCount": 20,
        },
    }
    assert complete(gemini, respond(json=body)) == Completion("ok", 7, 23)


def test_empty_answers_keep_their_usage() -> None:
    chat_body = CHAT_BODY | {"choices": [{"message": {"content": None, "refusal": "no"}}]}
    assert complete(chat, respond(json=chat_body)) == Completion("", 7, 3)

    gemini_body = {
        "candidates": [{"finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"promptTokenCount": 7, "thoughtsTokenCount": 50},
    }
    assert complete(gemini, respond(json=gemini_body)) == Completion("", 7, 50)


def test_gemini_blocked_prompt_is_rejected() -> None:
    body = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 7},
    }
    with pytest.raises(Rejected, match="blocked"):
        complete(gemini, respond(json=body))


# Errors


@both_providers
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (302, Rejected),
        (400, Rejected),
        (401, Rejected),
        (404, Rejected),
        (429, RateLimited),
        (500, Unavailable),
        (503, Unavailable),
    ],
)
def test_status_codes(make: MakeProvider, status: int, expected: type[ProviderError]) -> None:
    with pytest.raises(expected, match=str(status)):
        complete(make, respond(status, text=BODY_MARKER))


@both_providers
@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
        httpx.ConnectError,
        httpx.ReadError,
        httpx.RemoteProtocolError,
        httpx.ProxyError,
        httpx.DecodingError,
    ],
)
def test_timeouts_and_network_errors(make: MakeProvider, error: type[httpx.RequestError]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("failed", request=request)

    with pytest.raises(Unavailable, match=error.__name__) as caught:
        complete(make, handler)
    # The original error holds the request, which carries the key.
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


@both_providers
def test_timeout_covers_the_whole_call(make: MakeProvider) -> None:
    async def never_answers(request: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with pytest.raises(Unavailable, match="TimeoutError"):
        complete(make, never_answers, timeout_s=0.01)


@both_providers
def test_programming_error_propagates(make: MakeProvider) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise KeyError("bug")

    with pytest.raises(KeyError, match="bug"):
        complete(make, handler)


@both_providers
@pytest.mark.parametrize(
    "content", [b"", b"<html>", b"\xff", b"null", b"[]", b"{}", b'{"choices": [], "usage": {}}']
)
def test_malformed_body(make: MakeProvider, content: bytes) -> None:
    with pytest.raises(Unavailable):
        complete(make, respond(content=content))


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 7}, {"prompt_tokens": "x"}])
def test_chat_answer_without_usage(usage: object) -> None:
    with pytest.raises(Unavailable):
        complete(chat, respond(json=CHAT_BODY | {"usage": usage}))


@pytest.mark.parametrize("usage", [None, {}, {"candidatesTokenCount": 3}])
def test_gemini_answer_without_usage(usage: object) -> None:
    with pytest.raises(Unavailable):
        complete(gemini, respond(json=GEMINI_BODY | {"usageMetadata": usage}))


# Retry-After


def retry_after(value: str | None) -> float | None:
    headers = {} if value is None else {"Retry-After": value}
    with pytest.raises(RateLimited) as caught:
        complete(chat, respond(429, headers=headers))
    return caught.value.retry_after_s


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("120", 120.0),
        ("0", 0.0),
        ("Sun, 06 Nov 1994 08:49:37 GMT", 0.0),
        (None, None),
        ("soon", None),
        ("-5", None),
        ("Sun, 06 Nov 99999999999 08:49:37 GMT", None),
    ],
)
def test_retry_after(value: str | None, expected: float | None) -> None:
    assert retry_after(value) == expected


def test_retry_after_as_a_future_http_date() -> None:
    in_one_hour = datetime.now(UTC) + timedelta(hours=1)
    # The tolerance covers the run time of the test and the whole seconds of the header.
    assert retry_after(format_datetime(in_one_hour, usegmt=True)) == pytest.approx(3600, abs=60)


# Secrets


@both_providers
@pytest.mark.parametrize("status", [200, 400, 429, 500])
def test_errors_show_neither_the_key_nor_the_body(make: MakeProvider, status: int) -> None:
    body = {"error": f"{BODY_MARKER} {KEY}"}
    with pytest.raises(ProviderError) as caught:
        complete(make, respond(status, json=body))
    shown = "".join(traceback.format_exception(caught.value)) + repr(caught.value)
    assert KEY not in shown
    assert BODY_MARKER not in shown


@both_providers
def test_key_is_not_sent_to_a_redirect_target(make: MakeProvider) -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(307, headers={"Location": "https://elsewhere.test/"})

    async def call() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
            await make(client).complete("model-1", "hi", max_output_tokens=50, timeout_s=30)

    with pytest.raises(Rejected):
        asyncio.run(call())
    assert len(hosts) == 1
    assert "elsewhere.test" not in hosts


@pytest.mark.parametrize("key", ["", f"{KEY}\n", f"{KEY} x", f"{KEY}ñ"])
def test_unusable_key_fails_when_built_without_being_shown(key: str) -> None:
    client = httpx.AsyncClient()
    with pytest.raises(ValueError, match="api_key") as chat_error:
        OpenAICompatibleProvider("https://llm.test/v1", key, client)
    with pytest.raises(ValueError, match="api_key") as gemini_error:
        GeminiProvider(key, client)
    assert KEY not in f"{chat_error.value}{gemini_error.value}"
