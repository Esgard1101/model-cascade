"""HTTP providers. The caller owns the `httpx.AsyncClient` and closes it."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from model_cascade.errors import RateLimited, Rejected, Unavailable
from model_cascade.types import Completion

OutputLimitField = Literal["max_completion_tokens", "max_tokens"]

_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"

# Other httpx errors, such as an unsupported URL scheme, are configuration mistakes and propagate.
_TRANSIENT_ERRORS = (
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.ProxyError,
    httpx.RemoteProtocolError,
    httpx.DecodingError,
)


class OpenAICompatibleProvider:
    """Any service that implements the OpenAI chat completions format."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
        *,
        output_limit_field: OutputLimitField = "max_completion_tokens",
    ) -> None:
        """`base_url` includes the version, for example `https://api.openai.com/v1`.

        Some compatible services only accept the older `max_tokens` field.
        """
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {_checked_key(api_key)}"}
        self._client = client
        self._output_limit_field = output_limit_field

    async def complete(
        self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
    ) -> Completion:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            self._output_limit_field: max_output_tokens,
        }
        body = await _post(self._client, self._url, self._headers, payload, timeout_s)
        answer = _parse(_ChatResponse, body)
        return Completion(
            # Null content still has usage. An empty text keeps its cost in the trace.
            text=answer.choices[0].message.content or "",
            input_tokens=answer.usage.prompt_tokens,
            output_tokens=answer.usage.completion_tokens,
        )


class GeminiProvider:
    """The `generateContent` method of the Gemini REST API."""

    def __init__(self, api_key: str, client: httpx.AsyncClient) -> None:
        self._headers = {"x-goog-api-key": _checked_key(api_key)}
        self._client = client

    async def complete(
        self, model: str, prompt: str, *, max_output_tokens: int, timeout_s: float
    ) -> Completion:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_output_tokens},
        }
        url = f"{_GEMINI_URL}/models/{model}:generateContent"
        body = await _post(self._client, url, self._headers, payload, timeout_s)
        answer = _parse(_GeminiResponse, body)
        if not answer.candidates:
            raise Rejected("No candidates returned, usually because the prompt was blocked")
        parts = answer.candidates[0].content.parts
        usage = answer.usageMetadata
        return Completion(
            text="".join(part.text for part in parts if not part.thought),
            input_tokens=usage.promptTokenCount,
            # Thinking is billed as output but counted apart from the visible answer.
            output_tokens=usage.candidatesTokenCount + usage.thoughtsTokenCount,
        )


class _ChatMessage(BaseModel):
    content: str | None


class _ChatChoice(BaseModel):
    message: _ChatMessage


class _ChatUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class _ChatResponse(BaseModel):
    choices: list[_ChatChoice] = Field(min_length=1)
    usage: _ChatUsage


# Gemini omits empty fields, hence the defaults. Names follow the JSON of the API.
class _GeminiPart(BaseModel):
    text: str = ""
    thought: bool = False


class _GeminiContent(BaseModel):
    parts: list[_GeminiPart] = []


class _GeminiCandidate(BaseModel):
    content: _GeminiContent = _GeminiContent()


class _GeminiUsage(BaseModel):
    promptTokenCount: int = Field(ge=0)
    candidatesTokenCount: int = Field(default=0, ge=0)
    thoughtsTokenCount: int = Field(default=0, ge=0)


class _GeminiResponse(BaseModel):
    candidates: list[_GeminiCandidate] = []
    usageMetadata: _GeminiUsage


def _checked_key(api_key: str) -> str:
    """Reject keys that HTTP cannot carry, because the HTTP library would quote them in its error.

    The usual case is a trailing newline from a file.
    """
    if not re.fullmatch(r"[\x21-\x7e]+", api_key):
        raise ValueError("api_key is empty or contains spaces, line breaks or non-ASCII characters")
    return api_key


async def _post(
    client: httpx.AsyncClient,
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, object],
    timeout_s: float,
) -> bytes:
    """Return the body of a successful response, or raise the matching `ProviderError`."""
    try:
        # httpx limits each read, not the whole call, so a slow body could outlast `timeout_s`.
        async with asyncio.timeout(timeout_s):
            response = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=None,
                follow_redirects=False,  # A redirect could carry the key to another host.
            )
    except _TRANSIENT_ERRORS as error:
        # The httpx error holds the request, and with it the key, so it is not chained.
        raise Unavailable(f"Request failed: {type(error).__name__}") from None

    status = response.status_code
    if status == 429:
        raise RateLimited("HTTP 429", _retry_after_s(response.headers.get("Retry-After")))
    if status >= 500:
        raise Unavailable(f"HTTP {status}")
    if not response.is_success:
        raise Rejected(f"HTTP {status}")
    return response.content


def _parse[T: BaseModel](schema: type[T], body: bytes) -> T:
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        # The validation error quotes the body, so it is not chained.
        raise Unavailable("The response body is malformed or has no usage") from None


def _retry_after_s(value: str | None) -> float | None:
    """Read `Retry-After`, which is either whole seconds or an HTTP date."""
    if value is None:
        return None
    if value.isdecimal():
        return float(value)
    try:
        # HTTP dates are always GMT, even in the old format that does not say so.
        retry_at = parsedate_to_datetime(value).replace(tzinfo=UTC)
    except (ValueError, OverflowError):
        return None
    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
