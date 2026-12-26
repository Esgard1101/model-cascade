# Design

A small async library that runs an LLM task through an ordered list of models and returns validated data, its cost and the path that produced it.

`types.py` and `errors.py` are the contract between modules.

## Cascade

```python
class Cascade:
    def __init__(
        self,
        providers: Mapping[str, Provider],
        routes: Mapping[str, Route],
        *,
        default_cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None: ...

    async def run[T: BaseModel](self, task: str, prompt: str, schema: type[T]) -> Result[T]: ...
```

1. Steps run in order, one at a time. An unknown task or a step with an unregistered provider fails when the object is built or the task is requested, not halfway through a cascade.
2. A `ProviderError` moves to the next step. The same step is not retried.
3. `RateLimited` puts that provider and model in cooldown for `retry_after_s`, or `default_cooldown_s`. Later calls skip it until the cooldown ends. The cooldown is shared by every task that uses the same provider and model.
4. The answer is validated with the Pydantic schema. A surrounding Markdown code fence is accepted; other text around the JSON is not.
5. An invalid answer gets one repair attempt on the same model, with the validation error and the previous answer in the prompt. If that also fails, the next step runs with the original prompt.
6. Before each call, the worst case is estimated: prompt length in UTF-8 bytes as an upper bound for input tokens, plus `max_output_tokens`. If spent + worst case is above `max_cost_usd`, the step is skipped. A later, cheaper step can still run. This is an estimate, not a billing guarantee: chat formatting adds a few tokens, and a call that timed out may still be billed.
7. Actual cost uses the token counts returned by the provider. A failed call costs zero in the trace, because the provider returned no usage.
8. The schema is not sent to the model. The prompt must describe the expected JSON.
9. Every attempt and every skip is recorded. If nothing works, `CascadeExhausted` carries the trace.
10. Cancellation and programming errors are never swallowed.

## Providers

- `OpenAICompatibleProvider(base_url, api_key, client)`: services with the chat completions format. `output_limit_field` selects `max_tokens` for those that do not accept `max_completion_tokens`.
- `GeminiProvider(api_key, client)`: the Gemini REST API.
- `ScriptedProvider`: plays back prepared answers and errors, for tests and the offline example.

API keys come from the caller, go only in headers and never appear in errors or logs.

## Evals

The sample task turns a customer message in Spanish into an order for a fictional hardware store. Cases live in a JSONL file. The runner reports, for each route, field accuracy, exact matches, cost, latency and how often the fallback was used.

The offline mode uses scripted answers. It checks the harness, not the quality of any model.
