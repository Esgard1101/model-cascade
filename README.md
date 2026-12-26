# Model cascade

[Español](README.es.md)

One model is rarely always available, always cheap and always right. This library runs a task through an ordered list of models and returns validated data, what it cost and how it got there.

```
prompt ─▶ small model ──rate limited──▶ next model ──invalid JSON──▶ one repair ──▶ validated result
```

I built this as a small, independent example of an approach I use in a product for a university client, where the budget did not allow one large model for everything. The cascade in that product was tested with real models. This version was written separately and contains no client code or data.

## What it does

- **Fallback:** moves to the next model on a rate limit, timeout, server error or rejection.
- **Validation:** checks every answer against a Pydantic schema and allows one repair before moving on.
- **Cost limit:** estimates the worst case before each call and skips the models that could exceed the limit.
- **Cooldown:** a rate-limited model is left alone for the time the provider asked, across all tasks.
- **Trace:** records every attempt and every skip, with its cost, latency and reason.

## Try it without API keys

```bash
uv sync
uv run python examples/quickstart.py
```

```
value: product='cement' quantity=5
cost: 0.000480 USD
trace: model-a rate_limited 0.000000 USD
trace: model-b ok 0.000480 USD
```

## Use it

```python
import httpx

from model_cascade import Cascade, GeminiProvider, OpenAICompatibleProvider, Route, Step

route = Route(
    steps=(
        Step("gemini", "your-small-model", input_price=..., output_price=...),
        Step("openai", "your-large-model", input_price=..., output_price=...),
    ),
    max_cost_usd=0.01,
)

async with httpx.AsyncClient() as client:
    cascade = Cascade(
        providers={
            "gemini": GeminiProvider(gemini_key, client),
            "openai": OpenAICompatibleProvider("https://api.openai.com/v1", openai_key, client),
        },
        routes={"extract_order": route},
    )
    result = await cascade.run("extract_order", prompt, Order)
```

Prices are USD per million tokens and come from you, because they change often.

## Evals

The sample task turns a customer message in Spanish into an order for a fictional hardware store. The 20 invented cases include typos, fractions, corrections, complaints, products that do not exist and one prompt injection.

```bash
uv run python -m evals.run --offline
uv run python -m evals.run your-config.json --max-total-usd 0.50
```

The first command uses scripted answers, so it checks the harness and says nothing about any model. The second one calls the models in your config; start from [`examples/config.example.json`](examples/config.example.json).

## Where to look

- [`cascade.py`](src/model_cascade/cascade.py): the whole decision flow.
- [`test_cascade.py`](tests/test_cascade.py): each rule as a test, including cancellation and concurrent rate limits.
- [`DESIGN.md`](DESIGN.md): the rules it follows.

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## Limits

- The providers are tested against simulated HTTP responses. This version has no published results from live models yet.
- The cost limit is an estimate, not a billing guarantee.
- Cooldowns live in memory, so separate processes do not share them.
- No streaming, tool calls or images.
