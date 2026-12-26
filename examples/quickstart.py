"""Smallest offline example: the first model is rate limited, the second one answers."""

import asyncio

from pydantic import BaseModel

from model_cascade import Cascade
from model_cascade.errors import RateLimited
from model_cascade.testing import ScriptedProvider
from model_cascade.types import Completion, Route, Step


class Ticket(BaseModel):
    product: str
    quantity: int


async def main() -> None:
    provider = ScriptedProvider(
        {
            "model-a": [RateLimited("slow down", retry_after_s=5)],
            "model-b": [Completion('{"product": "cement", "quantity": 5}', 120, 20)],
        }
    )
    # Made-up prices in USD per million tokens.
    route = Route(steps=(Step("demo", "model-a", 1.0, 2.0), Step("demo", "model-b", 3.0, 6.0)))
    cascade = Cascade({"demo": provider}, {"ticket": route})

    result = await cascade.run("ticket", "Extract the order: 'quiero 5 de cemento'", Ticket)

    print(f"value: {result.value}")
    print(f"cost: {result.cost_usd:.6f} USD")
    for attempt in result.attempts:
        print(f"trace: {attempt.model} {attempt.outcome} {attempt.cost_usd:.6f} USD")


if __name__ == "__main__":
    asyncio.run(main())
