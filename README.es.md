# Cascada de modelos

[English](README.md)

Un solo modelo rara vez está siempre disponible, es siempre barato y acierta siempre. Esta librería pasa una tarea por una lista ordenada de modelos y devuelve datos validados, cuánto costó y cómo llegó al resultado.

Es un ejemplo pequeño e independiente de una idea que uso en un producto para un cliente universitario, donde el presupuesto no alcanzaba para usar un modelo grande en todo. La cascada de ese producto se probó con modelos reales. Esta versión se escribió aparte y no contiene código ni datos del cliente.

## Qué hace

- **Respaldo:** pasa al siguiente modelo si hay límite de uso, demora, error del servidor o rechazo.
- **Validación:** revisa cada respuesta con un esquema de Pydantic y permite una reparación antes de seguir.
- **Límite de costo:** calcula el peor caso antes de cada llamada y salta los modelos que podrían pasarse.
- **Pausa:** si un modelo llegó a su límite de uso, ninguna tarea lo llama durante el tiempo que pidió el proveedor.
- **Registro:** guarda cada intento y cada salto, con su costo, demora y motivo.

## Probarlo sin claves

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

## Cómo se usa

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

Los precios van en dólares por millón de tokens y los pones tú, porque cambian seguido.

## Evaluación

La tarea de ejemplo convierte el mensaje de un cliente en un pedido para una ferretería ficticia. Son 20 casos inventados, con errores de tipeo, fracciones, correcciones, reclamos, productos que no existen y un intento de manipular al modelo.

```bash
uv run python -m evals.run --offline
uv run python -m evals.run tu-config.json --max-total-usd 0.50
```

El primer comando usa respuestas preparadas: comprueba el evaluador y no dice nada sobre la calidad de un modelo. El segundo llama a los modelos de tu configuración; parte de [`examples/config.example.json`](examples/config.example.json).

## Dónde mirar

- [`cascade.py`](src/model_cascade/cascade.py): todo el flujo de decisión.
- [`test_cascade.py`](tests/test_cascade.py): cada regla como prueba, incluidas la cancelación y los límites de uso simultáneos.
- [`DESIGN.md`](DESIGN.md): las reglas del diseño, en inglés.

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## Límites

- Los proveedores se prueban con respuestas HTTP simuladas. Esta versión todavía no tiene resultados publicados con modelos reales.
- El límite de costo es una estimación, no una garantía de facturación.
- Las pausas viven en memoria, así que dos procesos separados no las comparten.
- No incluye streaming, llamadas a herramientas ni imágenes.
