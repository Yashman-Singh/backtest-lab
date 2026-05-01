"""Sanitise Pydantic-generated JSON Schemas for Anthropic structured outputs.

Anthropic's structured-outputs surface accepts a strict subset of JSON Schema
(see the API docs). Several constraints Pydantic emits — `minItems`,
`maxItems`, `minLength`, `maxLength`, numeric bounds — return a 400 when
present in `output_config.format.schema`. The SDK's `messages.parse()`
helper strips these automatically; `messages.create()` with an explicit
schema does not, so we strip them here before sending.

The constraints stay on the Pydantic model itself, so when the model
returns a response we still enforce them client-side via
`Model.model_validate()`. The schema sent to the API is *narrower* in what
it asks the model to do but *wider* in what we accept on the wire — and
then we tighten back up at parse time.
"""

from __future__ import annotations

from typing import Any

UNSUPPORTED_KEYS: frozenset[str] = frozenset(
    {
        # Numeric constraints
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # String constraints
        "minLength",
        "maxLength",
        # Array constraints
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)


def sanitize_for_anthropic(schema: Any) -> Any:
    """Recursively drop unsupported keys from a JSON Schema document.

    Idempotent. Returns a new structure; does not mutate the input.
    """
    if isinstance(schema, dict):
        return {
            k: sanitize_for_anthropic(v) for k, v in schema.items() if k not in UNSUPPORTED_KEYS
        }
    if isinstance(schema, list):
        return [sanitize_for_anthropic(item) for item in schema]
    return schema
