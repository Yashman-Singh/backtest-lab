"""Unit tests for the JSON Schema sanitiser.

Pinned because we caught the Anthropic 400 in live testing (`maxItems` not
supported) — this guards against regression if a future Pydantic version
emits a new constraint key, or if someone removes the sanitiser thinking
it's unused.
"""

from __future__ import annotations

from app.llm._schema import UNSUPPORTED_KEYS, sanitize_for_anthropic
from app.llm.critique import CritiqueReport
from app.strategies.spec import StrategySpec


def _has_key_anywhere(node: object, target: str) -> bool:
    if isinstance(node, dict):
        if target in node:
            return True
        return any(_has_key_anywhere(v, target) for v in node.values())
    if isinstance(node, list):
        return any(_has_key_anywhere(item, target) for item in node)
    return False


def test_sanitize_strips_array_constraints() -> None:
    schema = {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "maxItems": 50,
    }
    result = sanitize_for_anthropic(schema)
    assert result == {"type": "array", "items": {"type": "string"}}


def test_sanitize_strips_string_constraints() -> None:
    schema = {"type": "string", "minLength": 1, "maxLength": 80}
    assert sanitize_for_anthropic(schema) == {"type": "string"}


def test_sanitize_strips_numeric_constraints() -> None:
    schema = {
        "type": "integer",
        "minimum": 2,
        "maximum": 500,
        "multipleOf": 1,
    }
    assert sanitize_for_anthropic(schema) == {"type": "integer"}


def test_sanitize_recurses_into_defs() -> None:
    schema = {
        "$defs": {
            "Inner": {"type": "string", "maxLength": 80},
        },
        "properties": {"x": {"$ref": "#/$defs/Inner"}},
    }
    result = sanitize_for_anthropic(schema)
    assert "maxLength" not in result["$defs"]["Inner"]


def test_sanitize_is_idempotent() -> None:
    schema = StrategySpec.model_json_schema()
    once = sanitize_for_anthropic(schema)
    twice = sanitize_for_anthropic(once)
    assert once == twice


def test_strategy_spec_schema_after_sanitize_has_no_unsupported_keys() -> None:
    """The exact case that caused the live 400 — `maxItems` on `universe`."""
    sanitized = sanitize_for_anthropic(StrategySpec.model_json_schema())
    for key in UNSUPPORTED_KEYS:
        assert not _has_key_anywhere(sanitized, key), (
            f"sanitized StrategySpec schema still contains {key!r}"
        )


def test_critique_schema_after_sanitize_has_no_unsupported_keys() -> None:
    sanitized = sanitize_for_anthropic(CritiqueReport.model_json_schema())
    for key in UNSUPPORTED_KEYS:
        assert not _has_key_anywhere(sanitized, key), (
            f"sanitized CritiqueReport schema still contains {key!r}"
        )


def test_sanitize_preserves_supported_constructs() -> None:
    """`additionalProperties: false`, `enum`, `const`, `$ref`, and required
    arrays must NOT be stripped — those are exactly what the schema needs.
    """
    schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["a", "b"]},
            "ref": {"$ref": "#/$defs/X"},
        },
        "required": ["kind"],
        "additionalProperties": False,
        "$defs": {"X": {"const": "fixed"}},
    }
    assert sanitize_for_anthropic(schema) == schema
