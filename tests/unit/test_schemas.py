import json
from time import monotonic
from typing import Any

import pytest

from helios.schemas import MAX_INSTANCE_BYTES, check_instance, load_schema


def _nested(depth: int) -> Any:
    value: Any = {"type": "object"}
    for _ in range(depth):
        value = {"not": value}
    return value


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"properties": {"a": {"pattern": "(a+)+$"}}}, "pattern is not supported"),
        ({"patternProperties": {"^a": {}}}, "patternProperties is not supported"),
        ({"anyOf": [{"uniqueItems": True}]}, "uniqueItems is not supported"),
        ({"$defs": {"x": {"not": {"pattern": "a"}}}}, "pattern is not supported"),
        (_nested(25), "nested deeper than 20"),
        ({"description": "x" * 20_001}, "the limit is 20000"),
        ({"allOf": [{"$ref": "#/$defs/a"}] * 17}, "at most 16 references"),
        ({"type": "nonsense"}, "not valid under any"),
        ({"$schema": 1}, "must be a string"),
        ([1], "object or a boolean"),
    ],
)
def test_unsafe_schemas_are_refused(schema: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_schema(json.dumps(schema))


@pytest.mark.parametrize(
    "schema",
    [
        True,
        {"properties": {"pattern": {"type": "string"}, "uniqueItems": {"type": "integer"}}},
        {"const": {"pattern": "a+"}},
        {"enum": [{"pattern": 1}]},
        {"$defs": {"pattern": {"type": "object"}}, "$ref": "#/$defs/pattern"},
    ],
)
def test_names_and_data_are_not_keywords(schema: Any) -> None:
    assert load_schema(json.dumps(schema)) == schema


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[" * 60 + "]" * 60, "nested deeper than 50"),
        ('"' + "x" * MAX_INSTANCE_BYTES + '"', "the limit is 1000000"),
        (json.dumps([0] * 50_001), "more than 50000 values"),
        ("Infinity", "not a JSON value"),
    ],
)
def test_oversized_artifacts_are_refused(content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_instance(content, "true")


def test_references_cannot_multiply_the_work() -> None:
    definitions: dict[str, Any] = {
        f"a{n}": {"allOf": [{"$ref": f"#/$defs/a{n + 1}"}] * 2} for n in range(7)
    }
    schema = {"$defs": {**definitions, "a7": {"type": "integer"}}, "$ref": "#/$defs/a0"}
    started = monotonic()
    check_instance("1", json.dumps(schema))
    assert monotonic() - started < 2
