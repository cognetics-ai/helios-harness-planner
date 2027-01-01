"""Check model-written JSON against a model-written JSON Schema, within safe limits.

Both sides come from a model, so the schema must not be able to hang the process. Regular
expressions can, and so can a few references that expand into each other.
"""

import json
from collections.abc import Iterator
from typing import Any, NoReturn

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from referencing import Registry

MAX_SCHEMA_BYTES = 20_000
MAX_SCHEMA_DEPTH = 20
MAX_REFERENCES = 16
MAX_INSTANCE_BYTES = 1_000_000
MAX_INSTANCE_DEPTH = 50
MAX_INSTANCE_NODES = 50_000

# The first two run a regular expression. The last compares every pair of items.
_BANNED = ("pattern", "patternProperties", "uniqueItems")
_REFERENCES = ("$ref", "$dynamicRef", "$recursiveRef")
# The keys below these are names that the author chose, not keywords.
_NAMED = frozenset({"properties", "$defs", "definitions", "dependentSchemas", "dependencies"})
# The values of these are data, not schemas.
_DATA = frozenset({"const", "enum", "default", "examples"})


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"{value} is not a JSON value")


def _keywords(schema: Any) -> Iterator[str]:
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            for key, value in node.items():
                yield key
                if key in _NAMED and isinstance(value, dict):
                    stack.extend(value.values())
                elif key not in _DATA:
                    stack.append(value)


def _check_size(value: Any, *, what: str, depth: int, nodes: int) -> None:
    level, count = [value], 0
    for _ in range(depth + 1):
        if not level:
            return
        count += len(level)
        if count > nodes:
            raise ValueError(f"the {what} has more than {nodes} values")
        level = [
            child
            for node in level
            if isinstance(node, dict | list)
            for child in (node.values() if isinstance(node, dict) else node)
        ]
    if level:
        raise ValueError(f"the {what} is nested deeper than {depth} levels")


def _parse(text: str, *, what: str, limit: int) -> Any:
    size = len(text.encode("utf-8"))
    if size > limit:
        raise ValueError(f"the {what} is {size} bytes; the limit is {limit}")
    return json.loads(text, parse_constant=_reject_constant)


def load_schema(text: str) -> dict[str, Any] | bool:
    """Parse a schema. Raise ``ValueError`` if it is invalid or could be too slow to apply."""
    schema = _parse(text, what="schema", limit=MAX_SCHEMA_BYTES)
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        raise ValueError("a JSON Schema must be an object or a boolean")
    if not isinstance(schema.get("$schema", ""), str):
        raise ValueError("$schema must be a string")
    _check_size(schema, what="schema", depth=MAX_SCHEMA_DEPTH, nodes=MAX_SCHEMA_BYTES)
    used = list(_keywords(schema))
    for name in _BANNED:
        if name in used:
            raise ValueError(f"{name} is not supported")
    if sum(used.count(name) for name in _REFERENCES) > MAX_REFERENCES:
        raise ValueError(f"a schema may use at most {MAX_REFERENCES} references")
    try:
        validator_for(schema, default=Draft202012Validator).check_schema(schema)
    except SchemaError as exc:
        raise ValueError(exc.message) from exc
    return schema


def check_instance(content: str, schema_text: str) -> None:
    """Raise if ``content`` is not JSON that satisfies the schema."""
    instance = _parse(content, what="artifact", limit=MAX_INSTANCE_BYTES)
    _check_size(instance, what="artifact", depth=MAX_INSTANCE_DEPTH, nodes=MAX_INSTANCE_NODES)
    schema = load_schema(schema_text)
    validator = validator_for(schema, default=Draft202012Validator)
    # An empty registry: a reference can never make the process fetch anything.
    validator(schema, registry=Registry()).validate(instance)
