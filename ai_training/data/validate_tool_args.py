"""Validate RFC 8259 JSON tool arguments against flat required keys and primitive types."""

from __future__ import annotations

import json
import math
from typing import Any


def validate_tool_args(raw_args: str | dict[str, Any], schema: dict[str, Any]) -> tuple[bool, str]:
    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-RFC8259 JSON constant: {token}")

    def matches_type(val: Any, expected: str) -> bool | None:
        if expected == "string":
            return isinstance(val, str)
        if expected == "integer":
            return isinstance(val, int) and not isinstance(val, bool)
        if expected == "number":
            return not isinstance(val, bool) and (
                isinstance(val, int) or (isinstance(val, float) and math.isfinite(val))
            )
        if expected == "boolean":
            return isinstance(val, bool)
        if expected == "array":
            return isinstance(val, list)
        if expected == "object":
            return isinstance(val, dict)
        if expected == "null":
            return val is None
        return None

    def check_str_keys(root: Any) -> None:
        stack = [root]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                if not all(isinstance(k, str) for k in cur):
                    raise TypeError("tool argument keys must be strings")
                stack.extend(cur.values())
            elif isinstance(cur, (list, tuple)):
                stack.extend(cur)

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args, parse_constant=reject_constant)
        except (ValueError, TypeError) as exc:
            return False, f"invalid JSON tool arguments: {exc}"
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        return False, "tool arguments must be a JSON string or dict"

    if not isinstance(parsed, dict):
        return False, "tool arguments must decode to a JSON object"
    try:
        json.dumps(parsed, sort_keys=True, allow_nan=False)
        check_str_keys(parsed)
    except (TypeError, ValueError) as exc:
        return False, f"non-RFC8259 tool arguments: {exc}"

    schema_obj = {} if schema is None else schema
    if not isinstance(schema_obj, dict):
        return False, "tool parameter schema must be a dict"

    required = schema_obj.get("required", [])
    if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
        return False, "schema required must be a list of strings"
    for key in required:
        if key not in parsed:
            return False, f"missing required argument: {key}"

    properties = schema_obj.get("properties", {})
    if not isinstance(properties, dict):
        return False, "schema properties must be a dict"
    for key, prop_schema in properties.items():
        if key not in parsed:
            continue
        if not isinstance(prop_schema, dict):
            return False, f"property schema for '{key}' must be a dict"
        prop_type = prop_schema.get("type")
        if prop_type is None:
            continue
        if not isinstance(prop_type, str):
            return False, f"invalid schema type for '{key}'"
        matched = matches_type(parsed[key], prop_type)
        if matched is None:
            return False, f"unsupported schema type '{prop_type}' for '{key}'"
        if not matched:
            return False, f"argument '{key}' expected type '{prop_type}'"

    return True, ""
