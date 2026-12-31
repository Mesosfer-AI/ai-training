"""Normalize raw OpenAI, XML, or direct tool definitions into validate_sft_record schemas."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from ai_training.types.special_tokens import SpecialTokenTable

TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
VALID_SCHEMA_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object", "null"})
TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "text": "string",
    "int": "integer",
    "float": "number",
    "double": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
    "none": "null",
}


def normalize_tool_schema(raw_tools: object) -> list[dict[str, object]]:
    tok_literals = SpecialTokenTable().literals

    def reject_const(token: str) -> Any:
        raise ValueError(f"invalid JSON constant: {token}")

    def parse_literal(text: str) -> object:
        s = text.strip()
        if not s:
            return None
        try:
            obj = json.loads(s, parse_constant=reject_const)
        except (ValueError, TypeError):
            try:
                obj = ast.literal_eval(s)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return None
        try:
            json.dumps(obj, allow_nan=False)
        except (TypeError, ValueError):
            return None
        return obj

    def parse_struct_items(raw: object) -> list[object]:
        if isinstance(raw, dict):
            return [raw]
        if isinstance(raw, list):
            return [x for elem in raw for x in parse_struct_items(elem)]
        if not isinstance(raw, str) or not raw.strip():
            return []
        blocks = [m.strip() for m in TOOLS_BLOCK_RE.findall(raw) if m.strip()]
        chunks = blocks if blocks else [raw.strip()]
        items: list[object] = []
        for chunk in chunks:
            parsed = parse_literal(chunk)
            if isinstance(parsed, (dict, list)):
                items.extend(parse_struct_items(parsed))
            elif "\n" in chunk:
                for line in chunk.splitlines():
                    item = parse_literal(line) if line.strip() else None
                    items.extend(parse_struct_items(item) if isinstance(item, (dict, list)) else [])
        return items

    def normalize_type(raw_type: object, prop_obj: dict[str, Any]) -> str:
        if isinstance(raw_type, str):
            low = raw_type.strip().lower()
            mapped = TYPE_ALIASES.get(low, low)
            return mapped if mapped in VALID_SCHEMA_TYPES else "string"
        if isinstance(raw_type, list):
            cands = [TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in raw_type if isinstance(t, str)]
            non_null = [t for t in cands if t in VALID_SCHEMA_TYPES and t != "null"]
            return non_null[0] if non_null else ("null" if "null" in cands else "string")
        for union_key in ("anyOf", "oneOf"):
            variants = prop_obj.get(union_key)
            if isinstance(variants, list):
                found = [normalize_type(v.get("type"), v) for v in variants if isinstance(v, dict) and "type" in v]
                non_null = [t for t in found if t != "null"]
                if non_null:
                    return non_null[0]
        return "string"

    def normalize_params(raw_params: object) -> dict[str, object]:
        params = parse_literal(raw_params) if isinstance(raw_params, str) else raw_params
        if not isinstance(params, dict):
            return {"type": "object", "properties": {}, "required": []}
        raw_props = params.get("properties")
        props = {k: {"type": normalize_type(v.get("type"), v)} for k, v in raw_props.items() if isinstance(k, str) and k.strip() and isinstance(v, dict)} if isinstance(raw_props, dict) else {}
        raw_req = params.get("required")
        req = list(dict.fromkeys(x for x in raw_req if isinstance(x, str) and x.strip())) if isinstance(raw_req, list) else []
        return {"type": "object", "properties": props, "required": req}

    def unwrap_entry(entry: object) -> dict[str, object] | None:
        item = parse_literal(entry) if isinstance(entry, str) else entry
        if not isinstance(item, dict):
            return None
        body = item.get("function") if item.get("type") == "function" and isinstance(item.get("function"), dict) else item
        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or any(lit in name for lit in tok_literals):
            return None
        norm = {"name": name.strip(), "parameters": normalize_params(body.get("parameters"))}
        try:
            json.dumps(norm, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            return None
        return norm

    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for entry in parse_struct_items(raw_tools):
        norm = unwrap_entry(entry)
        if norm is not None and str(norm["name"]) not in seen:
            seen.add(str(norm["name"]))
            out.append(norm)
    return out
