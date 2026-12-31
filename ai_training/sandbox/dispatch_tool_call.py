"""Dispatch offline sandbox tool calls behind a single structured error-envelope boundary."""

from __future__ import annotations

from ai_training.sandbox.eval_calculator import eval_calculator
from ai_training.sandbox.lookup_fixture import lookup_fixture

DEFAULT_TOOLS: list[dict[str, object]] = [
    {"name": "calculator", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}},
    {"name": "lookup_fixture", "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "query": {"type": "string"}}, "required": ["domain", "query"]}},
]


def dispatch_tool_call(call: dict[str, object]) -> dict[str, object]:
    is_dict = isinstance(call, dict)
    call_id = str(call.get("id") or "call_0") if is_dict else "call_0"
    name = str(call.get("name") or "unknown") if is_dict else "unknown"

    try:
        if not is_dict:
            raise ValueError("tool call must be a dict")
        if "error" in call and call["error"] is not None:
            return {"id": call_id, "name": name, "status": "error", "error": str(call["error"])}
        args = call.get("arguments")
        if not isinstance(args, dict):
            raise ValueError("tool call arguments must be a dict")
        if name == "calculator":
            if "expr" not in args:
                raise ValueError("missing required argument: expr")
            return {"id": call_id, "name": "calculator", "status": "ok", "result": eval_calculator(args["expr"])}
        if name == "lookup_fixture":
            if "domain" not in args or "query" not in args:
                raise ValueError("missing required arguments: domain, query")
            res = lookup_fixture(args["domain"], args["query"])
            return {"id": call_id, "name": "lookup_fixture", "status": "ok", "result": res}
        raise ValueError(f"unknown tool: {name!r}")
    except Exception as exc:
        return {"id": call_id, "name": name, "status": "error", "error": str(exc)}
