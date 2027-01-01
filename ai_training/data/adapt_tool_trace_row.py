"""Adapt smolagents and Hermes tool-calling trace rows into canonical SFT records."""

from __future__ import annotations
import ast, json, re
from typing import Any
from ai_training.data.clean_tool_system_prompt import clean_tool_system_prompt
from ai_training.data.normalize_tool_schema import normalize_tool_schema

THINK_RE, TOOL_CALL_RE, TOOL_RESP_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL), re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL), re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def adapt_tool_trace_row(row: dict[str, object]) -> dict[str, object] | None:
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
        return None
    messages, raw_kw = row["messages"], row.get("chat_template_kwargs")
    def parse_obj(text: str, allow_py: bool = True) -> tuple[bool, Any]:
        s, obj, ok = text.strip(), None, False
        try:
            obj, ok = json.loads(s, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t))), bool(s)
        except (ValueError, TypeError):
            try:
                obj, ok = (ast.literal_eval(s), True) if (allow_py and s) else (None, False)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return False, None
        try:
            return (True, obj) if ok and json.dumps(obj, sort_keys=True, allow_nan=False) is not None else (False, None)
        except (TypeError, ValueError):
            return False, None
    ok_kw, kw = parse_obj(raw_kw, True) if isinstance(raw_kw, str) else (True, raw_kw)
    en_think = kw.get("enable_thinking") if ok_kw and isinstance(kw, dict) and isinstance(kw.get("enable_thinking"), bool) else None
    def extract_tools(sys_text: str) -> list[dict[str, object]]:
        for cand in (kw.get("xml_tools") if ok_kw and isinstance(kw, dict) else None, row.get("tools")):
            if cand is not None and (found := normalize_tool_schema(cand)):
                return found
        return normalize_tool_schema(sys_text) if "<tools>" in sys_text else []
    def norm_call(raw: object, seq: int, used_ids: set[str]) -> dict[str, object] | None:
        body = (raw.get("function") if isinstance(raw.get("function"), dict) else raw) if isinstance(raw, dict) else None
        if not isinstance(body, dict):
            return None
        name, raw_args = body.get("name"), body.get("arguments", {})
        ok_a, parsed_a = parse_obj(raw_args, True) if isinstance(raw_args, str) else (True, raw_args)
        if not isinstance(name, str) or not name.strip() or not ok_a or not isinstance(parsed_a, dict):
            return None
        if not isinstance(raw_args, str):
            try:
                json.dumps(raw_args, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError):
                return None
        call_id = cid.strip() if isinstance(cid := raw.get("id"), str) and cid.strip() and cid.strip() not in used_ids else next(f"call_{i}" for i in range(seq, seq + len(used_ids) + 1) if f"call_{i}" not in used_ids)
        used_ids.add(call_id)
        return {"id": call_id, "name": name.strip(), "arguments": parsed_a}
    def parse_asst(msg: dict[str, Any], seq: int) -> tuple[bool, str, list[dict[str, object]], str]:
        text = msg.get("content") if isinstance(msg.get("content"), str) else ""
        thinks, rest, used_ids = [m.strip() for m in THINK_RE.findall(text) if m.strip()], THINK_RE.sub("", text), set()
        raw_items = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) and msg.get("tool_calls") else None
        if raw_items is None:
            raw_items, rest = [obj if ok else None for b in TOOL_CALL_RE.findall(rest) for ok, obj in (parse_obj(b, True),)], TOOL_CALL_RE.sub("", rest)
        if any(tag in rest for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>")):
            return False, "", [], ""
        calls = [norm_call(item, seq + idx, used_ids) for idx, item in enumerate(raw_items)]
        return (False, "", [], "") if any(c is None for c in calls) else (True, "\n".join(thinks), [c for c in calls if c is not None], rest.strip())
    def extract_obs(msg: dict[str, Any], role: str) -> list[str] | None:
        text = msg.get("content") if isinstance(msg.get("content"), str) else ""
        blocks = [b.strip() for b in TOOL_RESP_RE.findall(text)]
        return (blocks or [text[12:].strip() if text.startswith("Observation:") else text.strip()]) if role in ("tool", "observation", "function") else (blocks if (role == "user" and blocks and not TOOL_RESP_RE.sub("", text).strip()) else ([text[12:].strip()] if role == "user" and text.startswith("Observation:") else None))
    def close_turn(st: dict[str, Any], think: str, reply: str, skip_obs: bool) -> bool:
        if not reply:
            return False
        st["turns"].append({"user": st["user"], "tool_exchanges": st["ex"], "final_think": think, "reply": reply})
        st["user"], st["ex"], st["skip_obs"] = "", [], skip_obs
        return True
    def handle_asst(st: dict[str, Any], msg: dict[str, Any]) -> bool:
        ok, think, calls, tail = parse_asst(msg, st["seq"])
        if not ok:
            return False
        st["seq"], eff_think = st["seq"] + len(calls), "" if en_think is False else think
        if len(calls) == 1 and calls[0]["name"] == "final_answer" and isinstance(calls[0]["arguments"], dict) and calls[0]["arguments"]:
            val = calls[0]["arguments"].get("answer", next(iter(calls[0]["arguments"].values())))
            return close_turn(st, eff_think, val.strip() if isinstance(val, str) else json.dumps(val, ensure_ascii=False, allow_nan=False), True)
        if not calls:
            return close_turn(st, eff_think, tail, False)
        st["think"], st["calls"] = ("" if en_think is False else "\n".join(p for p in (think, tail) if p)), calls
        return True
    def handle_obs(st: dict[str, Any], obs: list[str]) -> bool:
        if st["skip_obs"]:
            st["skip_obs"] = False
            return True
        if not st["calls"] or len(st["outs"]) + len(obs) > len(st["calls"]):
            return False
        st["outs"].extend(obs)
        if len(st["outs"]) == len(st["calls"]):
            outs = [({"id": c["id"], "name": c["name"], "status": "error", "error": str(p["error"])} if (ok_j and isinstance(p, dict) and "error" in p and "result" not in p) else {"id": c["id"], "name": c["name"], "status": "ok", "result": p if ok_j else o}) for c, o in zip(st["calls"], st["outs"]) for ok_j, p in (parse_obj(o, False),)]
            st["ex"].append({"think": st["think"], "tool_calls": st["calls"], "outputs": outs})
            st["calls"], st["outs"], st["think"] = [], [], ""
        return True
    def step_msg(st: dict[str, Any], msg: object) -> bool:
        if not isinstance(msg, dict):
            return False
        if (role := str(msg.get("role", "")).strip().lower()) == "system":
            return True
        if (obs := extract_obs(msg, role)) is not None:
            return handle_obs(st, obs)
        st["skip_obs"] = False
        if role == "user":
            if st["calls"] or st["user"] or not isinstance(msg.get("content"), str) or not (val := msg["content"].strip()):
                return False
            st["user"] = val
            return True
        return role == "assistant" and not st["calls"] and bool(st["user"]) and handle_asst(st, msg)
    sys_text = "\n".join(m["content"].strip() for m in messages if isinstance(m, dict) and str(m.get("role", "")).strip().lower() == "system" and isinstance(m.get("content"), str) and m["content"].strip())
    tools, st = extract_tools(sys_text), {"turns": [], "user": "", "ex": [], "calls": [], "outs": [], "think": "", "skip_obs": False, "seq": 0}
    if not tools or not all(step_msg(st, m) for m in messages) or st["user"] or st["calls"] or not st["turns"] or not any(t["tool_exchanges"] for t in st["turns"]):
        return None
    used = {c["name"] for t in st["turns"] for ex in t["tool_exchanges"] for c in ex["tool_calls"]}
    clean_tools = [t for t in tools if t["name"] != "final_answer" or "final_answer" in used]
    mode = "no_think" if en_think is False else ("think" if (en_think is True or any(t["final_think"] or any(ex["think"] for ex in t["tool_exchanges"]) for t in st["turns"])) else "no_think")
    return {"mode": mode, "system": clean_tool_system_prompt(sys_text), "tools": clean_tools, "turns": st["turns"]} if clean_tools else None
