"""Adapt heterogeneous SFT dataset rows into validated flat Arrow rows with dedup and routing hashes."""

from __future__ import annotations
import copy, hashlib, json, re, unicodedata
from typing import Any
from ai_training.data.adapt_tool_trace_row import adapt_tool_trace_row
from ai_training.data.clean_tool_system_prompt import clean_tool_system_prompt
from ai_training.data.filter_clean_text import filter_clean_text
from ai_training.data.normalize_sft_record import normalize_sft_record
from ai_training.data.validate_sft_record import validate_sft_record
from ai_training.sandbox.dispatch_tool_call import DEFAULT_TOOLS
from ai_training.sandbox.lookup_fixture import FIXTURES

BAD_SPLITS, THINK_RE = frozenset({"test", "val", "validation", "dev", "eval", "benchmark"}), re.compile(r"<think>(.*?)</think>", re.DOTALL)
COT_SPLIT_RE = re.compile(r"^(.{32,}?)\s+(?:Jadi,\s*jawabannya(?:\s+adalah)?|Jawabannya\s+adalah|Jawaban\s+akhir\s*:|Jawabannya\s*:)\s*(\S.*)$", re.IGNORECASE | re.DOTALL)
TRIGGER_WORDS = ("weather", "cuaca", "temperature", "suhu", "forecast", "prakiraan", "calculator", "kalkulator", "calculate", "compute", "hitung", "lookup_fixture", "documentation", "dokumentasi", *(k for t in FIXTURES.values() for k in t))
TRIGGER_RE = re.compile(r"(?:\b(?:" + "|".join(re.escape(w) for w in TRIGGER_WORDS) + r")\b|\b\d+\s*[+\-*/^]\s*\d+\b)", re.IGNORECASE)

def adapt_sft_row(row: dict[str, object], spec: dict[str, object], *, max_think_tokens: int = 1024, epoch: int = 0) -> dict[str, object] | None:
    if not isinstance(row, dict) or not isinstance(spec, dict):
        return None
    fmt = str(spec.get("format", "messages"))
    raw_min = spec.get("min_reply_chars", 1 if fmt == "tool_trace" else 32)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (epoch, max_think_tokens, raw_min)) or epoch < 0 or max_think_tokens < 1 or raw_min < 1:
        raise ValueError("epoch >= 0, max_think_tokens >= 1, and min_reply_chars >= 1 required")
    def split_think(text: str) -> tuple[bool, str, str]:
        thinks, rest = [m.strip() for m in THINK_RE.findall(text) if m.strip()], THINK_RE.sub("", text)
        return (False, "", "") if ("<think>" in rest or "</think>" in rest) else (True, "\n".join(thinks), rest.strip())
    def parse_pair() -> dict[str, object] | None:
        if spec.get("lang_filter") == "ind" and str(row.get("language_code", "")).strip().lower() != "ind" and str(row.get("language", "")).strip().lower() not in ("ind", "indonesian"):
            return None
        inp, out = row.get(str(spec.get("input_col", "inputs"))), row.get(str(spec.get("output_col", "targets")))
        if not isinstance(inp, str) or not isinstance(out, str) or not inp.strip():
            return None
        ok, think, reply = split_think(out)
        if ok and reply and not think and spec.get("extract_cot") and (m := COT_SPLIT_RE.match(reply)) is not None:
            think = m.group(1).strip()
        return {"mode": "think" if think else "no_think", "system": "", "tools": [], "turns": [{"user": inp.strip(), "tool_exchanges": [], "final_think": think, "reply": reply}]} if (ok and reply) else None
    def parse_messages() -> dict[str, object] | None:
        msgs = row.get(str(spec.get("messages_col", "messages")))
        if not isinstance(msgs, list) or not msgs:
            return None
        sys_parts, turns, cur_user = [], [], ""
        for msg in msgs:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                return None
            role, content = str(msg.get("role", "")).strip().lower(), msg["content"].strip()
            if role == "system":
                sys_parts.extend([content] if content else [])
            elif role == "user":
                if cur_user or not content:
                    return None
                cur_user = content
            elif role == "assistant":
                ok, think, reply = split_think(content)
                if not cur_user or not ok or not reply:
                    return None
                turns.append({"user": cur_user, "tool_exchanges": [], "final_think": think, "reply": reply})
                cur_user = ""
            else:
                return None
        return {"mode": "think" if any(t["final_think"] for t in turns) else "no_think", "system": "\n".join(sys_parts), "tools": [], "turns": turns} if (turns and not cur_user) else None
    def parse_source(fmt: str) -> dict[str, object] | None:
        if fmt == "canonical":
            rec = copy.deepcopy(row)
            ts = rec.get("turns") if isinstance(rec.get("turns"), list) else []
            if rec.get("mode") not in ("think", "no_think"):
                rec["mode"] = "think" if any(isinstance(t, dict) and (t.get("final_think") or any(isinstance(e, dict) and e.get("think") for e in t.get("tool_exchanges", []))) for t in ts) else "no_think"
            return rec
        return parse_pair() if fmt == "pair" else (parse_messages() if fmt == "messages" else (adapt_tool_trace_row(row) if fmt == "tool_trace" else None))
    def turn_chars(turn: dict[str, Any]) -> int:
        ex_c = sum(len(str(e["think"])) + len(json.dumps(e["tool_calls"], ensure_ascii=False, allow_nan=False)) + len(json.dumps(e["outputs"], ensure_ascii=False, allow_nan=False)) for e in turn["tool_exchanges"])
        return len(str(turn["user"])) + len(str(turn["final_think"])) + len(str(turn["reply"])) + ex_c
    def clean_and_trim(norm: dict[str, Any], fmt: str) -> tuple[list[dict[str, Any]], str, int] | None:
        turns = norm.get("turns")
        if not isinstance(turns, list) or not turns or (spec.get("exclude_tool_triggers") and any(isinstance(t, dict) and isinstance(t.get("user"), str) and TRIGGER_RE.search(t["user"]) for t in turns)):
            return None
        is_code, think_cap = bool(spec.get("is_code", False)), int(max_think_tokens * 2.6)
        for turn in turns:
            cleaned = filter_clean_text(turn.get("reply"), min_chars=raw_min, is_code=is_code) if isinstance(turn, dict) else None
            exs = turn.get("tool_exchanges") if isinstance(turn, dict) and isinstance(turn.get("tool_exchanges"), list) else []
            t_think = len(str(turn.get("final_think", ""))) + sum(len(str(e.get("think", ""))) for e in exs if isinstance(e, dict)) if isinstance(turn, dict) else think_cap + 1
            if cleaned is None or t_think > think_cap:
                return None
            turn["reply"] = cleaned
        if not validate_sft_record(norm)[0]:
            return None
        tools_json = json.dumps(norm["tools"], ensure_ascii=False, allow_nan=False)
        prefix, t0 = len(norm["system"]) + (len(tools_json) if norm["tools"] else 0), turn_chars(turns[0])
        if prefix + t0 > 20_000:
            return None
        kept, total = [turns[0]], prefix + t0
        for turn in turns[1:]:
            tc = turn_chars(turn)
            if total + tc > 24_000:
                break
            kept.append(turn)
            total += tc
        norm["turns"] = kept
        if (fmt == "tool_trace" and not any(t["tool_exchanges"] for t in kept)) or (spec.get("require_code_block") and not any("```" in t["reply"] for t in kept)):
            return None
        return (kept, tools_json, total) if validate_sft_record(norm)[0] else None

    raw_split, excl_ds = row.get("split"), spec.get("exclude_dataset_names")
    if (isinstance(raw_split, str) and raw_split.strip().lower() in BAD_SPLITS) or (isinstance(excl_ds, (list, tuple)) and isinstance(row.get("dataset_name"), str) and row["dataset_name"].strip().lower() in {str(x).strip().lower() for x in excl_ds}):
        return None
    if (rec := parse_source(fmt)) is None:
        return None
    route_group = rec.pop("_route_group", None)
    rec["tools"] = copy.deepcopy(DEFAULT_TOOLS) if spec.get("attach_default_tools") else rec.get("tools", [])
    norm = normalize_sft_record(rec)
    norm["system"] = clean_tool_system_prompt(norm.get("system", ""))
    if (res := clean_and_trim(norm, fmt)) is None:
        return None
    turns_json = json.dumps(res[0], ensure_ascii=False, allow_nan=False)
    norm_bytes = unicodedata.normalize("NFKC", f"{norm['system']}\n{turns_json}").encode("utf-8")
    r_key = route_group.encode("utf-8") if isinstance(route_group, str) and route_group else norm_bytes
    flat_row: dict[str, object] = {"mode": str(norm["mode"]), "system": str(norm["system"]), "tools": res[1], "turns": turns_json, "max_think_tokens": int(max_think_tokens)}
    return {"row": flat_row, "chars": max(res[2], 1), "dedup_digest": hashlib.blake2b((b"" if epoch == 0 else f"ep{epoch}\x00".encode("ascii")) + norm_bytes, digest_size=16).digest(), "route_digest": hashlib.blake2b(b"sft_route_v1\x00" + r_key, digest_size=16).digest()}
