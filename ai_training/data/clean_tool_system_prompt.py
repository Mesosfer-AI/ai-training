"""Strip raw XML tool schemas and tool-call tag instructions from upstream SFT system prompts."""

from __future__ import annotations

import re

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
XML_TOOL_BLOCK_RE = re.compile(
    r"<(tools|tool_call|tool_response)>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
THINK_DIRECTIVE_RE = re.compile(r"(?:^|[ \t]+)/(?:no_)?think(?=[ \t]|$)", re.IGNORECASE)
DROP_LINE_MARKERS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<tools>",
    "</tools>",
    "xml_tools",
    "function calling ai model",
    "provided with function signatures",
    "pydantic model json schema",
    "you may call one or more functions",
    "don't make assumptions about what values to plug into functions",
)
DROP_EXACT_LINES: frozenset[str] = frozenset(
    {
        "# tools",
        "here are the available tools:",
    }
)


def clean_tool_system_prompt(sys_text: str) -> str:
    if not isinstance(sys_text, str):
        return DEFAULT_SYSTEM_PROMPT
    stripped = XML_TOOL_BLOCK_RE.sub(r"<\1></\1>", sys_text)
    kept: list[str] = []
    for line in stripped.splitlines():
        normalized = line.strip().lower()
        if not normalized:
            kept.append("")
            continue
        if normalized in DROP_EXACT_LINES or any(marker in normalized for marker in DROP_LINE_MARKERS):
            continue
        cleaned_line = THINK_DIRECTIVE_RE.sub("", line).strip() if THINK_DIRECTIVE_RE.search(line) else line
        if not cleaned_line:
            continue
        kept.append(cleaned_line)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", "\n".join(kept)).strip()
    return cleaned if cleaned else DEFAULT_SYSTEM_PROMPT
