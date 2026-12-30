"""Look up deterministic in-memory offline fixture records for weather and docs domains."""

from __future__ import annotations

FIXTURES: dict[str, dict[str, dict[str, object]]] = {
    "weather": {
        "jakarta": {"city": "Jakarta", "temp_c": 31, "condition": "humid"},
        "tokyo": {"city": "Tokyo", "temp_c": 18, "condition": "clear"},
        "london": {"city": "London", "temp_c": 14, "condition": "cloudy"},
        "san francisco": {"city": "San Francisco", "temp_c": 16, "condition": "foggy"},
    },
    "docs": {
        "fire-ai": {
            "topic": "fire-ai",
            "summary": "Primary Python tensor, autograd, fused kernel, and Safetensors engine.",
        },
        "muon": {
            "topic": "muon",
            "summary": "Orthogonalized momentum optimizer using 5-step Newton-Schulz iterations.",
        },
        "swa": {
            "topic": "swa",
            "summary": "Sliding-window attention interleaved 3:1 with global attention layers.",
        },
    },
}


def lookup_fixture(domain: str, query: str) -> dict[str, object]:
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("domain must be a non-empty string")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    dom_key = domain.strip().lower()
    if dom_key not in FIXTURES:
        raise ValueError(f"unknown fixture domain: {domain!r}")

    query_key = query.strip().lower()
    table = FIXTURES[dom_key]
    if query_key not in table:
        raise KeyError(f"unknown query {query!r} in domain {dom_key!r}")
    return dict(table[query_key])
