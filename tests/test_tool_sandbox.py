"""Verify zero-RCE offline calculator, fixture lookup, and tool-call dispatch."""

from __future__ import annotations

from ai_training.sandbox.dispatch_tool_call import dispatch_tool_call
from ai_training.sandbox.eval_calculator import eval_calculator
from ai_training.sandbox.lookup_fixture import lookup_fixture


def test_tool_sandbox() -> None:
    assert eval_calculator("6*7") == 42
    assert eval_calculator("-(3 + 4) * 2 + 10 // 3 + 7 % 4") == -8
    assert eval_calculator("2 ** 10") == 1024
    assert eval_calculator("(-2) ** 3") == -8
    assert eval_calculator("(-1) ** 2.0") == 1.0
    assert abs(eval_calculator("10 / 4") - 2.5) < 1e-12

    ok_calc = dispatch_tool_call({"id": "c1", "name": "calculator", "arguments": {"expr": "6*7"}})
    assert ok_calc == {"id": "c1", "name": "calculator", "status": "ok", "result": 42}

    adversarial = [
        "9**101",
        "2**-101",
        "1e300 * 1e300",
        "1e12 * 1e12",
        "(-1)**0.5",
        "True + 1",
        "False * 5",
        "1+" * 140,
        "1+" * 65 + "1",
        "__import__('os').system('id')",
        "1 / 0",
        "",
        "   ",
    ]
    for idx, expr in enumerate(adversarial):
        env = dispatch_tool_call({"id": f"bad_{idx}", "name": "calculator", "arguments": {"expr": expr}})
        assert env["id"] == f"bad_{idx}"
        assert env["name"] == "calculator"
        assert env["status"] == "error", f"expected error for adversarial expr: {expr!r}"
        assert isinstance(env.get("error"), str) and len(env["error"]) > 0

    non_str_env = dispatch_tool_call({"id": "bad_type", "name": "calculator", "arguments": {"expr": 42}})
    assert non_str_env["status"] == "error"

    wx = lookup_fixture("weather", "Jakarta")
    assert wx["temp_c"] == 31 and wx["condition"] == "humid"
    wx_env = dispatch_tool_call(
        {"id": "c2", "name": "lookup_fixture", "arguments": {"domain": "weather", "query": "tokyo"}}
    )
    assert wx_env["status"] == "ok" and wx_env["result"]["temp_c"] == 18

    doc_env = dispatch_tool_call(
        {"id": "c3", "name": "lookup_fixture", "arguments": {"domain": "docs", "query": "fire-ai"}}
    )
    assert doc_env["status"] == "ok" and "summary" in doc_env["result"]

    err_query = dispatch_tool_call(
        {"id": "c4", "name": "lookup_fixture", "arguments": {"domain": "weather", "query": "atlantis"}}
    )
    assert err_query["status"] == "error" and err_query["id"] == "c4"

    err_domain = dispatch_tool_call(
        {"id": "c5", "name": "lookup_fixture", "arguments": {"domain": "unknown_dom", "query": "x"}}
    )
    assert err_domain["status"] == "error" and err_domain["id"] == "c5"

    err_tool = dispatch_tool_call({"id": "c6", "name": "python_sandbox", "arguments": {"code": "1+1"}})
    assert err_tool["status"] == "error" and err_tool["name"] == "python_sandbox"

    err_pre = dispatch_tool_call({"id": "c7", "name": "unknown", "error": "malformed tool call JSON"})
    assert err_pre == {
        "id": "c7",
        "name": "unknown",
        "status": "error",
        "error": "malformed tool call JSON",
    }

    print("TEST_TOOL_SANDBOX_PASS")


if __name__ == "__main__":
    test_tool_sandbox()
