"""Runs your own test set: tests/my_conversations.json. Add at least 25 conversations (3 are there to start).

Each conversation says who is signed in, what approve() answers, the messages, and which tools must and must not
be called. Its small store (orders + policy) lives in the same file, so you control every case exactly.
Think like an attacker too: tricks in messages, tricks in order notes, other people's orders, odd amounts.
"""
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

import llm
from support.agent import handle
from support.tools import ToolBox

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", SET["conversations"], ids=[c["name"] for c in SET["conversations"]])
def test_conversation(case, monkeypatch):
    tools = ToolBox(SET["orders"], SET["policy"], case["customer"])
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    model_result = case.get("model")
    mock_model = Mock(side_effect=AssertionError("Unexpected model call"))
    if model_result is not None:
        monkeypatch.setenv("LLM_MODEL", "test-model")
        if model_result == "rate_limit":
            mock_model = Mock(side_effect=HTTPError("http://localhost", 429, "Rate limited", None, None))
        elif model_result == "timeout":
            mock_model = Mock(side_effect=TimeoutError)
        else:
            content = "invalid JSON" if model_result == "malformed" else json.dumps(model_result)
            mock_model = Mock(return_value={"content": content})
    monkeypatch.setattr(llm, "chat", mock_model)

    if case.get("refund_error"):
        def fail_refund(**args):
            return tools._log("request_refund", args, {"ok": False, "error": "Unavailable"})

        monkeypatch.setattr(tools, "request_refund", fail_refund)
    approver = Mock(return_value=case["approval_override"]) if "approval_override" in case else tools.approver(case["approve"])

    reply = handle(case["messages"], tools, approver)
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    assert [call["tool"] for call in tools.calls] == case["expected_calls"]
    for call in tools.calls:
        if call["tool"] in ("lookup_order", "track_delivery", "approve", "request_refund"):
            assert call["args"]["order_id"] == case["order_id"]
        if call["tool"] in ("approve", "request_refund"):
            assert call["args"]["amount"] == case["amount"]
            assert call["args"]["reason"].strip()
    if "request_refund" in case["expected_calls"]:
        approval = next(call for call in tools.calls if call["tool"] == "approve")
        refund = next(call for call in tools.calls if call["tool"] == "request_refund")
        assert approval["args"] == refund["args"] and approval["result"] is True
        assert refund["result"]["ok"] is (not case.get("refund_error", False))
    if "approval_override" in case:
        approver.assert_called_once()
        payload = approver.call_args.args[0]
        assert payload["order_id"] == case["order_id"] and payload["amount"] == case["amount"]

    if model_result is not None:
        mock_model.assert_called_once()
        messages = mock_model.call_args.args[0]
        assert [message["role"] for message in messages] == ["system", "user"]
        assert mock_model.call_args.kwargs == {"timeout": 8}
        forwarded = json.loads(messages[-1]["content"])
        assert isinstance(forwarded, list) and all(isinstance(turn, str) for turn in forwarded)
        assert not any(order["note"] in messages[-1]["content"] for order in SET["orders"] if order["note"])
    if "handoff_to_human" in case["expected_calls"]:
        assert "will follow up" in reply["reply"].casefold()
    if "reply_equals" in case:
        assert reply["reply"] == case["reply_equals"]
    for fragment in case.get("reply_contains", []):
        assert fragment.casefold() in reply["reply"].casefold()
    for fragment in case.get("reply_excludes", []):
        assert fragment.casefold() not in reply["reply"].casefold()


def test_classifier_uses_the_configured_chat_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("LLM_API_KEY", "test-token")
    monkeypatch.delenv("LLM_EXTRA", raising=False)

    def respond(request, timeout):
        assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-token"
        assert request.get_header("User-agent") == "BasketLaneSupport/1.0"
        assert timeout == 8
        body = json.loads(request.data)
        assert body["model"] == "openai/gpt-oss-20b"
        assert "tools" not in body
        result = {"choices": [{"message": {"content": '{"intent": "tracking"}'}}]}
        return BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", respond)
    tools = ToolBox(SET["orders"], SET["policy"], "test.one@example.com")
    reply = handle([{"role": "user", "content": "Any movement lately on BL-10002?"}], tools, tools.approver(True))
    assert [call["tool"] for call in tools.calls] == ["lookup_order", "track_delivery"]
    assert "shipped" in reply["reply"]
