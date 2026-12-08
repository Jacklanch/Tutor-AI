"""Tests for the Anthropic adapter. No network: we test the pure translation
functions, and give AnthropicProvider a stand-in client that records requests."""

from types import SimpleNamespace

import pytest
from anthropic.types import Message as AnthropicMessage

from tutor.llm.anthropic import (
    AnthropicProvider,
    from_anthropic_response,
    to_anthropic_message,
    to_anthropic_tool,
)
from tutor.llm.types import (
    Message,
    ProviderBlock,
    StopReason,
    TextBlock,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)


def api_response(content, stop_reason="end_turn", **usage) -> AnthropicMessage:
    """Build a real SDK response object from a dict shaped like the API's JSON."""
    return AnthropicMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20, **usage},
        }
    )


# ── Outbound ─────────────────────────────────────────────────────────────────


def test_user_text_message():
    assert to_anthropic_message(Message.user("hi")) == {
        "role": "user",
        "content": [{"type": "text", "text": "hi"}],
    }


def test_assistant_tool_call():
    m = Message("assistant", [TextBlock("Checking."), ToolCall("t1", "lookup", {"q": "x"})])
    assert to_anthropic_message(m)["content"] == [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "x"}},
    ]


def test_tool_result_and_error_flag():
    m = Message("user", [ToolResult("t1", "boom", is_error=True)])
    assert to_anthropic_message(m)["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True}
    ]


def test_tool_results_are_moved_before_text():
    # The API returns a 400 if text comes before tool_result in a user message.
    m = Message("user", [TextBlock("also..."), ToolResult("t1", "a"), ToolResult("t2", "b")])
    types = [b["type"] for b in to_anthropic_message(m)["content"]]
    assert types == ["tool_result", "tool_result", "text"]
    ids = [b.get("tool_use_id") for b in to_anthropic_message(m)["content"][:2]]
    assert ids == ["t1", "t2"]  # order among results is preserved


def test_tool_spec():
    spec = ToolSpec("lookup", "Look something up.", {"type": "object", "properties": {}})
    assert to_anthropic_tool(spec) == {
        "name": "lookup",
        "description": "Look something up.",
        "input_schema": {"type": "object", "properties": {}},
    }


# ── Inbound ──────────────────────────────────────────────────────────────────


def test_text_response():
    r = from_anthropic_response(api_response([{"type": "text", "text": "Hello"}]))
    assert r.message == Message("assistant", [TextBlock("Hello")])
    assert r.stop_reason is StopReason.END_TURN
    assert r.usage == Usage(input_tokens=100, output_tokens=20)  # None cache -> 0


def test_tool_use_response():
    resp = api_response(
        [
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
        ],
        stop_reason="tool_use",
    )
    r = from_anthropic_response(resp)
    assert r.stop_reason is StopReason.TOOL_USE
    assert r.tool_calls == [ToolCall("toolu_1", "lookup", {"q": "x"})]
    assert r.text == "Let me check."


def test_cache_usage_is_mapped():
    resp = api_response(
        [{"type": "text", "text": "x"}],
        cache_creation_input_tokens=5000,
        cache_read_input_tokens=3000,
    )
    u = from_anthropic_response(resp).usage
    assert (u.cache_write_tokens, u.cache_read_tokens) == (5000, 3000)
    assert u.total_input_tokens == 8100


THINKING = {"type": "thinking", "thinking": "", "signature": "EqQBCkgIARABGAIi..."}


def test_thinking_blocks_are_kept_as_provider_blocks():
    r = from_anthropic_response(api_response([THINKING, {"type": "text", "text": "Answer"}]))
    assert r.message.content == (ProviderBlock("anthropic", THINKING), TextBlock("Answer"))
    assert r.text == "Answer"  # helpers ignore provider blocks


def test_redacted_thinking_is_kept_too():
    redacted = {"type": "redacted_thinking", "data": "encrypted..."}
    r = from_anthropic_response(api_response([redacted, {"type": "text", "text": "x"}]))
    assert r.message.content[0] == ProviderBlock("anthropic", redacted)


def test_thinking_round_trips_unchanged_with_tool_call():
    # The real case from scripts/m1_smoke.py: thinking, then a tool call. Sending the
    # response back as history must reproduce the API's blocks exactly, signature included.
    content = [
        THINKING,
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
    ]
    r = from_anthropic_response(api_response(content, stop_reason="tool_use"))
    assert to_anthropic_message(r.message)["content"] == content


def test_other_providers_blocks_are_not_sent_to_anthropic():
    m = Message("assistant", [ProviderBlock("openai", {"type": "reasoning"}), TextBlock("hi")])
    assert to_anthropic_message(m)["content"] == [{"type": "text", "text": "hi"}]


def test_unsupported_blocks_are_dropped_with_a_warning(caplog):
    server_call = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    r = from_anthropic_response(api_response([server_call, {"type": "text", "text": "x"}]))
    assert r.message.content == (TextBlock("x"),)
    assert "server_tool_use" in caplog.text


def test_round_trip_assistant_message():
    # A response, sent back as history, must produce the same API content.
    content = [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
    ]
    r = from_anthropic_response(api_response(content, stop_reason="tool_use"))
    assert to_anthropic_message(r.message)["content"] == content


# ── The provider, with a stand-in client ─────────────────────────────────────


class RecordingClient:
    """Mimics `client.messages.create(...)`: records kwargs, returns a canned reply."""

    def __init__(self, reply: AnthropicMessage):
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)
        self._reply = reply

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self._reply


@pytest.fixture
def client():
    return RecordingClient(api_response([{"type": "text", "text": "ok"}]))


def test_provider_builds_request(client):
    provider = AnthropicProvider(model="claude-haiku-5-5", client=client)
    spec = ToolSpec("lookup", "Look up.", {"type": "object", "properties": {}})
    r = provider.complete(system="Be brief.", messages=[Message.user("hi")], tools=[spec])

    req = client.requests[0]
    assert req["model"] == "claude-haiku-5-5"
    assert req["system"] == "Be brief."
    assert req["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert req["tools"][0]["name"] == "lookup"
    assert r.text == "ok"


def test_provider_omits_tools_when_none(client):
    AnthropicProvider(client=client).complete(system="", messages=[Message.user("hi")])
    assert "tools" not in client.requests[0]


def test_model_comes_from_env(client, monkeypatch):
    monkeypatch.setenv("TUTOR_MODEL", "claude-sonnet-5-5")
    assert AnthropicProvider(client=client).model == "claude-sonnet-5-5"
