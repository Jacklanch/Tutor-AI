"""Tests for the provider-neutral types (M1). No API calls; run with `uv run pytest`."""

import dataclasses

import pytest

from tutor.llm.types import (
    LLMResponse,
    Message,
    StopReason,
    TextBlock,
    ToolCall,
    ToolResult,
    Usage,
)


# A fixture is a reusable piece of test data: pytest passes it to any test that
# names it as a parameter. This one mimics a real Claude reply: text, a tool call,
# more text, and a second (parallel) tool call.
@pytest.fixture
def mixed_message() -> Message:
    return Message(
        "assistant",
        [
            TextBlock("Let me check your progress."),
            ToolCall("t1", "get_learner_profile", {"learner_id": "jack"}),
            TextBlock("And the material."),
            ToolCall("t2", "search_material", {"query": "list comprehensions"}),
        ],
    )


# ── Message ──────────────────────────────────────────────────────────────────


def test_user_constructor():
    m = Message.user("hello")
    assert m.role == "user"
    assert m.content == (TextBlock("hello"),)


def test_text_joins_text_blocks_with_newlines(mixed_message):
    assert mixed_message.text == "Let me check your progress.\nAnd the material."


def test_tool_calls_keeps_only_calls_in_order(mixed_message):
    assert [c.id for c in mixed_message.tool_calls] == ["t1", "t2"]


def test_empty_message_helpers():
    m = Message("assistant")
    assert m.text == ""
    assert m.tool_calls == []  # empty list, so `if response.tool_calls:` works


def test_content_list_is_stored_as_tuple():
    m = Message("user", [TextBlock("a")])
    assert isinstance(m.content, tuple)


def test_tool_results_live_in_user_messages():
    # Design decision 2: there is no "tool" role.
    m = Message("user", [ToolResult("t1", "ok")])
    assert m.text == ""
    assert m.tool_calls == []


# ── Immutability (frozen=True) ───────────────────────────────────────────────


def test_message_fields_cannot_be_reassigned():
    m = Message.user("hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.role = "assistant"


def test_message_content_cannot_be_appended_to():
    m = Message.user("hi")
    with pytest.raises(AttributeError):
        m.content.append(TextBlock("sneaky"))


def test_blocks_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TextBlock("a").text = "b"


def test_equal_messages_compare_equal():
    # Dataclasses compare by value, which the adapter round-trip tests rely on.
    assert Message.user("hi") == Message("user", [TextBlock("hi")])


# ── LLMResponse ──────────────────────────────────────────────────────────────


def test_response_delegates_to_message(mixed_message):
    r = LLMResponse(mixed_message, StopReason.TOOL_USE)
    assert r.text == mixed_message.text
    assert r.tool_calls == mixed_message.tool_calls


# ── StopReason ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("end_turn", StopReason.END_TURN),
        ("tool_use", StopReason.TOOL_USE),
        ("max_tokens", StopReason.MAX_TOKENS),
        ("refusal", StopReason.REFUSAL),
        ("model_context_window_exceeded", StopReason.CONTEXT_WINDOW_EXCEEDED),
    ],
)
def test_stop_reason_from_anthropic_strings(raw, expected):
    assert StopReason(raw) is expected


@pytest.mark.parametrize("raw", ["some_future_reason", "", None, 42])
def test_unknown_stop_reason_degrades_instead_of_crashing(raw):
    assert StopReason(raw) is StopReason.UNKNOWN


# ── Usage ────────────────────────────────────────────────────────────────────


def test_total_input_counts_all_three_buckets():
    u = Usage(input_tokens=200, output_tokens=50, cache_write_tokens=10_000)
    assert u.total_input_tokens == 10_200


def test_usage_defaults_to_zero():
    assert Usage().total_input_tokens == 0
    assert Usage().output_tokens == 0


def test_usage_sums_over_a_session():
    calls = [
        Usage(input_tokens=200, output_tokens=50, cache_write_tokens=10_000),
        Usage(input_tokens=300, output_tokens=40, cache_read_tokens=10_000),
    ]
    total = sum(calls, Usage())
    assert total == Usage(500, 90, 10_000, 10_000)
    assert total.total_input_tokens == 20_500


def test_adding_usage_does_not_modify_originals():
    a, b = Usage(1, 1), Usage(2, 2)
    a + b
    assert a == Usage(1, 1)


def test_adding_non_usage_raises_type_error():
    with pytest.raises(TypeError):
        Usage() + 5
