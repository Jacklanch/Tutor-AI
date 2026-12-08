import pytest

from tutor.llm.fake import (
    FakeProvider,
    ScriptExhausted,
    text_response,
    tool_call_response,
    tool_calls_response,
)
from tutor.llm.types import Message, StopReason, ToolCall


def test_returns_script_in_order_and_records_calls():
    fake = FakeProvider([tool_call_response("lookup", {"q": "x"}, id="t1"), "Done."])
    history = [Message.user("hi")]

    r1 = fake.complete(system="sys", messages=history)
    assert r1.stop_reason is StopReason.TOOL_USE
    assert r1.tool_calls == [ToolCall("t1", "lookup", {"q": "x"})]

    r2 = fake.complete(system="sys", messages=history)
    assert r2.text == "Done."
    assert r2.stop_reason is StopReason.END_TURN

    assert len(fake.calls) == 2
    assert fake.calls[0].system == "sys"
    assert fake.calls[0].messages == (Message.user("hi"),)
    assert fake.remaining == 0


def test_recorded_history_is_a_snapshot():
    fake = FakeProvider(["a", "b"])
    history = [Message.user("first")]
    fake.complete(system="", messages=history)
    history.append(Message.user("second"))  # the agent's list keeps growing...
    assert len(fake.calls[0].messages) == 1  # ...but the recording doesn't change


def test_exhausted_script_raises():
    fake = FakeProvider(["only one"])
    fake.complete(system="", messages=[])
    with pytest.raises(ScriptExhausted, match="failing to stop"):
        fake.complete(system="", messages=[])


def test_parallel_tool_calls_get_unique_ids():
    r = tool_calls_response([("a", {}), ("b", {"x": 1})], text="Doing both.")
    assert [c.name for c in r.tool_calls] == ["a", "b"]
    assert len({c.id for c in r.tool_calls}) == 2
    assert r.text == "Doing both."


def test_text_response_shorthand():
    assert FakeProvider(["hi"]).complete(system="", messages=[]) == text_response("hi")
