"""FakeProvider: a scripted stand-in for a real LLM, for free deterministic tests.

You give it a script, the responses it should return in order, and it records
every request it receives so tests can inspect exactly what the agent sent:

    fake = FakeProvider([
        tool_call_response("get_learner_profile", {"learner_id": "jack"}),
        text_response("Welcome back! Last time we covered loops."),
    ])
    ...run the agent with `fake`...
    assert len(fake.calls) == 2
    assert fake.calls[1].messages[-1].content[0].content == '{"mastery": ...}'

If the agent calls it more times than the script allows, it raises
ScriptExhausted. That is how a test catches an agent loop that never stops.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tutor.llm.types import (
    LLMResponse,
    Message,
    StopReason,
    TextBlock,
    ToolCall,
    ToolSpec,
    Usage,
)


class ScriptExhausted(AssertionError):
    """The agent made more model calls than the test scripted."""


@dataclass(frozen=True)
class RecordedCall:
    system: str
    messages: tuple[Message, ...]  # snapshot of the history at call time
    tools: tuple[ToolSpec, ...]
    max_tokens: int


class FakeProvider:
    name = "fake"

    def __init__(self, script: Sequence[LLMResponse | str]):
        # Plain strings are shorthand for a final text reply.
        self._script = [text_response(s) if isinstance(s, str) else s for s in script]
        self.calls: list[RecordedCall] = []

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse:
        self.calls.append(RecordedCall(system, tuple(messages), tuple(tools), max_tokens))
        n = len(self.calls)
        if n > len(self._script):
            raise ScriptExhausted(
                f"Model called {n} times but the script has {len(self._script)} "
                f"responses. Is the agent loop failing to stop?"
            )
        return self._script[n - 1]

    @property
    def remaining(self) -> int:
        """Scripted responses not yet used (0 means the agent consumed them all)."""
        return len(self._script) - len(self.calls)


# ── Builders for scripted responses ──────────────────────────────────────────

_ids = itertools.count(1)  # global counter, so every fake tool call gets a unique id


def text_response(text: str, usage: Usage | None = None) -> LLMResponse:
    """A final answer: one text block, stop_reason END_TURN."""
    return LLMResponse(
        Message("assistant", [TextBlock(text)]),
        StopReason.END_TURN,
        usage or Usage(input_tokens=10, output_tokens=5),
    )


def tool_call_response(
    name: str,
    input: dict[str, Any] | None = None,
    *,
    text: str | None = None,
    id: str | None = None,
) -> LLMResponse:
    """The model asking for ONE tool (optionally with some text before it)."""
    return tool_calls_response([(name, input or {})], text=text, ids=[id] if id else None)


def tool_calls_response(
    calls: Sequence[tuple[str, dict[str, Any]]],
    *,
    text: str | None = None,
    ids: Sequence[str] | None = None,
) -> LLMResponse:
    """The model asking for SEVERAL tools at once (parallel tool use)."""
    ids = list(ids) if ids else [f"fake_{next(_ids)}" for _ in calls]
    blocks = [TextBlock(text)] if text else []
    blocks += [ToolCall(i, name, inp) for i, (name, inp) in zip(ids, calls, strict=True)]
    return LLMResponse(
        Message("assistant", blocks),
        StopReason.TOOL_USE,
        Usage(input_tokens=10, output_tokens=5),
    )
