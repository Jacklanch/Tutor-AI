"""The Provider interface: the one method the agent loop needs from any LLM.

This is a typing.Protocol ("structural typing"): a class counts as a Provider if
it has a matching `complete` method. It doesn't need to inherit from anything.
That keeps adapters independent: AnthropicProvider, FakeProvider and (M7)
OpenAIProvider share no code, only this shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from tutor.llm.types import LLMResponse, Message, ToolSpec


class Provider(Protocol):
    name: str  # e.g. "anthropic", "fake"; used in traces

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Send the whole conversation, get back one assistant turn.

        Stateless: the provider remembers nothing between calls; `messages` is
        the entire history every time.
        """
        ...
