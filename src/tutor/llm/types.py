"""M1: provider-neutral message types.

The agent loop, context manager and tools speak ONLY these types. Each provider
adapter (llm/anthropic.py, llm/openai.py, llm/fake.py) translates to/from them.

Design decisions (discuss in review):
  1. System prompt: NOT a Message. Passed separately to Provider.complete(system, ...).
     Anthropic takes it as a separate field; the OpenAI adapter prepends it as a message.
  2. Tool results: content blocks inside a role="user" Message (Anthropic-shaped).
     The OpenAI adapter splits them out into role="tool" messages.
  3. ToolCall.input: an already-parsed dict. The OpenAI adapter json.loads() the
     arguments string, so nothing downstream ever handles raw JSON.

  4. Everything is frozen=True: history is append-only. Code that wants a different
     message builds a new one; nothing can silently rewrite what was already sent.
     Message.content is a tuple (not a list) so the freeze goes all the way down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Iterable
from typing import Any, Literal

# ── Content blocks: the pieces a message is made of ────────────────────────────


@dataclass(frozen=True)
class TextBlock:
    text: str


@dataclass(frozen=True)
class ToolCall:
    """The model asking us to run a tool."""

    id: str  # provider-issued; links this call to its ToolResult
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """Our answer to a ToolCall. Every ToolCall must get exactly one, even on failure."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ProviderBlock:
    """Provider-specific content we don't interpret but must send back unchanged.

    Example: Anthropic "thinking" blocks. The model reasons before replying, and
    in a tool-use exchange those blocks (with their encrypted `signature`) should be
    sent back as-is on the next request so the model can continue its reasoning.
    The adapter that created the block re-emits `data` verbatim; other providers'
    adapters skip it. Message.text and .tool_calls ignore it.
    """

    provider: str  # e.g. "anthropic"
    data: dict[str, Any]  # the raw block, exactly as the provider sent it


ContentBlock = TextBlock | ToolCall | ToolResult | ProviderBlock


# ── Messages ──────────────────────────────────────────────────────────────────

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: tuple[ContentBlock, ...] = ()

    def __init__(self, role: Role, content: Iterable[ContentBlock] = ()) -> None:
        # Accept any iterable (a list is convenient to build) but store a tuple.
        # A frozen dataclass blocks normal assignment, so __init__ uses
        # object.__setattr__ to set fields this one time.
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "content", tuple(content))

    @classmethod
    def user(cls, text: str) -> Message:
        return cls("user", [TextBlock(text)])

    @property
    def text(self) -> str:
        """All TextBlock text, joined with newlines ("" if there is none).

        Joined with "\\n" rather than "": a reply can be text -> tool call -> text,
        and "" would run the two sentences together.
        """
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock))

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Only the ToolCall blocks, in order."""
        return [b for b in self.content if isinstance(b, ToolCall)]


# ── Tools ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ToolSpec:
    """What we tell the model about a tool. registry.py generates these in M2."""

    name: str
    description: str
    input_schema: dict[str, Any]  # JSON Schema for the tool's arguments


# ── Responses ─────────────────────────────────────────────────────────────────


class StopReason(Enum):
    """Why the model stopped, normalised across providers.

    Values match Anthropic's strings, so the Anthropic adapter can do StopReason(raw).
    Other adapters map their own names first (OpenAI: "stop" -> END_TURN,
    "tool_calls" -> TOOL_USE, "length" -> MAX_TOKENS).
    """

    END_TURN = "end_turn"  # finished normally
    TOOL_USE = "tool_use"  # wants us to run tools, then call again
    MAX_TOKENS = "max_tokens"  # output hit our max_tokens cap (truncated)
    STOP_SEQUENCE = "stop_sequence"  # hit one of our stop_sequences
    REFUSAL = "refusal"  # model declined to respond
    PAUSE_TURN = "pause_turn"  # server-side tool loop paused; resend to continue
    CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"  # context is full
    UNKNOWN = "unknown"  # anything we don't recognise (see _missing_)

    @classmethod
    def _missing_(cls, value: object) -> StopReason:
        # Enum calls this when StopReason(value) finds no match. Instead of raising
        # ValueError (crashing the agent mid-session when a provider adds a new stop
        # reason), we degrade to UNKNOWN. The loop treats UNKNOWN as "stop and show
        # what we have"; the raw string is kept on LLMResponse.raw_stop_reason for
        # debugging/tracing.
        return cls.UNKNOWN


@dataclass(frozen=True)
class Usage:
    """Token counts for ONE model call.

    Anthropic splits input into three disjoint buckets, billed differently:
      input_tokens        uncached input                 (Haiku 5.5: $0.10/MTok)
      cache_write_tokens  input written to cache         (1.25x base: $0.125/MTok)
      cache_read_tokens   input served from cache        (0.1x base:  $0.01/MTok)
    total input = input_tokens + cache_write_tokens + cache_read_tokens.
    Providers without caching (or the fake) just leave the cache fields at 0.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """How much context the model actually saw (all three input buckets)."""
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    def __add__(self, other: Usage) -> Usage:
        """Lets you sum usage over a session: sum(usages, Usage())."""
        if not isinstance(other, Usage):
            return NotImplemented  # tells Python "I can't add that", giving a clean TypeError
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
        )


@dataclass(frozen=True)
class LLMResponse:
    message: Message  # always role="assistant"
    stop_reason: StopReason
    usage: Usage = field(default_factory=Usage)
    raw_stop_reason: str | None = None  # provider's original string, for tracing

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls
