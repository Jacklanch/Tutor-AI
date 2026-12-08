"""Anthropic adapter: translates between our neutral types and the Messages API.

Two directions:
  outbound  Message/ToolSpec  -> plain dicts the API accepts   (to_anthropic_*)
  inbound   SDK response obj  -> LLMResponse                    (from_anthropic_response)

The translation functions are pure (no network), so tests can check them without
an API key. Only AnthropicProvider.complete() actually talks to the API.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from anthropic import Anthropic
from anthropic.types import Message as AnthropicMessage

from tutor.llm.types import (
    ContentBlock,
    LLMResponse,
    Message,
    ProviderBlock,
    StopReason,
    TextBlock,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-5-5"
PROVIDER = "anthropic"

# Block types we don't interpret but must echo back unchanged on the next request.
# Haiku/Sonnet 5.5 think by default ("adaptive" thinking) and return these.
PASSTHROUGH_TYPES = {"thinking", "redacted_thinking"}

# ── Outbound: our types -> API dicts ─────────────────────────────────────────


def to_anthropic_block(block: ContentBlock) -> dict[str, Any] | None:
    match block:
        case TextBlock(text=text):
            return {"type": "text", "text": text}
        case ToolCall(id=id, name=name, input=input):
            return {"type": "tool_use", "id": id, "name": name, "input": input}
        case ToolResult(tool_call_id=id, content=content, is_error=is_error):
            return {
                "type": "tool_result",
                "tool_use_id": id,
                "content": content,
                "is_error": is_error,
            }
        case ProviderBlock(provider=provider, data=data):
            if provider == PROVIDER:
                return data
            return None  # another provider's block: not meaningful to Anthropic
    raise TypeError(f"Unknown content block: {block!r}")


def to_anthropic_message(message: Message) -> dict[str, Any]:
    blocks = list(message.content)
    # API rule: in a user message, tool_result blocks must come BEFORE any text,
    # or the request is rejected with a 400. Our types allow any order, so the
    # adapter enforces it. sorted() is stable: order within each group is kept.
    if message.role == "user":
        blocks = sorted(blocks, key=lambda b: not isinstance(b, ToolResult))
    converted = (to_anthropic_block(b) for b in blocks)
    return {"role": message.role, "content": [b for b in converted if b is not None]}


def to_anthropic_tool(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": spec.input_schema,
    }


# ── Inbound: SDK response -> our types ───────────────────────────────────────


def from_anthropic_response(resp: AnthropicMessage) -> LLMResponse:
    content: list[ContentBlock] = []
    for block in resp.content:
        if block.type == "text":
            content.append(TextBlock(block.text))
        elif block.type == "tool_use":
            content.append(ToolCall(block.id, block.name, dict(block.input)))
        elif block.type in PASSTHROUGH_TYPES:
            # Keep the exact JSON the API sent (incl. the encrypted signature).
            data = block.model_dump(mode="json", exclude_none=True)
            content.append(ProviderBlock(PROVIDER, data))
        else:
            # e.g. server-tool blocks: features we haven't turned on. Log it so
            # dropping a block is never a silent surprise.
            log.warning("Ignoring unsupported Anthropic block type %r", block.type)

    u = resp.usage
    usage = Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        # The SDK reports None (not 0) when caching wasn't involved.
        cache_write_tokens=u.cache_creation_input_tokens or 0,
        cache_read_tokens=u.cache_read_input_tokens or 0,
    )
    return LLMResponse(
        message=Message("assistant", content),
        stop_reason=StopReason(resp.stop_reason),  # unknown values -> UNKNOWN
        usage=usage,
        raw_stop_reason=resp.stop_reason,
    )


# ── The provider ─────────────────────────────────────────────────────────────


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client: Anthropic | None = None):
        self.model = model or os.getenv("TUTOR_MODEL", DEFAULT_MODEL)
        # The client is injectable so tests can pass a stand-in. The real client
        # reads ANTHROPIC_API_KEY and retries rate limits/5xx errors itself (2x).
        self.client = client or Anthropic()

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [to_anthropic_message(m) for m in messages],
        }
        if tools:  # omit the field entirely when there are no tools
            kwargs["tools"] = [to_anthropic_tool(t) for t in tools]
        resp = self.client.messages.create(**kwargs)
        return from_anthropic_response(resp)
