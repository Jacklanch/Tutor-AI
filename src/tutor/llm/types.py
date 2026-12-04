"""M1: provider-neutral message types.  TODO(jack): you design and write this file.

Why this exists: every provider shapes messages differently. Anthropic puts tool calls
in `tool_use` content blocks and results in `tool_result` blocks inside a *user* message.
OpenAI puts tool calls in `tool_calls` on the assistant message and results in separate
`role="tool"` messages. If the agent loop spoke Anthropic's format directly, adding a
second provider would mean rewriting the loop. So the loop speaks OUR types, and each
provider adapter (llm/anthropic.py, llm/openai.py) translates in both directions.

Design these with @dataclass (or pydantic, if you prefer). What you need to represent:

  - A piece of content in a message. At least three kinds:
      text, a tool call (id, tool name, input arguments dict),
      a tool result (which call it answers, output string, whether it was an error)
  - A Message: a role ("user" | "assistant") + a list of content pieces
  - A ToolSpec: what we tell the model about a tool (name, description, JSON schema of inputs)
  - An LLMResponse: the assistant Message, a stop reason, token usage
  - A StopReason enum: normalised across providers. At least: END_TURN, TOOL_USE, MAX_TOKENS

Questions to settle as you write it (we'll discuss them in review):
  1. Should system prompts be a Message, or a separate argument? (Providers disagree.)
  2. Should a tool result be its own role, or content inside a "user" message?
     (Anthropic: user content. OpenAI: role="tool". Your choice decides who adapts.)
  3. Is `ToolCall.input` a dict or a raw JSON string? (OpenAI returns a string.)
  4. What helper methods would make the agent loop pleasant to write? e.g.
     `response.tool_calls` -> list of tool-call blocks, `message.text` -> joined text.

When done, ping me: I'll write the Anthropic adapter + FakeProvider against your types.
"""
