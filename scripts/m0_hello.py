"""M0: one raw API call, with no harness.

Everything an "agent framework" does is built on this one request/response.
Run:  uv run scripts/m0_hello.py

Things to notice in the output:
  1. The request is just: model + system prompt + a list of messages + max_tokens.
  2. The model is STATELESS. It remembers nothing between calls; the `messages`
     list *is* the memory. Second call below re-sends the whole history.
  3. The response `content` is a LIST of blocks (text now; later also tool_use).
  4. `stop_reason` says why it stopped: "end_turn" (done), "max_tokens" (cut off),
     "tool_use" (wants you to run a tool, M2), and a few others.
  5. `usage` counts input/output tokens, which is your cost and your context budget.
"""

import json
import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
MODEL = os.getenv("TUTOR_MODEL", "claude-haiku-5-5")
client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment

SYSTEM = "You are a concise tutor. Your top priority is the education of the user you interact with."

# The conversation is a plain list we own and append to.
messages = [{"role": "user", "content": "How do I build a simple function in Python?"}]

resp = client.messages.create(
    model=MODEL, max_tokens=400, system=SYSTEM, messages=messages
)
print("=== raw response (first call) ===")
print(json.dumps(resp.model_dump(), indent=2))

# To continue the conversation, append the assistant's reply AND the next user turn,
# then send the WHOLE list again.
messages.append({"role": "assistant", "content": resp.content})
messages.append(
    {"role": "user", "content": "What are the different valid signature types?"}
)

resp2 = client.messages.create(
    model=MODEL, max_tokens=400, system=SYSTEM, messages=messages
)
print("\n=== second call: text only ===")
print("".join(b.text for b in resp2.content if b.type == "text"))
print(
    f"\nstop_reason={resp2.stop_reason}  usage={resp2.usage.input_tokens} in / {resp2.usage.output_tokens} out"
)
print("Note: input tokens grew, because the whole history was re-sent.")
