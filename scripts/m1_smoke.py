"""M1 smoke test: one tool round trip through AnthropicProvider, using only OUR types.

Two Haiku calls, well under $0.001.   Run:  uv run scripts/m1_smoke.py

This is the agent loop unrolled by hand, exactly once. In M2 you'll write the
real loop in agent.py, which repeats steps 2-4 until stop_reason is END_TURN.
"""

import json

from dotenv import load_dotenv

from tutor.llm.anthropic import AnthropicProvider
from tutor.llm.types import Message, StopReason, ToolResult, ToolSpec

load_dotenv()
provider = AnthropicProvider()

profile_tool = ToolSpec(
    name="get_learner_profile",
    description="Get what the learner already knows. Call this before teaching anything.",
    input_schema={
        "type": "object",
        "properties": {"learner_id": {"type": "string"}},
        "required": ["learner_id"],
    },
)
SYSTEM = "You are a concise Python tutor. The learner's id is 'jack'."

# 1. The user asks something.
history = [Message.user("Teach me something new about Python, in two sentences.")]

# 2. The model replies, hopefully asking for the tool.
r1 = provider.complete(system=SYSTEM, messages=history, tools=[profile_tool])
print(f"call 1: stop={r1.stop_reason.name} tools={[c.name for c in r1.tool_calls]} usage={r1.usage}")
history.append(r1.message)

if r1.stop_reason is StopReason.TOOL_USE:
    # 3. We run the tool (here: a hardcoded fake profile) and send the result back.
    results = [
        ToolResult(call.id, json.dumps({"knows": ["variables", "for loops"], "struggles_with": ["lists"]}))
        for call in r1.tool_calls
    ]
    history.append(Message("user", results))

    # 4. The model continues, now knowing the profile.
    r2 = provider.complete(system=SYSTEM, messages=history, tools=[profile_tool])
    print(f"call 2: stop={r2.stop_reason.name} usage={r2.usage}")
    print("\n" + r2.text)
else:
    print("\nModel answered without the tool:\n" + r1.text)
