# tutor_agent

A domain-agnostic agentic tutor, built from scratch on the raw LLM API as a way to learn agent and harness engineering.

## Setup
```bash
cp .env.example .env   # add your ANTHROPIC_API_KEY
uv sync
uv run scripts/m0_hello.py
```

## Milestones
- [x] M0: one raw API call (`scripts/m0_hello.py`)
- [ ] M1: provider abstraction (`src/tutor/llm/`)
- [ ] M2: agent loop + tool registry
- [ ] M3: tutor tools + domain packs
- [ ] M4: REPL + pedagogy prompt
- [ ] M5: context management
- [ ] M6: persistent memory + spaced repetition
- [ ] M7: second provider
- [ ] M8: evals
