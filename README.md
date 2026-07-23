# Agent Harness

A reusable substrate for building agents: one shared **memory** store, one shared
**guardrails** policy, one shared **tool** registry, and one **W&B Weave**
observability session that any agent plugs into via a single call -
`harness.run_agent(...)`.

## Why

Every agent a team builds tends to reinvent conversation memory, input/output
safety checks, tool wiring, and tracing from scratch. This harness pulls those
four concerns into one reusable object so a new agent gets all of them for
free, and every agent shows up in the same trace dashboard with the same
safety guarantees.

## Layers

| Layer | What it gives every agent | Built with |
|---|---|---|
| Observability | Full nested trace (LLM calls, tool calls, memory ops, guardrail checks) per turn | W&B Weave (`weave.op()` + built-in LangChain auto-tracing) |
| Agent loop | Structured iteration count, tools fired, and stop reason per turn - not just opaque nested spans | `agent_harness/agent_loop.py` (`AgentLoopResult` + traced `run_agent_loop`) |
| Memory | Per-session transcript + lexical recall across turns *and across agents* | Custom store + LangChain `BaseChatMessageHistory` adapter |
| Guardrails | Shared input/output policy (PII, prompt injection, output sanity) | Guardrails AI `Guard` + custom `@register_validator`s |
| Tools | One registry of traced, schema-typed tools any agent can call | LangChain `BaseTool` |

`agent_harness/harness.py` is the core: `AgentHarness.run_agent(agent_name,
agent_fn, session_id, user_input)` is framework-agnostic - `agent_fn` is just
`(user_input, recalled_context) -> AgentLoopResult`. `AgentLoopResult` (output
text + iteration count + tools used + stop reason) carries no framework-specific
data, so any agent implementation (raw model loop, CrewAI, etc.) can construct
one and drop in behind the same harness. `agent_loop.make_traced_agent_fn` is
the LangGraph-specific implementation `demo.ipynb` uses for both its agents.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m ipykernel install --user --name agent-harness --display-name "Python 3 (agent-harness)"
jupyter notebook demo.ipynb   # select the "agent-harness" kernel
```

The notebook runs fully offline out of the box:

- **No `WANDB_API_KEY`** -> harness prints a note and skips remote tracing;
  every other layer (memory, guardrails, tools) still runs normally.
- **No `ANTHROPIC_API_KEY`** -> `demo.ipynb` uses `FakeToolCallingChatModel`, a
  small deterministic model that runs the exact same LangChain tool-calling
  loop a real model would (decides to call a tool, LangGraph executes it,
  model produces a final answer from the result).

To see live traces and a real model, before launching Jupyter:

```bash
export WANDB_API_KEY=...       # free at https://wandb.ai/authorize
export ANTHROPIC_API_KEY=...
pip install langchain-anthropic
```

then in `demo.ipynb` swap:

```python
qa_model = FakeToolCallingChatModel()
# ->
from langchain_anthropic import ChatAnthropic
qa_model = ChatAnthropic(model="claude-opus-4-1")
```

No other code changes are needed - the harness, memory, guardrails, and tool
registry are all model-agnostic.

## What the demo shows

1. **Agent 1** (tool-using Q&A agent) computes `42 * 7` via the shared
   `calculator` tool and mentions a fact ("my favorite color is blue") for later.
2. **Agent 2** (a *different* agent, no tools) is asked about that fact in a
   later turn and recalls it correctly - purely because both agents share
   `harness.memory` under the same `session_id`. Neither agent's code
   references the other.
3. A prompt-injection attempt and a message containing an SSN are both
   blocked by the same shared guardrail policy, with no per-agent code.
4. Each result prints `loop_iterations` / `tools_used` / `stop_reason` -
   agent 1 shows `1 iteration, ['calculator']`; agent 2 shows `0 iterations`
   since it answers directly with no tool round-trip.
5. A final summary table (and, with a real `WANDB_API_KEY`, the live Weave
   dashboard link printed at startup) shows every turn from both agents in
   one place.

## Layout

```
agent_harness/
  harness.py        # AgentHarness orchestrator + run_agent + AgentLoopResult contract
  agent_loop.py      # traced LangGraph agent-loop implementation of the agent_fn contract
  observability.py   # W&B Weave init
  memory.py          # recall/remember + LangChain BaseChatMessageHistory adapter
  guardrails.py      # Guardrails AI Guard + custom validators
  tools.py           # traced LangChain tool registry
  fake_llm.py         # offline deterministic chat model for demoing without API keys
demo.ipynb           # the walkthrough
build_notebook.py    # regenerates demo.ipynb's cells (source of truth for the notebook)
```
