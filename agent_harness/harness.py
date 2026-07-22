"""
The Agent Harness itself: the reusable object every agent in this codebase
plugs into to get shared memory, guardrails, tools, and W&B Weave tracing
for free.

`run_agent` is intentionally framework-agnostic - `agent_fn` is just
`(user_input, recalled_context) -> reply_text`. A LangChain agent, a raw
model.invoke loop, or a CrewAI crew can all be wrapped in a one-line
closure and dropped in behind the same harness with the same guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import weave

from .guardrails import GuardrailEngine
from .memory import HarnessMemory
from .observability import init_observability
from .tools import ToolRegistry, build_default_registry

AgentFn = Callable[[str, list[str]], str]


@dataclass
class AgentRunResult:
    session_id: str
    agent_name: str
    input: str
    output: Optional[str]
    blocked: bool
    blocked_reason: Optional[str] = None


class AgentHarness:
    """One shared memory store + guardrail policy + tool registry + trace session."""

    def __init__(self, project_name: str = "agent-harness-demo", tools: Optional[ToolRegistry] = None):
        self.client = init_observability(project_name)
        self.memory = HarnessMemory()
        self.guardrails = GuardrailEngine()
        self.tools = tools or build_default_registry()

    @weave.op()
    def run_agent(self, agent_name: str, agent_fn: AgentFn, session_id: str, user_input: str) -> AgentRunResult:
        """One harness-mediated turn: guard input -> recall -> agent_fn -> guard output -> remember."""
        input_check = self.guardrails.check_input(user_input)
        if not input_check.passed:
            return AgentRunResult(
                session_id=session_id,
                agent_name=agent_name,
                input=user_input,
                output=None,
                blocked=True,
                blocked_reason=input_check.reason,
            )

        recalled = self.memory.recall(session_id, user_input)
        output = agent_fn(user_input, recalled)

        output_check = self.guardrails.check_output(output)
        if not output_check.passed:
            return AgentRunResult(
                session_id=session_id,
                agent_name=agent_name,
                input=user_input,
                output=None,
                blocked=True,
                blocked_reason=output_check.reason,
            )

        self.memory.remember(session_id, "human", user_input)
        self.memory.remember(session_id, "ai", output)

        return AgentRunResult(
            session_id=session_id,
            agent_name=agent_name,
            input=user_input,
            output=output,
            blocked=False,
        )
