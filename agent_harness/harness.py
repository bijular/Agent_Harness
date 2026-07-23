"""
The Agent Harness itself: the reusable object every agent in this codebase
plugs into to get shared memory, guardrails, tools, and W&B Weave tracing
for free.

`run_agent` is intentionally framework-agnostic - `agent_fn` is just
`(user_input, recalled_context) -> AgentLoopResult`. A LangChain agent, a raw
model.invoke loop, or a CrewAI crew can all be wrapped in a one-line
closure and dropped in behind the same harness with the same guarantees.
`AgentLoopResult` itself carries no framework-specific data (just output text
+ loop shape), so any agent_fn implementation can construct one - the
LangGraph-specific helpers in `agent_loop.py` are one such implementation,
not the only one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import weave

from .guardrails import GuardrailEngine
from .memory import HarnessMemory
from .observability import init_observability
from .tools import ToolRegistry, build_default_registry


@dataclass
class AgentLoopResult:
    output: str
    iterations: int = 0
    tools_used: list[str] = field(default_factory=list)
    stop_reason: str = "final_answer"  # "final_answer" | "max_iterations"


AgentFn = Callable[[str, list[str]], AgentLoopResult]


@dataclass
class AgentRunResult:
    session_id: str
    agent_name: str
    input: str
    output: Optional[str]
    blocked: bool
    blocked_reason: Optional[str] = None
    loop_iterations: Optional[int] = None
    tools_used: list[str] = field(default_factory=list)
    stop_reason: Optional[str] = None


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
        loop_result = agent_fn(user_input, recalled)

        output_check = self.guardrails.check_output(loop_result.output)
        if not output_check.passed:
            return AgentRunResult(
                session_id=session_id,
                agent_name=agent_name,
                input=user_input,
                output=None,
                blocked=True,
                blocked_reason=output_check.reason,
                loop_iterations=loop_result.iterations,
                tools_used=loop_result.tools_used,
                stop_reason=loop_result.stop_reason,
            )

        self.memory.remember(session_id, "human", user_input)
        self.memory.remember(session_id, "ai", loop_result.output)

        return AgentRunResult(
            session_id=session_id,
            agent_name=agent_name,
            input=user_input,
            output=loop_result.output,
            blocked=False,
            loop_iterations=loop_result.iterations,
            tools_used=loop_result.tools_used,
            stop_reason=loop_result.stop_reason,
        )
