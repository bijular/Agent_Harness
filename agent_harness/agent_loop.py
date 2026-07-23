"""
Agent-loop observability for the Agent Harness.

LangGraph's `create_agent` already runs the think -> act -> observe loop
internally (call the model, execute any requested tool calls, repeat until
the model stops asking for tools). Left alone, that loop is only visible as
opaque nested spans from Weave's LangChain autopatch. This module makes the
loop a first-class, structured observability object: how many tool
round-trips a turn took, which tools fired, and why the loop stopped - the
same three numbers for any LangGraph-based agent behind the harness.
"""

from __future__ import annotations

from typing import Callable

import weave
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from .harness import AgentLoopResult
from .memory import HarnessMemory


@weave.op()
def run_agent_loop(agent_graph, messages: list[BaseMessage]) -> AgentLoopResult:
    """Invoke a LangGraph agent and summarize its tool-calling loop into a traced result."""
    try:
        result = agent_graph.invoke({"messages": messages})
    except GraphRecursionError:
        return AgentLoopResult(
            output="(agent hit its iteration limit without producing a final answer)",
            iterations=0,
            tools_used=[],
            stop_reason="max_iterations",
        )

    trajectory = result["messages"]
    tools_used = [
        call["name"]
        for m in trajectory
        if isinstance(m, AIMessage)
        for call in (m.tool_calls or [])
    ]

    return AgentLoopResult(
        output=trajectory[-1].content,
        iterations=len(tools_used),
        tools_used=tools_used,
        stop_reason="final_answer",
    )


def make_traced_agent_fn(agent_graph, memory: HarnessMemory, session_id: str) -> Callable[[str, list[str]], AgentLoopResult]:
    """Adapts a LangGraph agent + the harness's shared memory into the harness's `agent_fn` protocol."""

    def _run(user_input: str, recalled: list[str]) -> AgentLoopResult:
        prompt = user_input
        if recalled:
            prompt += "\n\nRelevant memory:\n" + "\n".join(recalled)
        history = memory.get_messages(session_id)
        return run_agent_loop(agent_graph, history + [HumanMessage(content=prompt)])

    return _run
