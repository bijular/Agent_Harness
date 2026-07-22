"""
Tool layer for the Agent Harness.

`ToolRegistry.register` turns a plain Python function into a real LangChain
`BaseTool` (so it drops straight into `create_tool_calling_agent` /
`bind_tools`) while also wrapping it in `weave.op()` so every invocation -
across every agent that shares this registry - shows up in the trace tree.

Register once, reuse everywhere: any agent built on the harness pulls its
tool list from `harness.tools.tools` instead of redefining tools per-agent.
"""

from __future__ import annotations

import ast
import operator

import weave
from langchain_core.tools import BaseTool, tool as lc_tool

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


class ToolRegistry:
    """Shared, traced tool registry - the reusable "hands" of any agent on the harness."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, fn=None):
        def decorator(fn):
            traced = weave.op()(fn)
            wrapped = lc_tool(traced)
            self._tools[wrapped.name] = wrapped
            return wrapped

        return decorator(fn) if fn is not None else decorator

    @property
    def tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get(self, name: str) -> BaseTool:
        return self._tools[name]


def build_default_registry() -> ToolRegistry:
    """Three small, dependency-free example tools shared by every demo agent."""
    registry = ToolRegistry()

    @registry.register
    def calculator(expression: str) -> str:
        """Evaluate a basic arithmetic expression, e.g. '42 * 7' or '(3 + 4) / 2'."""
        try:
            return str(_safe_eval(ast.parse(expression, mode="eval").body))
        except Exception as exc:
            return f"error: could not evaluate '{expression}' ({exc})"

    @registry.register
    def word_counter(text: str) -> str:
        """Count the number of words in a piece of text."""
        return str(len(text.split()))

    @registry.register
    def lookup_definition(term: str) -> str:
        """Look up a short definition for a small set of known terms."""
        glossary = {
            "harness": "a reusable layer that gives any agent shared memory, guardrails, tools, and tracing.",
            "weave": "W&B's tool for tracing and evaluating LLM application calls.",
            "guardrail": "a check that blocks unsafe or malformed input/output before/after an LLM call.",
        }
        return glossary.get(term.lower(), f"no definition on file for '{term}'.")

    return registry
