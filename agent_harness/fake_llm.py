"""
Deterministic, offline stand-in for a real tool-calling chat model.

This lets the whole harness + LangChain `create_agent` tool-calling loop run
end-to-end with no API key and no network call to an LLM provider - useful
for this demo, and for any future harness user who wants to unit-test their
agent wiring without burning tokens.

Swap it for a real model with one line, no other code changes:

    model = FakeToolCallingChatModel() if not os.environ.get("ANTHROPIC_API_KEY") \\
        else ChatAnthropic(model="claude-opus-4-1")
"""

from __future__ import annotations

import re
import uuid
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_ARITHMETIC_RE = re.compile(r"[-+]?\d[\d\s()./*+-]*\d|[-+]?\d")
_GLOSSARY_TERMS = ("harness", "weave", "guardrail")


def _wrap(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


class FakeToolCallingChatModel(BaseChatModel):
    """Keyword-driven fake model that supports one tool-call hop then answers."""

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling-chat-model"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=list(tools))

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools_by_name = {t.name: t for t in kwargs.get("tools", []) or []}
        last = messages[-1]

        if isinstance(last, ToolMessage):
            human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
            question = human.content if human else ""
            answer = f'Using the {last.name} tool result ("{last.content}"), my answer to "{question}" is: {last.content}.'
            return _wrap(AIMessage(content=answer))

        human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        text = human.content if human else ""
        lowered = text.lower()

        tool_call = self._decide_tool_call(text, lowered, tools_by_name)
        if tool_call:
            return _wrap(AIMessage(content="", tool_calls=[tool_call]))

        return _wrap(AIMessage(content=self._direct_answer(text)))

    @staticmethod
    def _decide_tool_call(text: str, lowered: str, tools_by_name: dict) -> dict | None:
        call_id = f"call_{uuid.uuid4().hex[:8]}"

        if "calculator" in tools_by_name and re.search(r"\d\s*[*/+-]\s*\d", text):
            match = _ARITHMETIC_RE.search(text)
            if match:
                return {"name": "calculator", "args": {"expression": match.group().strip()}, "id": call_id}

        if "word_counter" in tools_by_name and ("how many words" in lowered or "word count" in lowered):
            quoted = re.search(r'"([^"]+)"', text)
            target = quoted.group(1) if quoted else text
            return {"name": "word_counter", "args": {"text": target}, "id": call_id}

        if "lookup_definition" in tools_by_name:
            for term in _GLOSSARY_TERMS:
                if term in lowered:
                    return {"name": "lookup_definition", "args": {"term": term}, "id": call_id}

        return None

    @staticmethod
    def _direct_answer(text: str) -> str:
        if "Relevant memory:" in text:
            question, memory_part = text.split("Relevant memory:", 1)
            return f"From what I remember - {memory_part.strip()}"
        return f"(offline demo model) Acknowledged: {text.strip()[:160]}"
