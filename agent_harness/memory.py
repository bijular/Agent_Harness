"""
Memory layer for the Agent Harness.

Two things live here, both reusable by any agent registered with the harness:

1. `HarnessMemory` - the storage + recall engine. Short-term = full
   per-session transcript. Long-term "recall" = lightweight lexical
   similarity search over everything ever said in a session (no embedding
   API / vector DB required, so it works fully offline - swap the
   `_score` method for a real embedding model later without touching
   callers).
2. `HarnessChatMessageHistory` - a `BaseChatMessageHistory` adapter so any
   LangChain agent (via `RunnableWithMessageHistory`) can use the same
   underlying store as its conversation memory, with zero glue code.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import weave
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_WORD_RE = re.compile(r"[a-zA-Z0-9']+")


def _tokenize(text: str) -> Counter:
    return Counter(w.lower() for w in _WORD_RE.findall(text))


@dataclass
class Turn:
    role: str  # "human" | "ai"
    content: str


@dataclass
class HarnessMemory:
    """Session-scoped short-term buffer + lexical long-term recall."""

    _sessions: dict[str, list[Turn]] = field(default_factory=dict)

    @weave.op()
    def remember(self, session_id: str, role: str, content: str) -> None:
        self._sessions.setdefault(session_id, []).append(Turn(role=role, content=content))

    @weave.op()
    def recall(self, session_id: str, query: str, k: int = 3) -> list[str]:
        """Return the `k` past turns in this session most lexically similar to `query`."""
        turns = self._sessions.get(session_id, [])
        if not turns:
            return []

        query_tokens = _tokenize(query)
        scored = []
        for turn in turns:
            turn_tokens = _tokenize(turn.content)
            overlap = sum((query_tokens & turn_tokens).values())
            if overlap:
                scored.append((overlap, turn))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [f"{t.role}: {t.content}" for _, t in scored[:k]]

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        out: list[BaseMessage] = []
        for turn in self._sessions.get(session_id, []):
            out.append(HumanMessage(content=turn.content) if turn.role == "human" else AIMessage(content=turn.content))
        return out

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def history_for(self, session_id: str) -> "HarnessChatMessageHistory":
        return HarnessChatMessageHistory(memory=self, session_id=session_id)


class HarnessChatMessageHistory(BaseChatMessageHistory):
    """Adapts `HarnessMemory` to LangChain's chat-history interface."""

    def __init__(self, memory: HarnessMemory, session_id: str):
        self._memory = memory
        self._session_id = session_id

    @property
    def messages(self) -> list[BaseMessage]:
        return self._memory.get_messages(self._session_id)

    def add_message(self, message: BaseMessage) -> None:
        role = "human" if isinstance(message, HumanMessage) else "ai"
        self._memory.remember(self._session_id, role, message.content)

    def clear(self) -> None:
        self._memory.clear(self._session_id)
