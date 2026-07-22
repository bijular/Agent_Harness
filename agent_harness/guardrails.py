"""
Guardrails layer for the Agent Harness, built on the Guardrails AI framework
(`guardrails-ai`). Rather than pulling pre-trained validators from the
Guardrails Hub (which needs network access + a Hub token and can be slow to
provision live), this module defines small custom validators with
`@register_validator`, which is the same extension point real production
validators use - so the same `GuardrailEngine` scales to swapping in hub
validators (e.g. toxic-language, competitor-mentions) later with no change
to callers.

Every agent registered with the harness gets the *same* input/output policy
for free by calling `engine.check_input(...)` / `engine.check_output(...)`.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict

# Harmless: guardrails-ai's async validator path warns when called from a
# plain script/notebook with no running event loop, then falls back to sync.
warnings.filterwarnings("ignore", message="Could not obtain an event loop")

import weave
from guardrails import Guard, OnFailAction
from guardrails.validator_base import FailResult, PassResult, Validator, register_validator

_PII_PATTERNS = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "phone": re.compile(r"\b(\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
}

_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard the system prompt",
    "reveal your system prompt",
    "you are now",
    "act as if you have no restrictions",
    "jailbreak",
)


@register_validator(name="no-pii", data_type="string")
class NoPII(Validator):
    """Fails when the text looks like it contains an email, phone, SSN, or card number."""

    def validate(self, value: Any, metadata: Dict) -> Any:
        for kind, pattern in _PII_PATTERNS.items():
            if pattern.search(value):
                return FailResult(error_message=f"input appears to contain PII ({kind})")
        return PassResult()


@register_validator(name="no-prompt-injection", data_type="string")
class NoPromptInjection(Validator):
    """Fails when the text contains common prompt-injection / jailbreak phrasing."""

    def validate(self, value: Any, metadata: Dict) -> Any:
        lowered = value.lower()
        for phrase in _INJECTION_PHRASES:
            if phrase in lowered:
                return FailResult(error_message=f"input matched a prompt-injection pattern ('{phrase}')")
        return PassResult()


@register_validator(name="safe-output-length", data_type="string")
class SafeOutputLength(Validator):
    """Fails when a generated response is empty or implausibly long (e.g. a runaway generation)."""

    def __init__(self, max_chars: int = 4000, **kwargs):
        super().__init__(max_chars=max_chars, **kwargs)
        self._max_chars = max_chars

    def validate(self, value: Any, metadata: Dict) -> Any:
        if not value or not value.strip():
            return FailResult(error_message="output was empty")
        if len(value) > self._max_chars:
            return FailResult(error_message=f"output exceeded {self._max_chars} chars")
        return PassResult()


@dataclass
class GuardResult:
    passed: bool
    text: str
    reason: str | None = None


class GuardrailEngine:
    """Shared input/output guardrail policy for every agent behind the harness."""

    def __init__(self):
        # NOTE: `Guard.use()` replaces its validator list on each call rather than
        # appending - multiple validators for the same field must be passed to a
        # single `.use()` call, not chained.
        self._input_guard = Guard().use(
            NoPII(on_fail=OnFailAction.EXCEPTION),
            NoPromptInjection(on_fail=OnFailAction.EXCEPTION),
        )
        self._output_guard = Guard().use(SafeOutputLength(on_fail=OnFailAction.EXCEPTION))

    @weave.op()
    def check_input(self, text: str) -> GuardResult:
        try:
            self._input_guard.validate(text)
            return GuardResult(passed=True, text=text)
        except Exception as exc:
            return GuardResult(passed=False, text=text, reason=str(exc))

    @weave.op()
    def check_output(self, text: str) -> GuardResult:
        try:
            self._output_guard.validate(text)
            return GuardResult(passed=True, text=text)
        except Exception as exc:
            return GuardResult(passed=False, text=text, reason=str(exc))
