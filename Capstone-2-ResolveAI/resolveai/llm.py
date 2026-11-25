"""LLM access for every agent: free providers, a small/strong router with fallback, and a
per-ticket call budget so a misbehaving agent can never loop (or spend) without limit.
"""

from __future__ import annotations

import contextvars
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from resolveai.observability import agent_counters as M


class BudgetExceeded(RuntimeError):
    pass


class LLMUnavailable(RuntimeError):
    pass


# Calls made while handling the current ticket (set per request by the service layer).
_calls: contextvars.ContextVar[list | None] = contextvars.ContextVar("llm_calls", default=None)


def start_budget() -> list:
    calls: list = []
    _calls.set(calls)
    return calls


def build_chat_model(provider: str, model: str, settings) -> BaseChatModel:
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=settings.ollama_url,
            temperature=settings.temperature,
            client_kwargs={"timeout": settings.llm_timeout_s},
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise LLMUnavailable("RESOLVE_GROQ_API_KEY is empty - create a free key at console.groq.com")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=settings.groq_api_key, temperature=settings.temperature, timeout=60)
    raise LLMUnavailable(f"Unknown provider '{provider}' (use 'ollama' or 'groq')")


class LLMRouter:
    """small: triage / rewriting / grading / composing.  strong: tool-calling agents.
    If the chosen tier fails, the other tier is tried before giving up."""

    def __init__(self, small: BaseChatModel, strong: BaseChatModel, max_calls_per_ticket: int = 10):
        self.models = {"small": small, "strong": strong}
        self.max_calls = max_calls_per_ticket

    @classmethod
    def from_settings(cls, s) -> LLMRouter:
        return cls(
            build_chat_model(s.small_provider, s.small_model, s),
            build_chat_model(s.strong_provider, s.strong_model, s),
            s.max_agent_steps,
        )

    def model(self, tier: str) -> BaseChatModel:
        return self.models[tier]

    def record(self, tier: str, purpose: str) -> None:
        """[RES-106] TODO - Per-ticket cost guard (non-negotiable N7).

        Steps:
        1. If the current ticket's budget (calls) is already full, record the "llm_budget_exceeded" guardrail
           event and raise BudgetExceeded; otherwise add this call to it.
        2. Always count the call in M.LLM_CALLS.
        """
        calls = _calls.get()
        # TODO steps 1-2
        raise NotImplementedError("RES-106: implement record")

    def invoke(self, tier: str, messages: list[BaseMessage], purpose: str) -> AIMessage:
        """[RES-106] TODO - Call the requested model tier with a fallback.

        Steps:
        1. Try each tier in `order`: record the call in the budget first, then call the model and record its
           latency (M.LLM_LATENCY).
        2. A provider error moves on to the next tier, but a BudgetExceeded must never be swallowed.
        3. If every tier fails, raise LLMUnavailable.
        """
        order = [tier, "strong" if tier == "small" else "small"]
        last_exc: Exception | None = None
        # TODO steps 1-3
        raise NotImplementedError("RES-106: implement invoke")
