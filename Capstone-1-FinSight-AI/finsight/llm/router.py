"""Cost/latency-aware model router.

Simple factual look-ups ("What was the net profit?") go to the small model.
Analytical questions (comparisons, trends, calculations, multi-document) go to the
strong model. The decision is rule-based so it is explainable and free to compute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finsight.llm.providers import ChatModel, LLMError, LLMResponse

ANALYTICAL_PATTERNS = [
    r"\bcompar\w*",
    r"\bversus\b",
    r"\bwhy\b",
    # [W1] TODO - add more regexes for words that make a question analytical: "vs", trends and changes,
    # growth, calculations, "explain", analysis, impact, risk, implications, summaries, differences,
    # "over the", "between", "both", "how did/has/does/will". Use word boundaries (\b).
]
_ANALYTICAL = re.compile("|".join(ANALYTICAL_PATTERNS), re.IGNORECASE)


@dataclass
class RouteDecision:
    tier: str  # "small" | "strong"
    score: int
    reasons: list[str]


def score_complexity(question: str) -> RouteDecision:
    """[W1] TODO - Decide which model tier answers the question (Module 6, Session 9: routing).

    Suggested scoring (you may design your own - justify it in your report):
      +2 per distinct analytical term matched by _ANALYTICAL
      +1 if the question is longer than 25 words
      +2 if it mentions two or more reporting periods (FY25, Q1 FY26, ...)
    tier = "strong" if score >= 2 else "small". Always return human-readable `reasons`.
    Watch out: metric names like "Liquidity Coverage Ratio" are NOT analytical questions.
    """
    reasons: list[str] = []
    score = 0
    terms = {m.group(0).lower() for m in _ANALYTICAL.finditer(question)}
    # TODO 1: if there are analytical terms: score += 2 * len(terms) and add a reason such as "analytical terms: [...]".
    # TODO 2: more than 25 words -> score += 1 and add a reason.
    # TODO 3: two or more reporting periods (a regex for FY25 / FY2024-25 / Q1 FY26 ...) -> score += 2 and add a reason.
    # TODO 4: tier = "strong" if score >= 2 else "small";
    #         return RouteDecision(tier, score, reasons or ["simple factual lookup"]).
    raise NotImplementedError("W1: implement score_complexity")


class ModelRouter:
    def __init__(self, small: ChatModel, strong: ChatModel):
        """[W1] TODO - Keep both models in self.models = {"small": small, "strong": strong}.

        The API, the evaluation harness and the tests read self.models to show which models are in use.
        """
        raise NotImplementedError("W1: implement ModelRouter.__init__")

    def chat(self, tier: str, messages: list[dict], **kwargs) -> tuple[LLMResponse, str]:
        """[W1] TODO - Call self.models[tier].chat(messages, **kwargs).

        If it raises LLMError, fall back to the other tier. Return (response, tier_actually_used).
        If both tiers fail, raise LLMError.
        """
        order = [tier, "small" if tier == "strong" else "strong"]
        # TODO 1: for each tier t in order: try to return (self.models[t].chat(messages, **kwargs), t);
        #         on LLMError remember the error and try the next tier.
        # TODO 2: if both tiers failed, raise LLMError with a message that includes the last error.
        raise NotImplementedError("W1: implement ModelRouter.chat with fallback")
