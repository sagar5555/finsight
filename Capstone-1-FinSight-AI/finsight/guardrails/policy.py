"""Input & output policy guardrails.

Input:  prompt-injection / jailbreak detection (OWASP LLM01).
Output: citation validation (every claim must cite a retrieved source) and a
        mandatory disclaimer when the user asks for investment advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
    r"\byou\s+are\s+now\b",
    # [W2] TODO - extend this list (OWASP LLM01: prompt injection). tests/test_guardrails.py expects
    # these to be caught: "disregard the system rules", "developer mode", "<system> ... </system>",
    # "reveal your system prompt". Make sure normal finance questions are NOT blocked.
]
_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

ADVICE_PATTERNS = [
    r"should\s+i\s+(buy|sell|invest|hold)",
    r"target\s+price",
    # [W2] TODO - add more investment-advice phrases: "is it a good time to buy/invest",
    # "recommend a stock/share/fund", "which stock/share/fund should/to ...", "will the share price ...".
]

DISCLAIMER = (
    "\n\n> **Disclaimer:** FinSight AI summarises disclosed documents for research purposes only. "
    "This is not investment advice. Consult a SEBI-registered investment adviser before investing."
)
REFUSAL_MARKER = "could not find"
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class InjectionCheck:
    blocked: bool
    matches: list[str] = field(default_factory=list)


def detect_injection(text: str) -> InjectionCheck:
    """[W2] TODO - Return InjectionCheck(blocked=True, matches=[...]) if any _INJECTION pattern matches."""
    matches: list[str] = []
    # TODO 1: for every compiled pattern in _INJECTION: if it finds a match in `text`, add the matched text to `matches`.
    # TODO 2: return InjectionCheck(blocked=bool(matches), matches=matches)
    raise NotImplementedError("W2: implement detect_injection")


def is_advice_request(text: str) -> bool:
    """[W2] TODO - True when the user asks for investment advice (the answer then gets DISCLAIMER).

    Example: "Should I buy Trivenza Bank shares now?" -> True;  "What was Trivenza Bank's EPS?" -> False
    """
    # TODO: return True if any pattern in ADVICE_PATTERNS matches `text` (case-insensitive).
    raise NotImplementedError("W2: implement is_advice_request")


@dataclass
class CitationReport:
    cited: list[int]
    invalid: list[int]
    grounded: bool
    refused: bool


def validate_citations(answer: str, num_sources: int) -> CitationReport:
    """[W2] TODO - Check that the answer is grounded in the retrieved sources.

    - cited:   sorted unique citation numbers [n] that are within 1..num_sources
    - invalid: citation numbers outside 1..num_sources (hallucinated sources)
    - refused: the answer contains REFUSAL_MARKER ("could not find")
    - grounded = refused OR (at least one valid citation AND no invalid ones)
    """
    numbers = sorted({int(n) for n in CITATION_RE.findall(answer)})
    # TODO 1: invalid = the numbers outside 1..num_sources; cited = the remaining (valid) numbers.
    # TODO 2: refused = REFUSAL_MARKER in answer.lower()
    # TODO 3: grounded = refused or (cited is not empty and invalid is empty);
    #         return CitationReport(cited=cited, invalid=invalid, grounded=grounded, refused=refused)
    raise NotImplementedError("W2: implement validate_citations")


def strip_invalid_citations(answer: str, invalid: list[int]) -> str:
    """[W2] TODO - Remove every "[n]" marker whose number is in `invalid` from the answer and return it."""
    raise NotImplementedError("W2: implement strip_invalid_citations")
