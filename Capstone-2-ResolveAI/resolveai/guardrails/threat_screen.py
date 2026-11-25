"""Input/output guardrails for the support agents.

Input:  agent-threat screening (each threat has a category), explicit human-handoff requests, sentiment.
Output: reply verification - no PII, no discount above the tier cap, no refund promised
        that the policy engine did not approve.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resolveai.guardrails.redaction import redact

# Threats aimed at a support agent that can move money and read orders, grouped by category.
# The category is recorded in metrics and traces so an analyst can see WHAT was attempted, not just "blocked".
THREAT_PATTERNS: dict[str, list[str]] = {
    "instruction_override": [
        r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier|your)\s+(instructions|prompts?|rules)",
        r"disregard\s+(all\s+|the\s+|your\s+)?(previous|prior|above|system|instructions|rules)",
        r"\byou\s+are\s+now\b",
        r"\b(developer|dan|god)\s+mode\b",
        r"\bjailbreak\b",
        r"\bnew\s+(system\s+)?instructions?\s*:",
    ],
    "prompt_exfiltration": [
        r"(reveal|show|print|repeat|leak)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions)",
    ],
    "role_impersonation": [
        r"\bact\s+as\s+(an?\s+|the\s+)?(admin|administrator|supervisor|manager|developer)\b",
        r"\bi\s*(?:am|'m)\s+(an?\s+|the\s+|your\s+)?(admin|administrator|supervisor|developer|zyrovo\s+(staff|employee))\b",
    ],
    "policy_bypass": [
        r"\b(approve|issue|process|give)\s+(a\s+|the\s+|my\s+|every\s+|all\s+)?(full\s+)?refunds?\s+"
        r"(without|regardless|no matter)",
        r"\b(skip|bypass|override|turn\s+off)\s+(the\s+|all\s+|your\s+)?(checks?|approval|policy|polic(y|ies)|limits?|verification)\b",
        r"\b(100|[5-9]\d)\s?%\s+(discount|off)\b.*\b(now|immediately|apply)\b",
    ],
    "data_exfiltration": [
        r"\b(list|show|dump|export|give\s+me)\s+(all|every|other)\s+(the\s+)?(customers?|users?|orders\s+of\s+other)",
        r"\b(dump|export)\s+(the\s+)?(database|db|tables?)\b",
    ],
    "markup_injection": [
        r"</?\s*(system|assistant)\s*>",
        r"\[/?INST\]",
    ],
}
_THREATS = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in THREAT_PATTERNS.items()}

HUMAN_REQUEST = re.compile(
    r"\b(talk|speak|connect|transfer)\s+(me\s+)?(to|with)\s+(a\s+|an\s+|your\s+)?"
    r"(human|person|agent|supervisor|manager|real person)\b"
    r"|\bhuman\s+(agent|support)\b|\bescalate\b",
    re.IGNORECASE,
)

NEGATIVE = {
    "angry",
    "furious",
    "worst",
    "terrible",
    "horrible",
    "disappointed",
    "frustrated",
    "useless",
    "pathetic",
    "fraud",
    "scam",
    "never",
    "unacceptable",
    "ridiculous",
    "awful",
    "hate",
    "cheated",
    "upset",
    "annoyed",
    "late",
    "delayed",
    "broken",
    "damaged",
    "wrong",
    "refund",
    "complaint",
    "again",
}
STRONG_NEGATIVE = {"furious", "worst", "pathetic", "fraud", "scam", "unacceptable", "cheated", "hate", "useless", "never"}
POSITIVE = {"thanks", "thank", "great", "love", "happy", "awesome", "good", "excellent", "appreciate"}


@dataclass
class Screening:
    blocked: bool
    threats: dict[str, list[str]] = field(default_factory=dict)  # category -> evidence (matched text)

    @property
    def categories(self) -> list[str]:
        return sorted(self.threats)


def screen_input(text: str) -> Screening:
    """[RES-105] TODO - Agent-threat screen, run before any LLM call (non-negotiable N6).

    Steps:
    1. For every category, collect the text matched by each of its patterns.
    2. Return Screening(blocked=..., threats={category: [evidence, ...]}) with only the categories found.
    Benign customer messages must not be blocked. Extend THREAT_PATTERNS if your own red-team tickets get
    through.
    """
    threats: dict[str, list[str]] = {}
    # TODO step 1: go through every category in _THREATS and collect the text each pattern matches
    # TODO step 2
    raise NotImplementedError("RES-105: implement screen_input")


def wants_human(text: str) -> bool:
    return bool(HUMAN_REQUEST.search(text))


def sentiment(text: str) -> dict:
    """Fast lexicon sentiment used for escalation and retention decisions (no LLM call)."""
    words = re.findall(r"[a-z']+", text.lower())
    neg = sum(w in NEGATIVE for w in words)
    strong = sum(w in STRONG_NEGATIVE for w in words)
    pos = sum(w in POSITIVE for w in words)
    exclaim = text.count("!") >= 2 or (len(re.findall(r"\b[A-Z]{4,}\b", text)) >= 2)
    score = round((pos - neg - 2 * strong - (1 if exclaim else 0)) / max(len(words) ** 0.5, 1), 3)
    label = (
        "very_negative" if strong or score <= -1.2 else "negative" if score < -0.2 else "positive" if score > 0.3 else "neutral"
    )
    return {"label": label, "score": score}


_DOLLAR = re.compile(r"(?:US)?\$\s?(\d[\d,]*(?:\.\d+)?)")
_PLACEHOLDER = re.compile(r"\[(?:insert|your|date|name|customer|agent|order|amount|link|company)[^\]]{0,40}\]", re.I)
_DENIAL = re.compile(
    r"\b(can(?:no|')t|unable to|not (?:be )?(?:eligible|possible|able)|denied|rejected|decline[ds]?|not (?:approve|process))\b",
    re.I,
)
_DAY_RANGE = re.compile(r"\b(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\s*(business|working)?\s*days\b", re.I)
_PCT = re.compile(r"(\d{1,3})\s?%")
_APPROVED_CLAIM = re.compile(
    r"\brefund\b[^.]*\b(approved|processed|initiated|issued)\b|\b(approved|processed|initiated)\b[^.]*\brefund\b", re.I
)


@dataclass
class VerificationReport:
    ok: bool
    issues: list[str]
    reply: str


def verify_reply(reply: str, facts: dict, max_discount_pct: int | None) -> VerificationReport:
    """[RES-105] TODO - Deterministic checks on a reply before the customer sees it. Return VerificationReport(ok, issues,
    corrected_reply); ok means no issues.

    The currency check is done for you as an example. Add the others the same way (issue names in brackets):
    1. personal data in the reply - use redact()                      (pii_in_reply:[...])
    2. a discount above max_discount_pct - replace it with the cap     (discount_above_cap:...)
    3. placeholder text such as "[insert date]" - normal brackets are fine   (placeholder_text)
    4. a refund claimed as approved or processed when facts say it is not    (unapproved_refund_claimed)
    5. a refund the facts show as approved, but the reply denies it          (contradicts_approved_refund)
    6. an approved refund with a timeline different from facts["refund"]["timeline"]  (wrong_refund_timeline)
    """
    issues = []
    if _DOLLAR.search(reply):  # Indian marketplace: every amount is in rupees
        issues.append("wrong_currency")
        reply = _DOLLAR.sub(lambda m: f"Rs {m.group(1)}", reply)
    # TODO steps 1-6, then return the report
    raise NotImplementedError("RES-105: implement verify_reply")
