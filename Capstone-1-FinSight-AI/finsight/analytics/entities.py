"""Financial entity extraction (Module 4: NER).

Uses spaCy's free `en_core_web_sm` model when installed and always adds
finance-specific regex entities that generic NER misses (crore/lakh amounts,
fiscal periods, ratios).
"""

from __future__ import annotations

import re
from functools import lru_cache

FIN_PATTERNS = {
    "PERCENT": r"-?\d+(?:\.\d+)?\s?(?:%|per\s?cent|bps|basis points)",
    # [W1] TODO (Module 4 - NER) - add the other finance-specific entity types generic NER misses.
    # tests/test_entities.py lists the exact cases.
    #   "MONEY":         ₹6,120 crore, Rs. 610 crore, 45 lakh (currency symbols and Indian crore/lakh units)
    #   "FISCAL_PERIOD": FY2024-25, FY25, Q1 FY2025-26, Q4 FY25, H1 FY26
    #   "METRIC":        banking acronyms - GNPA, NNPA, CRAR, LCR, NIM, CASA, GS3, PCR, ROA, ROE, ...
    #                    (must be case-sensitive: "pcr-test" in running text is not a metric - see CASE_SENSITIVE)
}
# Metric acronyms are case-sensitive ("PCR" is a metric, "pcr" in running text is not).
CASE_SENSITIVE = {"METRIC"}
_COMPILED = {label: re.compile(p, 0 if label in CASE_SENSITIVE else re.IGNORECASE) for label, p in FIN_PATTERNS.items()}


@lru_cache(maxsize=1)
def _spacy():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:  # spaCy or the model not installed -> regex only
        return None


def extract_entities(text: str) -> list[dict]:
    """[W1] TODO - Extract financial entities from `text`.

    Each entity is {"text": ..., "label": ..., "source": "regex" | "spacy"}; the same (label, text) appears only once.
    """
    found: dict[tuple[str, str], dict] = {}
    # TODO 1: for every (label, compiled regex) in _COMPILED, for every match: value = match text stripped;
    #         found.setdefault((label, value.lower()), {"text": value, "label": label, "source": "regex"}).
    # TODO 2: nlp = _spacy(); if it is not None, add its ORG, PERSON, GPE, DATE and LAW entities from
    #         nlp(text[:100_000]).ents the same way, with "source": "spacy".
    # TODO 3: return list(found.values()).
    raise NotImplementedError("W1: implement extract_entities")


def entity_backend() -> str:
    return "spacy+regex" if _spacy() is not None else "regex"
