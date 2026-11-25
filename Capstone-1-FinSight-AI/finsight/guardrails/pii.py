"""PII detection & masking tuned for Indian financial data (DPDP Act awareness).

Masking runs on the user question *before* it reaches any LLM and on the answer
before it leaves the API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _luhn_ok(number: str) -> bool:
    """[W2] TODO - Luhn checksum so random 16-digit numbers are not mistaken for card numbers.

    Strip non-digits; valid card numbers have 13-19 digits and pass the Luhn algorithm
    (double every second digit from the right, subtract 9 if > 9, total % 10 == 0).
    """
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    # TODO: walk the digits from the right; double every second one (subtract 9 if the result is > 9);
    #       add everything up and return True when the total is divisible by 10.
    raise NotImplementedError("W2: implement _luhn_ok")


PII_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    # [W2] TODO - add regexes for the remaining Indian financial identifiers.
    # tests/test_guardrails.py shows example inputs for each one.
    #   "AADHAAR": 12 digits, first digit 2-9, optional space/hyphen every 4 digits
    #   "CARD":    13-19 digits with optional spaces/hyphens (validate with _luhn_ok when masking)
    #   "IFSC":    4 letters + '0' + 6 alphanumerics, e.g. HDFC0001234
    #   "PHONE":   Indian mobile, optional +91 / 0 prefix, starts with 6-9, 10 digits
    #   "ACCOUNT": 'account no' / 'a/c' followed by 9-18 digits
    # Careful: financial figures such as "₹5,62,000 crore" or "FY2024-25" must NOT match.
}


@dataclass
class PIIResult:
    text: str
    found: dict[str, int]

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def mask_pii(text: str) -> PIIResult:
    """[W2] TODO - Replace every PII match with "[<LABEL>_REDACTED]" and count matches per label.

    - Apply patterns in a deliberate order (e.g. EMAIL, PAN, IFSC, ACCOUNT, CARD, AADHAAR, PHONE)
      so one long number is not classified twice.
    - CARD matches that fail _luhn_ok must be left unchanged.
    - Return PIIResult(masked_text, {"PAN": 1, ...}).
    """
    found: dict[str, int] = {}

    def replacer(label: str):
        def _sub(m: re.Match) -> str:
            # TODO 1: if label == "CARD" and the match fails _luhn_ok, return m.group(0) unchanged;
            #         otherwise add 1 to found[label] and return f"[{label}_REDACTED]".
            raise NotImplementedError("W2: implement the replacement in mask_pii")

        return _sub

    # TODO 2: for each label in your chosen order: text = PII_PATTERNS[label].sub(replacer(label), text)
    # TODO 3: return PIIResult(text=text, found=found)
    raise NotImplementedError("W2: implement mask_pii")
