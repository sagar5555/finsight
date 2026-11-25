"""Deterministic policy engine - the single source of truth for money-moving decisions.

LLMs explain decisions; they never make them. Every rule here mirrors
knowledge/policies/*.md, and tests/test_policy_engine.py pins each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

RETURN_WINDOWS = {"electronics": 7, "fashion": 15, "home": 10, "beauty": 7, "books": 10, "groceries": 0}
DAMAGE_WINDOW_DAYS = 30
GROCERY_DAMAGE_WINDOW_DAYS = 2
DELAY_CANCEL_DAYS = 7  # pending more than this many days past the promised date -> cancel for refund
LATE_COUPON_DAYS = 3
LATE_COUPON_VALUE = 200.0
MAX_DISCOUNT_PCT = {"Platinum": 20, "Gold": 15, "Silver": 10, "Bronze": 5}
OFFER_COOLDOWN_DAYS = 90
DAMAGE_REASONS = {"damaged", "defective", "wrong_item"}
REFUND_REASONS = DAMAGE_REASONS | {"change_of_mind", "delayed", "cancel"}


@dataclass
class RefundDecision:
    eligible: bool
    code: str
    explanation: str
    amount: float
    needs_approval: bool
    policy: str = "Returns and Refunds Policy"

    def to_dict(self) -> dict:
        return asdict(self)


def _days_between(earlier: str, today: date) -> int:
    return (today - date.fromisoformat(earlier)).days


def evaluate_refund(order: dict, reason: str, today: date, auto_limit: float, existing_refunds: int = 0) -> RefundDecision:
    """[RES-102] TODO - Decide refund eligibility exactly as knowledge/policies/returns_and_refunds.md says.
    Code decides refunds - an LLM never does (non-negotiable N1).

    Steps:
    1. Handle the cases that do not depend on dates: an existing refund, orders already closed, orders not
       yet shipped.
    2. Orders in transit: apply the delayed-order rule (DELAY_CANCEL_DAYS).
    3. Delivered orders: damaged / defective / wrong items (with the groceries exception), groceries, then the
       category return window (RETURN_WINDOWS). The policy has exceptions, so the ORDER of your checks matters.
    4. Return a RefundDecision whose code is one of: duplicate, already_closed, not_shipped_cancel,
       delayed_cancel, in_transit, damaged_within_window, damage_window_passed, non_returnable,
       within_return_window, return_window_passed.
    Rules: an ineligible decision has amount 0; needs_approval is true when eligible and above auto_limit;
    every decision carries a short, customer-friendly explanation.
    Tests: tests/test_policy_engine.py
    """
    reason = reason if reason in REFUND_REASONS else "change_of_mind"
    amount = float(order["amount"])
    status = order["status"]
    # TODO steps 1-4
    raise NotImplementedError("RES-102: implement evaluate_refund")


def late_delivery_coupon(order: dict, today: date) -> float:
    """[RES-102] TODO - Late-delivery coupon from knowledge/policies/shipping_and_delivery.md.

    Steps:
    1. Decide which order statuses can never earn a coupon.
    2. Measure how late the order is: delivered orders against their delivery date, orders still on their way
       against today.
    3. Return LATE_COUPON_VALUE when it is more than LATE_COUPON_DAYS late, otherwise 0.
    """
    promised = date.fromisoformat(order["promised_on"])
    # TODO steps 1-3
    raise NotImplementedError("RES-102: implement late_delivery_coupon")


def max_discount_pct(tier: str) -> int:
    return MAX_DISCOUNT_PCT.get(tier, 5)


def offer_allowed(last_offer_on: str | None, today: date) -> bool:
    """[RES-102] TODO - Enforce the retention-offer cooldown from knowledge/policies/loyalty_and_retention_offers.md.

    Steps:
    1. A customer who never had an offer (last_offer_on is None) may get one.
    2. Otherwise allow it only if the last offer is at least `cooldown` days old.
    """
    cooldown = OFFER_COOLDOWN_DAYS
    # TODO steps 1-2
    raise NotImplementedError("RES-102: implement offer_allowed")


def clamp_discount(requested_pct: float, tier: str) -> int:
    """[RES-102] TODO - Hard guardrail: whatever discount is requested, return a whole-number percentage that is never negative
    and never above the tier's maximum (cap below).
    """
    cap = max_discount_pct(tier)
    # TODO: round the request and keep it between 0 and cap
    raise NotImplementedError("RES-102: implement clamp_discount")


def refund_timeline(payment_method: str) -> str:
    """Exact refund timeline from the Returns and Refunds Policy - quoted verbatim to customers."""
    if payment_method == "Cash on delivery":
        return "within 24 hours to your Zyrovo Wallet (or 5-7 business days to a bank account)"
    return "within 5-7 business days to your original payment method"
