"""Agent tools. Plain, typed Python functions; also exposed as LangChain tools and over MCP.

Security: tools are bound to ONE authenticated customer. An agent cannot read or act on
another customer's orders even if a user (or a prompt injection) asks it to - OWASP API1
(broken object-level authorisation) is enforced in code, not in the prompt.
"""

from __future__ import annotations

from datetime import date

from langchain_core.tools import StructuredTool

from resolveai.ml.models import churn_probability, loyalty_tier
from resolveai.store.db import DuplicateRefundError, Store
from resolveai.tools import policy_engine as pe

NOT_FOUND = {"error": "order_not_found", "message": "No order with that ID was found on this customer's account."}


class Toolkit:
    def __init__(self, store: Store, settings, retriever=None):
        self.store = store
        self.s = settings
        self.retriever = retriever

    @property
    def today(self) -> date:
        return self.s.today

    # ------------------------------------------------------------------ ownership guard
    def _owned_order(self, customer_id: str, order_id: str) -> dict | None:
        order = self.store.get_order(order_id.strip())
        return order if order and order["customer_id"] == customer_id else None

    # ------------------------------------------------------------------ tools
    def lookup_order(self, customer_id: str, order_id: str) -> dict:
        """[RES-103] TODO - Tool: details of ONE order belonging to the signed-in customer (non-negotiable N3).

        Steps:
        1. Ownership: if the order is not this customer's, return NOT_FOUND - another customer's order must look
           exactly like a missing one.
        2. Return the order fields: order_id, product, category, amount, status, payment_method, ordered_on,
           promised_on, delivered_on, carrier, tracking_id.
        3. Add days_past_promised_date - for pending orders only, never negative.
        4. Add late_delivery_coupon (policy engine) and the most recent tracking events (last 4) from self.store.
        """
        order = self._owned_order(customer_id, order_id)  # None if it is not this customer's order
        # TODO steps 1-4
        raise NotImplementedError("RES-103: implement lookup_order")

    def list_customer_orders(self, customer_id: str) -> list[dict]:
        return [
            {k: o[k] for k in ("order_id", "product", "amount", "status", "ordered_on")}
            for o in self.store.list_orders(customer_id, limit=8)
        ]

    def customer_profile(self, customer_id: str) -> dict:
        c = self.store.get_customer(customer_id)
        if not c:
            return {"error": "customer_not_found"}
        tier = loyalty_tier(c, self.s.models_dir)
        return {
            "customer_id": c["customer_id"],
            "first_name": c["name"].split()[0],
            "city": c["city"],
            "tier": tier,
            "churn_probability": churn_probability(c, self.s.models_dir),
            "max_discount_pct": pe.max_discount_pct(tier),
            "offer_allowed": pe.offer_allowed(c["last_offer_on"], self.today),
            "complaints_90d": c["complaints_90d"],
            "late_deliveries": c["late_deliveries"],
        }  # deliberately no email / phone: agents do not need PII

    def check_refund_eligibility(self, customer_id: str, order_id: str, reason: str) -> dict:
        """[RES-103] TODO - Tool: can this order be refunded?

        Steps:
        1. Ownership: if the order is not this customer's, return NOT_FOUND.
        2. Count the refunds that already exist for the order.
        3. Ask the policy engine for a decision.
        4. Return order_id, product and the decision fields.
        """
        order = self._owned_order(customer_id, order_id)  # None if it is not this customer's order
        # TODO steps 1-4
        raise NotImplementedError("RES-103: implement check_refund_eligibility")

    def create_refund(self, customer_id: str, order_id: str, reason: str, thread_id: str | None = None) -> dict:
        """[RES-103] TODO - Tool: create a refund only if the policy engine says it is eligible - never trust the caller.

        Steps:
        1. Ownership: if the order is not this customer's, return {"created": False, **NOT_FOUND}.
        2. Idempotency: LangGraph re-runs an interrupted node when it resumes. If this thread already has a
           refund for the order, return it with "created": False, "reused": True and the same needs_approval,
           code and explanation - never create a duplicate.
        3. Re-check eligibility with the policy engine; if not eligible return created False with the decision.
        4. Store the refund: pending approval (decided by "pending") above the auto-approve limit, otherwise
           approved (decided by "auto"). Return created True with the refund, needs_approval, code and explanation.
        Helpers: resolveai/store/db.py
        """
        order = self._owned_order(customer_id, order_id)  # None if it is not this customer's order
        # TODO steps 1-4
        raise NotImplementedError("RES-103: implement create_refund")

    def search_policies(self, query: str) -> list[dict]:
        if self.retriever is None:
            return []
        try:
            hits = self.retriever.search(query)
        except Exception:  # embedding backend down: degrade to "no policy found", never crash the conversation
            return []
        return [{"policy": h.policy, "section": h.section, "text": h.text, "score": h.score} for h in hits]

    # ------------------------------------------------------------------ LangChain adapters
    def langchain_tools(self, customer_id: str) -> list[StructuredTool]:
        """[RES-103] TODO - Return the LangChain tools the ReAct order agent may use.

        The first tool is written for you as an example: the customer is fixed when the tools are created,
        so customer_id is NOT an argument the LLM can fill in (non-negotiable N3).
        Steps:
        1. Write list_my_orders() and search_policies(query) the same way.
        2. Wrap all three as StructuredTools and return them. The LLM chooses tools by reading their names
           and docstrings, so write clear ones.
        """

        def lookup_order(order_id: str) -> dict:
            """Get status, delivery dates, carrier, tracking events and delay information for one order ID (e.g. ORD-50005)."""
            return self.lookup_order(customer_id, order_id)

        # TODO step 1: list_my_orders() and search_policies(query)
        # TODO step 2: return the three StructuredTools
        raise NotImplementedError("RES-103: implement langchain_tools")
