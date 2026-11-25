"""ResolveAI supervisor graph (LangGraph, Module 7 Classes 2-5).

  guard_input -> triage -+-> order_agent ----+
                         +-> refund_agent ---+-> assess_customer -+-> retention_crew -+-> compose -> verify -> END
                         +-> knowledge_agent +                    +-------------------+
                         +-> escalate -> END
  guard_input -(blocked)-> END

- order_agent:     ReAct agent (LLM + tools) bound to the authenticated customer
- refund_agent:    deterministic policy engine + human-in-the-loop interrupt above the auto-approve limit
- knowledge_agent: agentic RAG - rewrite query, retrieve, grade relevance, retry once
- retention_crew:  CrewAI crew for at-risk or very unhappy customers (offer clamped to policy)
- verify:          deterministic output guardrails before anything reaches the customer
Conversation memory = LangGraph checkpointer (one thread per conversation).
"""

from __future__ import annotations

import json
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.types import interrupt

from resolveai.agents import prompts as P
from resolveai.agents.retention_crew import RuleBasedRetention, finalise_offer
from resolveai.guardrails import threat_screen
from resolveai.guardrails.redaction import redact
from resolveai.llm import BudgetExceeded, LLMUnavailable
from resolveai.observability import agent_counters as M

INTENTS = {"order_status", "refund", "policy_question", "complaint", "human_request", "other"}
UNCERTAIN_INTENTS = {"other", "complaint"}
ORDER_ID = re.compile(r"\bORD[-\s]?(\d{5})\b", re.IGNORECASE)
BLOCKED_REPLY = "I can't help with that request. I can help you with orders, deliveries, returns, refunds and Zyrovo policies."
PER_TURN_RESET = {
    "intent": "",
    "order_id": None,
    "refund_reason": None,
    "route": "",
    "facts": {},
    "agents_used": [],
    "status": "",
    "offer": None,
    "draft": "",
    "reply": "",
    "verification": {},
    "redactions": {},
    "threats": [],
}


class TicketState(TypedDict, total=False):
    thread_id: str
    turn: int
    customer_id: str
    message: str
    messages: Annotated[list, add_messages]  # conversation memory (persisted by the checkpointer)
    redactions: dict
    threats: list  # threat categories found by the input screen (blocked turns)
    sentiment: dict
    intent: str
    order_id: str | None
    last_order_id: str | None  # remembered across turns: "and when will it arrive?"
    refund_reason: str | None
    route: str
    facts: dict
    agents_used: list
    status: str  # resolved | needs_info | escalated | blocked  (awaiting_approval = graph interrupted)
    offer: dict | None
    draft: str
    reply: str
    verification: dict


# ---------------------------------------------------------------------- triage helpers (rules)
REFUND_WORDS = re.compile(r"\b(refund|return|cancel|money back|replace|replacement|exchange)\b", re.I)
STATUS_WORDS = re.compile(
    r"\b(where|track|tracking|status|arriv\w*|deliver\w*|ship(ped)?|dispatched|late|delayed|when will|not received|eta)\b",
    re.I,
)
POLICY_WORDS = re.compile(
    r"\b(policy|policies|warranty|how long|how many|window|cod|cash on delivery|payment|loyalty|tier|member|coupon|"
    r"discount|goodwill|offer|attempts?|courier|assembl\w*|furniture|can i|do you|support hours)\b",
    re.I,
)
COMPLAINT_WORDS = re.compile(r"\b(worst|terrible|disappointed|frustrated|unacceptable|complain\w*|angry|useless)\b", re.I)
REASONS = [
    ("wrong_item", r"\bwrong (item|product|book|size|colou?r)|not what i ordered|different (item|product)"),
    ("damaged", r"\b(damaged|broken|cracked|dented|smashed)\b"),
    ("defective", r"\b(defective|not working|doesn'?t work|stopped working|faulty|dead on arrival)\b"),
    ("delayed", r"\b(late|delayed|not (yet )?(arrived|delivered|received)|still waiting)\b"),
    ("cancel", r"\bcancel\b"),
    ("change_of_mind", r"\b(don'?t (need|want|like)|changed my mind|no longer need|not needed)\b"),
]


# A *request* to return/refund (vs. a *question about* the returns policy)
REFUND_ACTION = re.compile(
    r"\b(i want|i'?d like|i need|please|want to|need to|help me|initiate|start|process|get)\b"
    r"[^.?!]*\b(refund|return|cancel|money back|replace|replacement|exchange)",
    re.I,
)
QUESTION_FORM = re.compile(r"^\s*(what|how|which|when|is|are|do|does|can|could|will)\b|\?\s*$", re.I)
NOT_A_QUERY = re.compile(r"\b(i cannot|i can't|i'm sorry|sorry|unable to|as an ai)\b", re.I)


def usable_query(x: dict) -> str:
    """Keep the rewritten search query only if it is one; a refusal or an answer falls back to the customer's words."""
    query = x["query"].strip().strip('"').strip()
    if not query or NOT_A_QUERY.search(query) or len(query.split()) > 12:
        return x["question"]
    return query


def rule_triage(text: str) -> dict:
    """[RES-104] TODO - Rule-based triage, no LLM. Return {"intent": ..., "refund_reason": ...}.

    Steps (the reason and the order-ID check are done for you):
    1. Decide the intent - one of human_request, policy_question, refund, order_status, complaint, other -
       using the keyword patterns above.
    2. Choose a priority: an explicit request for a human always wins, and a policy QUESTION
       ("what is the return window?") must not be routed as a refund REQUEST ("I want to return ORD-50001").
       Think about question form, order IDs, refund actions and damage.
    Tests: tests/test_tools_and_guardrails.py::test_rule_triage lists every case your rules must pass.
    """
    reason = next((r for r, rx in REASONS if re.search(rx, text, re.I)), None)
    has_order = find_order_id(text) is not None
    # TODO steps 1-2
    raise NotImplementedError("RES-104: implement rule_triage")


def find_order_id(text: str) -> str | None:
    """[RES-104] TODO - Find an order ID in free text and return it in the canonical form ORD-12345, or None.
    Customers type it in different ways (see ORDER_ID and the tests).
    """
    m = ORDER_ID.search(text)
    # TODO: return the canonical ID, or None
    raise NotImplementedError("RES-104: implement find_order_id")


def parse_json_object(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


POLICY_QUERY = {
    "delayed_cancel": "delayed undelivered orders more than 7 days cancel full refund",
    "not_shipped_cancel": "cancel order not yet shipped placed full refund",
    "in_transit": "shipped orders cannot be cancelled refuse delivery",
    "damaged_within_window": "damaged defective wrong item return 30 days",
    "damage_window_passed": "damaged defective wrong item return 30 days",
    "non_returnable": "groceries not returnable",
}


def policy_query_for(code: str, category: str) -> str:
    """Retrieve the policy section that matches the decision (a loosely related excerpt misleads the LLM)."""
    return POLICY_QUERY.get(code, f"{category} return window days")


def outcome_summary(state: dict) -> str:
    """One deterministic sentence stating what was decided - the composer must not contradict it."""
    f, parts = state.get("facts", {}), []
    refund, decision = f.get("refund"), f.get("refund_decision")
    if refund:
        status = {
            "approved": "APPROVED",
            "pending_approval": "PENDING SUPERVISOR APPROVAL (not approved yet)",
            "rejected": "REJECTED by a supervisor",
        }[refund["status"]]
        rejected = refund["status"] == "rejected"
        parts.append(
            f"Refund {refund['refund_id']} for order {refund['order_id']} (Rs {refund['amount']:,.0f}) is {status}."
            # A supervisor's rejection is a human judgement, not a policy rule: the order met the policy, so the
            # eligibility explanation must not be offered as the reason (real models turned it into invented rules).
            + (
                " A supervisor reviewed it manually. Do NOT give a policy reason; say the customer can reply to ask"
                " for the decision to be reviewed again."
                if rejected
                else (f" Reason: {refund['why']}" if refund.get("why") else "")
            )
            + (f" Money arrives {refund['timeline']}." if refund["status"] == "approved" and refund.get("timeline") else "")
        )
    elif decision and "explanation" in decision:
        parts.append(f"Refund/return NOT possible for order {decision.get('order_id')}: {decision['explanation']}")
    if f.get("coupon"):
        parts.append(f"A Rs {f['coupon']:.0f} late-delivery coupon has been added.")
    if state.get("offer"):
        parts.append(f"Retention offer: {state['offer']['value']}% off the next order.")
    if f.get("need_order_id"):
        parts.append("Ask the customer for the order ID.")
    return " ".join(parts)


def enforce_mentions(reply: str, state: dict) -> tuple[str, list[str]]:
    """Append any money-related fact the LLM left out (coupon, offer, refund ID) - deterministically."""
    f, added = state.get("facts", {}), []
    refund, low = f.get("refund"), reply.lower()
    if refund:
        status = refund["status"]
        if status == "approved" and "approv" not in low:
            reply += (
                f" Your refund {refund['refund_id']} of Rs {refund['amount']:,.0f} is approved and arrives "
                f"{refund.get('timeline', 'within 5-7 business days')}."
            )
            added.append("refund_outcome")
        elif status == "pending_approval" and "review" not in low:
            reply += f" Your refund request {refund['refund_id']} is being reviewed by a supervisor."
            added.append("refund_outcome")
        elif status == "rejected" and "not" not in low and "reject" not in low and "unable" not in low:
            reply += f" After review, refund request {refund['refund_id']} could not be approved."
            added.append("refund_outcome")
        elif refund["refund_id"] not in reply:
            reply += f" (Refund reference: {refund['refund_id']}.)"
            added.append("refund_id")
    if f.get("need_order_id") or (f.get("orders") and not f.get("order")):
        if "ORD-" not in reply and f.get("orders"):
            recent = ", ".join(f"{o['order_id']} ({o['product']}, {o['status'].replace('_', ' ')})" for o in f["orders"][:4])
            reply += f" Your recent orders are: {recent}. Which one would you like me to check?"
            added.append("order_list")
    if f.get("coupon") and f"{f['coupon']:.0f}" not in reply:
        reply += f" We've also added a Rs {f['coupon']:.0f} late-delivery coupon to your account."
        added.append("coupon")
    if state.get("offer") and f"{state['offer']['value']}%" not in reply:
        reply += f" As a thank-you for your patience, here is {state['offer']['value']}% off your next order."
        added.append("offer")
    return reply, added


# ---------------------------------------------------------------------- deterministic reply template
def template_reply(state: dict) -> str:
    """Safe, fact-only reply used when the LLM is unavailable or its draft fails verification."""
    f = state.get("facts", {})
    name = (f.get("profile") or {}).get("first_name", "there")
    parts = [f"Hi {name},"]
    if f.get("need_order_id"):
        parts.append("could you share the order ID (for example ORD-12345) so I can check this for you?")
    refund, decision, order = f.get("refund"), f.get("refund_decision"), f.get("order")
    if refund and refund.get("status") == "approved":
        parts.append(
            f"your refund {refund['refund_id']} of Rs {refund['amount']:,.0f} for order {refund['order_id']} "
            f"is approved. The money arrives {refund.get('timeline', 'within 5-7 business days')}."
        )
    elif refund and refund.get("status") == "pending_approval":
        parts.append(
            f"your refund request {refund['refund_id']} for order {refund['order_id']} is being reviewed by "
            "a supervisor. We will update you shortly."
        )
    elif refund and refund.get("status") == "rejected":
        parts.append(f"after review, the refund request for order {refund['order_id']} could not be approved.")
    elif decision and "explanation" in decision:
        parts.append(f"I checked order {decision.get('order_id', '')}: {decision['explanation']}")
    elif decision and decision.get("error"):
        parts.append(decision["message"])
    if order and "error" not in order:
        when = order.get("delivered_on") or order.get("promised_on")
        parts.append(
            f"Order {order['order_id']} ({order['product']}) is {order['status'].replace('_', ' ')} "
            f"via {order['carrier']}; {'delivered on' if order.get('delivered_on') else 'promised for'} {when}."
        )
    elif order and order.get("error"):
        parts.append(order["message"])
    if f.get("coupon"):
        parts.append(f"For the delay, we've added a Rs {f['coupon']:.0f} late-delivery coupon to your account.")
    if state.get("offer"):
        parts.append(f"As a goodwill gesture, here is {state['offer']['value']}% off your next order.")
    if f.get("policy_hits"):
        hit = f["policy_hits"][0]
        body = hit["text"].split("\n", 1)[-1].strip().split("\n")[0]
        parts.append(f"Per our {hit['policy']} ({hit['section']}): {body}")
    elif f.get("no_policy_match"):
        parts.append("I couldn't find this in our policies, so I'm flagging it for a support specialist.")
    if len(parts) == 1:
        parts.append("how can I help you with your order today?")
    return " ".join(parts)


# ---------------------------------------------------------------------- graph builder
class GraphDeps:
    def __init__(self, settings, store, toolkit, router, retriever=None, crew=None, memory=None, tracer=None):
        self.s, self.store, self.tools, self.router = settings, store, toolkit, router
        self.retriever, self.crew, self.memory, self.tracer = retriever, crew or RuleBasedRetention(), memory, tracer


def build_graph(d: GraphDeps, checkpointer=None):
    s = d.s

    def add_agent(state: dict, name: str, count: bool = True) -> list:
        if count:
            M.AGENT_RUNS.labels(name).inc()
        return [*state.get("agents_used", []), name]

    # ---- guard_input ------------------------------------------------------------
    def guard_input(state: TicketState) -> dict:
        # ResolveService.chat has already redacted the message (and passes the counts in "redactions");
        # redacting again is a no-op for it and a safety net for anyone who invokes the graph directly.
        masked = redact(state["message"])
        found = dict(state.get("redactions") or {})
        for kind, count in masked.found.items():
            found[kind] = found.get(kind, 0) + count
        screening = threat_screen.screen_input(masked.text)
        base = {**PER_TURN_RESET, "agents_used": ["guard_input"]}
        if found:
            M.GUARDRAIL.labels("pii_input").inc()
        if screening.blocked:
            for category in screening.categories:
                M.GUARDRAIL.labels(f"threat_{category}").inc()
            return {
                **base,
                "message": masked.text,
                "status": "blocked",
                "reply": BLOCKED_REPLY,
                "intent": "blocked",
                "threats": screening.categories,
                "redactions": found,
                "messages": [HumanMessage("[blocked message]"), AIMessage(BLOCKED_REPLY)],
            }
        return {
            **base,
            "message": masked.text,
            "redactions": found,
            "sentiment": threat_screen.sentiment(masked.text),
            "messages": [HumanMessage(masked.text)],
        }

    # ---- triage -----------------------------------------------------------------
    def triage(state: TicketState) -> dict:
        text = state["message"]
        rules = rule_triage(text)
        intent, reason = rules["intent"], rules["refund_reason"]
        # Hybrid triage: confident rule decisions (refund, policy question, order status, human request) are final.
        # The LLM only refines UNCERTAIN cases ("other", "complaint") - real models were seen downgrading
        # "my earbuds stopped working" to a complaint and "how many delivery attempts?" to an order lookup.
        if intent in UNCERTAIN_INTENTS:
            recent = [
                f"{'customer' if isinstance(m, HumanMessage) else 'assistant'}: {m.content[:200]}"
                for m in state.get("messages", [])[-5:-1]
            ]
            prompt = ("Conversation so far:\n" + "\n".join(recent) + "\n\n" if recent else "") + f"LATEST MESSAGE: {text}"
            try:
                out = d.router.invoke("small", [SystemMessage(P.TRIAGE), HumanMessage(prompt)], "triage")
                data = parse_json_object(out.content) or {}
                if data.get("intent") in INTENTS - {"human_request"}:
                    intent = data["intent"]
                if data.get("refund_reason") in {r for r, _ in REASONS} and not reason:
                    reason = data["refund_reason"]
            except (LLMUnavailable, BudgetExceeded):
                pass  # rules already gave an answer
        order_id = find_order_id(text) or state.get("last_order_id")
        if intent == "policy_question" and not find_order_id(text):
            order_id = None  # generic policy questions are not about a remembered order
        return {
            "intent": intent,
            "refund_reason": reason,
            "order_id": order_id,
            "last_order_id": order_id or state.get("last_order_id"),
            "agents_used": add_agent(state, "triage"),
        }

    def route_after_triage(state: TicketState) -> str:
        """[RES-201] TODO - Supervisor routing: return the next node for the triaged intent - escalate, refund_agent, order_agent
        or knowledge_agent. A complaint about a specific order belongs with the order agent.
        """
        intent = state["intent"]
        # TODO: return the right node for each intent
        raise NotImplementedError("RES-201: implement route_after_triage")

    # ---- order agent (ReAct) ------------------------------------------------------
    def order_agent(state: TicketState) -> dict:
        """[RES-201] TODO - ReAct order specialist (Module 7 Class 4): answer order questions from live data with the
        customer-bound tools.

        Steps:
        1. Build a LangGraph ReAct agent on the strong model with the customer's tools and the P.ORDER_AGENT
           prompt, and run it on `question`, limited by s.max_agent_steps.
        2. Count every LLM call against the ticket budget (d.router) and every tool call in the metrics.
        3. Turn tool results into facts for compose: facts["order"], facts["orders"], facts["policy_hits"].
        4. Never crash the ticket: model, budget or other errors go into facts["agent_error"].
        5. Safety net: if an order ID is known but no lookup happened, look it up yourself; if no order can be
           identified, set facts["need_order_id"] and list the customer's orders.
        6. Add the late-delivery coupon as facts["coupon"].
        Return {"facts": ..., "last_order_id": ..., "agents_used": ...}.
        """
        cid, order_id = state["customer_id"], state.get("order_id")
        facts = dict(state.get("facts", {}))
        question = state["message"] + (f"\n(The order being discussed is {order_id}.)" if order_id else "")
        # TODO steps 1-6
        raise NotImplementedError("RES-201: implement order_agent")

    # ---- refund agent (policy engine + human-in-the-loop) --------------------------
    def refund_agent(state: TicketState) -> dict:
        """[RES-202] TODO - Refund specialist with human-in-the-loop (Module 7 Class 2, non-negotiable N2).

        Steps:
        1. No order ID: ask for it (facts["need_order_id"], the customer's orders, status "needs_info").
        2. Create the refund through the toolkit - the policy engine decides, not you - passing the
           conversation thread so a resumed graph cannot create a duplicate.
        3. Not eligible: facts["refund_decision"], so the customer hears why.
        4. Needs approval: pause the graph for a supervisor with LangGraph's interrupt(). The payload has
           "type": "refund_approval" plus refund_id, order_id, amount, status, why, reason and customer_id.
           After the resume, save the supervisor's decision and keep the approval metrics exact.
        5. facts["refund"] describes the FINAL state, including the refund timeline for the payment method.
        6. Add the late-delivery coupon if any, and the single most relevant policy excerpt.
        Return {"facts": ..., "agents_used": ..., "last_order_id": ...}.
        Think: what happens to the code before interrupt() when the graph resumes?
        """
        cid, order_id = state["customer_id"], state.get("order_id")
        facts = dict(state.get("facts", {}))
        # TODO steps 1-6
        raise NotImplementedError("RES-202: implement refund_agent")

    # ---- LCEL chains (Module 7 Class 3): prompt | model | parser -------------------------
    # The "model" step goes through the router, so LCEL chains still get the budget and tier fallback.
    def small_model(purpose: str) -> RunnableLambda:
        return RunnableLambda(lambda prompt_value: d.router.invoke("small", prompt_value.to_messages(), purpose))

    rewrite_chain = RunnableParallel(
        query=ChatPromptTemplate.from_messages([("system", P.REWRITE), ("human", "{question}")])
        | small_model("rewrite")
        | StrOutputParser(),
        question=lambda x: x["question"],
    ) | RunnableLambda(usable_query)
    grade_chain = (
        ChatPromptTemplate.from_messages([("system", P.GRADE), ("human", "QUESTION: {question}\n\nPOLICY EXCERPT:\n{excerpt}")])
        | small_model("grade")
        | StrOutputParser()
    )

    # ---- knowledge agent (agentic RAG + evidence memory) ----------------------------
    def knowledge_agent(state: TicketState) -> dict:
        """[RES-203] TODO - Agentic RAG (Module 7 Class 5) with evidence memory.

        Steps:
        1. Policy questions (use_memory): try d.memory first. On a hit, use the remembered evidence, set
           facts["evidence_recalled"] and skip steps 2-3. Count hits and misses.
        2. Rewrite the question with rewrite_chain, search the policies, and check the best excerpt with
           grade_chain. If the rewritten query finds nothing relevant, retry once with the customer's own words.
        3. facts["policy_hits"] holds up to 2 relevant excerpts; otherwise set facts["no_policy_match"].
        4. Remember relevant evidence for policy questions - evidence, never replies.
        Memory, model or budget problems must never fail the ticket.
        Return {"facts": ..., "agents_used": ...}.
        """
        text = state["message"]
        facts = dict(state.get("facts", {}))
        use_memory = state["intent"] == "policy_question" and d.memory is not None
        # TODO steps 1-4
        raise NotImplementedError("RES-203: implement knowledge_agent")

    # ---- customer assessment + retention crew ---------------------------------------
    def assess_customer(state: TicketState) -> dict:
        facts = dict(state.get("facts", {}))
        facts["profile"] = d.tools.customer_profile(state["customer_id"])
        return {"facts": facts}

    def route_retention(state: TicketState) -> str:
        """[RES-201] TODO - Decide whether the retention crew runs. Return "retention_crew" only when retention is enabled, the
        customer may receive an offer (no profile error, cooldown respected), the intent is a complaint, refund
        or order status, and the customer is at risk (churn probability at or above s.churn_risk_threshold) or
        very unhappy (sentiment). Otherwise return "compose".
        """
        p = state.get("facts", {}).get("profile", {})
        # TODO: the conditions above
        raise NotImplementedError("RES-201: implement route_retention")

    def retention_crew(state: TicketState) -> dict:
        """[RES-204] TODO - Retention crew node.

        Steps:
        1. Get a proposal from the crew (d.crew). If the crew fails for ANY reason, fall back to RuleBasedRetention.
        2. Never trust the proposed number: make it safe with finalise_offer() (non-negotiable N4).
        3. Count the LLM call, store the offer and update the metrics.
        Return {"offer": ..., "agents_used": ...}.
        """
        profile = state["facts"]["profile"]
        case = f"Intent: {state['intent']}. Message: {state['message'][:300]}"
        # TODO steps 1-3
        raise NotImplementedError("RES-204: implement retention_crew")

    # ---- compose + verify ----------------------------------------------------------
    def compose(state: TicketState) -> dict:
        facts = {
            k: v
            for k, v in state.get("facts", {}).items()
            if k not in {"evidence_recalled", "agent_error", "order_agent_summary"}
        }
        if state.get("offer"):
            facts["retention_offer"] = {"discount_pct": state["offer"]["value"], "message": state["offer"]["message"]}
        if facts.get("profile"):
            facts["profile"] = {k: facts["profile"][k] for k in ("first_name", "tier") if k in facts["profile"]}
        if outcome := outcome_summary(state):
            facts = {"OUTCOME (state this faithfully, never contradict it)": outcome, **facts}
        if (facts.get("refund") or {}).get("status") == "rejected":
            # Nothing to rationalise from: a supervisor's rejection is not explained by policy text.
            for key in ("policy_hits", "refund_decision"):
                facts.pop(key, None)
            facts["refund"] = {k: v for k, v in facts["refund"].items() if k != "why"}
        if isinstance(facts.get("policy_hits"), list):  # copy - never mutate state in place
            facts["policy_hits"] = [{**h, "text": h.get("text", "")[:700]} for h in facts["policy_hits"] if isinstance(h, dict)]
        # Routing: answering from a policy table needs exact reading (a 3B model swapped tier
        # percentages in evaluation), so grounded policy answers go to the strong tier.
        grounded_policy = state.get("intent") == "policy_question" and isinstance(facts.get("policy_hits"), list)
        try:
            out = d.router.invoke(
                "strong" if grounded_policy else "small",
                [
                    SystemMessage(P.COMPOSE),
                    HumanMessage(f"FACTS:\n{json.dumps(facts, default=str, indent=1)}\n\nCUSTOMER MESSAGE: {state['message']}"),
                ],
                "compose",
            )
            draft = out.content.strip() or template_reply(state)
        except (LLMUnavailable, BudgetExceeded):
            draft = template_reply(state)
        return {"draft": draft, "agents_used": add_agent(state, "compose")}

    def verify(state: TicketState) -> dict:
        facts = state.get("facts", {})
        cap = facts.get("profile", {}).get("max_discount_pct")
        report = threat_screen.verify_reply(state.get("draft", ""), facts, cap)
        reply = report.reply
        for issue in report.issues:
            M.VERIFY.labels(issue.split(":")[0]).inc()
        if {"unapproved_refund_claimed", "contradicts_approved_refund", "placeholder_text"} & set(
            report.issues
        ) or not reply.strip():
            reply = template_reply(state)  # never let a wrong money promise (or denial) through
        reply, added = enforce_mentions(reply, state)
        for item in added:
            M.VERIFY.labels(f"added_{item}").inc()
        status = state.get("status") or "resolved"
        return {
            "reply": reply,
            "status": status,
            "verification": {"ok": report.ok and not added, "issues": report.issues, "added": added},
            "messages": [AIMessage(reply)],
            "agents_used": add_agent(state, "verify"),
        }

    def escalate(state: TicketState) -> dict:
        M.ESCALATIONS.labels("customer_request").inc()
        reply = (
            "I'm connecting you with a Zyrovo support supervisor now. They'll pick this up within 4 business hours "
            f"- your reference is {state.get('thread_id', '')[:8].upper()}."
        )
        return {
            "status": "escalated",
            "reply": reply,
            "messages": [AIMessage(reply)],
            "agents_used": add_agent(state, "escalate"),
        }

    # ---- wiring ---------------------------------------------------------------------
    nodes = {
        "guard_input": guard_input,
        "triage": triage,
        "order_agent": order_agent,
        "refund_agent": refund_agent,
        "knowledge_agent": knowledge_agent,
        "assess_customer": assess_customer,
        "retention_crew": retention_crew,
        "compose": compose,
        "verify": verify,
        "escalate": escalate,
    }
    g = StateGraph(TicketState)
    for name, fn in nodes.items():
        g.add_node(name, d.tracer.wrap(name, fn) if d.tracer else fn)
    g.add_edge(START, "guard_input")
    g.add_conditional_edges("guard_input", lambda st: END if st.get("status") == "blocked" else "triage", ["triage", END])
    g.add_conditional_edges("triage", route_after_triage, ["order_agent", "refund_agent", "knowledge_agent", "escalate"])
    for specialist in ("order_agent", "refund_agent", "knowledge_agent"):
        g.add_edge(specialist, "assess_customer")
    g.add_conditional_edges("assess_customer", route_retention, ["retention_crew", "compose"])
    g.add_edge("retention_crew", "compose")
    g.add_edge("compose", "verify")
    g.add_edge("verify", END)
    g.add_edge("escalate", END)
    return g.compile(checkpointer=checkpointer)


def _safe_json(content):
    if isinstance(content, (dict, list)):
        return content
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return {"raw": str(content)[:500]}
