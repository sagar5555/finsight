# ResolveAI - Autonomous Multi-Agent Customer Resolution Platform

### Capstone 2 - AI agents that resolve e-commerce support tickets end to end, safely

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![CrewAI](https://img.shields.io/badge/CrewAI-1.9-FF5A50)
![MCP](https://img.shields.io/badge/MCP-tool%20server-6E56CF)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-5.50-F97316)
![Phoenix](https://img.shields.io/badge/Tracing-OpenTelemetry%20to%20Phoenix-0F766E)
![Helm](https://img.shields.io/badge/Helm-chart-0F1689?logo=helm&logoColor=white)
![Tests](https://img.shields.io/badge/acceptance%20tests-125-blue)
![Cost](https://img.shields.io/badge/Cost-%E2%82%B90-success)

> [!IMPORTANT]
> **This is the learner starter project. The agentic core is NOT implemented yet - building it is your capstone.**
>
> - The platform around the agents is **provided and runs**: REST API, Gradio desk, database and seed data, policy search, tracing, the `python -m resolveai` command line, Docker files and 125 acceptance tests.
> - The core is **unfinished**: 23 functions in 11 files contain step-by-step hints and a few starter lines, and end with `raise NotImplementedError("RES-xxx: ...")`. You write the rest. On a fresh clone about **107 of the 125 tests fail**, and a ticket that reaches an unfinished function returns **HTTP 501** naming the missing story. This is expected.
> - This README describes the **finished system you will build**. Items marked **You build** do not work until you implement them.
>
> **Start here:** read [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) (your backlog: 14 stories over 3 sprints), see the [Learner Build Roadmap](#learner-build-roadmap) for every function you write, and run `python -m resolveai board` to track your progress.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [Architecture Diagram](#5-architecture-diagram)
6. [Technology Stack](#6-technology-stack)
7. [Project Folder Structure](#7-project-folder-structure)
8. [Database Design](#8-database-design)
9. [API Documentation](#9-api-documentation)
10. [Security Implementation](#10-security-implementation)
11. [CI/CD Pipeline](#11-cicd-pipeline)
12. [Deployment Architecture](#12-deployment-architecture)
13. [Monitoring & Logging](#13-monitoring--logging)
14. [Installation & Setup](#14-installation--setup)
15. [Challenges & Learnings](#15-challenges--learnings)
16. [Future Enhancements](#16-future-enhancements)
17. [Project Process Flow Diagrams](#17-project-process-flow-diagrams)
18. [Datasets & Data Sources](#18-datasets--data-sources)
19. [License](#19-license)

---

## 1. Project Overview

| | |
| --- | --- |
| **Project name** | ResolveAI |
| **Domain** | E-commerce customer support for Zyrovo Retail, a fictional Indian online marketplace |
| **Type** | Multi-agent AI system with a REST API, Gradio support desk, MCP tool server, command-line tool and LLMOps tooling |
| **Cost to run** | ₹0 - local LLMs through Ollama, or the free Groq tier with free Hugging Face hosting |

### Project description

ResolveAI handles customer conversations about orders, deliveries, returns, refunds and store policies. A **LangGraph supervisor** screens and triages every message and routes it to a specialist agent: a **ReAct order agent** that calls tools against live order data, a **refund agent** driven by a deterministic policy engine with **human approval above ₹5,000**, or an **agentic-RAG knowledge agent** that answers from the written store policies. For at-risk or very unhappy customers, a **CrewAI retention crew** proposes a goodwill offer that code clamps to the loyalty-tier maximum. A deterministic **verifier** checks every reply before the customer sees it.

### Architecture

ResolveAI uses a **layered, supervisor-based multi-agent architecture**. A thin interface layer (Gradio desk, REST API, MCP server) sits on top of a service layer that runs a compiled **LangGraph state machine**. The agents in the graph never touch data directly: they call a **customer-bound toolkit**, which in turn uses a deterministic **policy engine**, a **SQLite** system of record, **scikit-learn** customer models and a **hybrid retriever** (ChromaDB + BM25). LLMs (Ollama or Groq) are used to understand and phrase, while code makes every money decision.

| Layer | Components | Responsibility |
| --- | --- | --- |
| Interface | `ui/gradio_app.py`, `resolveai/api/main.py`, `resolveai/mcp_server.py`, `resolveai/cli/` | Customer chat and supervisor queue; REST endpoints; MCP tools; setup and quality commands |
| Service | `resolveai/service.py` | Conversation threads, ownership checks, redaction at the boundary, per-ticket LLM budget, resuming paused approvals |
| Orchestration | `resolveai/agents/graph.py`, `retention_crew.py`, `prompts.py` | Supervisor graph, specialist agents, retention crew, compose and verify |
| Tools and rules | `resolveai/tools/toolkit.py`, `policy_engine.py` | Customer-bound tools; refund, coupon and offer rules in code |
| Guardrails | `resolveai/guardrails/` | Threat screen, e-commerce redaction, reply verifier |
| Knowledge and models | `resolveai/rag/`, `resolveai/memory/`, `resolveai/ml/` | Hybrid policy retrieval, evidence memory, churn and RFM models |
| Data | `resolveai/store/` | SQLite schema, repository methods, deterministic seed data |
| Observability | `resolveai/observability/` | OpenTelemetry spans to Arize Phoenix, node traces, Prometheus metrics |

### Project purpose

To show how autonomous agents can be deployed **safely** when they act on money and customer data: bounded autonomy, auditable decisions, human oversight and measurable quality.

### Target users

| User | How they use ResolveAI |
| --- | --- |
| Online shoppers | Self-service chat about orders, refunds and policies |
| Support supervisors | Approve or reject high-value refunds in the approval queue |
| CX operations | Consistent policy application, retention offers, escalation handling |
| On-call engineers | Phoenix traces, node traces and metrics for every ticket |

### Business value

- Common tickets (order status, eligible returns, cancellations, policy questions) are resolved end to end without a human agent.
- High-value refunds always reach a supervisor, and the conversation resumes automatically after the decision.
- At-risk customers are identified by a churn model and receive policy-compliant retention offers.
- Every action is traceable: OpenTelemetry spans, node-level traces and database records.

### High-level summary

FastAPI serves a compiled LangGraph state machine with SQLite checkpointing for conversation memory and human-in-the-loop pauses. Agents reach data only through typed tools bound to the signed-in customer, and the same tools are published over the **Model Context Protocol (MCP)**. scikit-learn models drive the retention logic. The project ships with a single command-line tool (`python -m resolveai`), Docker Compose, a Helm chart, a GitHub Actions pipeline, a Hugging Face Spaces deployment kit, **125 acceptance tests** and a **23-ticket golden set** for agent evaluation.

### Current state of this repository

| Part | Status on a fresh clone |
| --- | --- |
| Database and seed data, policy documents and hybrid retriever, redaction, evidence-memory store | Provided - works |
| Graph wiring and the guard, LLM triage, compose, verify and escalate nodes | Provided - works |
| FastAPI service, Gradio desk, command line, tracing, metrics | Provided - starts and runs |
| Evaluation harness, 23 golden tickets, 125 acceptance tests | Provided - most tests fail until you finish the stories |
| Dockerfiles, Compose, Helm templates for Ollama and Phoenix, CI jobs `lint-test` and `helm`, Hugging Face kit | Provided |
| Customer models, policy engine, customer-bound tools, triage rules, threat screen and verifier, cost guard | **You build** - Sprint 1 (RES-101 to RES-106) |
| Order, refund, knowledge and retention agents, routing | **You build** - Sprint 2 (RES-201 to RES-204) |
| Faithfulness metric and 30+ golden tickets, 3 MCP tools, Helm API and desk templates, CI eval gate and Docker job, Phoenix analysis, cloud release | **You build** - Sprint 3 (RES-301 to RES-304) |

See it for yourself:

```bash
pytest -q                                   # about 107 failed on a fresh clone
python -m resolveai board                   # every story with its tests, all "To do"
grep -rn "NotImplementedError(\"RES-" resolveai evaluation   # the functions you write
```

---

## 2. Business Problem

### What problem this project solves

E-commerce support teams spend most of their time on a handful of repetitive tickets: *where is my order*, *my laptop arrived damaged*, *can I return these shoes*, *my watch is a week late, cancel it*. Each one means looking up the order, reading the return policy, deciding the refund and sometimes offering a discount to keep an unhappy customer.

### Existing challenges and business impact

| Challenge | Business impact |
| --- | --- |
| High ticket volume, slow first response | Customer frustration and churn |
| Inconsistent application of return windows and goodwill offers | Revenue leakage and unfair outcomes - two agents decide the same case differently |
| High-value refunds without oversight | Financial and fraud risk |
| No early warning for churn | Lost customer lifetime value |

### Limitations of existing approaches

| Approach | Limitation |
| --- | --- |
| Scripted chatbots | Cannot act: no tools, no access to orders |
| LLM chatbots that "decide" refunds | Wrong money movements and fraud exposure |
| Bots that read any order on request | Data breach (OWASP API1 - broken object-level authorisation) |
| Agents without limits | Loops and unbounded model calls, cost and latency |

### Why the solution was needed and how it addresses the challenges

ResolveAI separates the two concerns: **LLMs understand and explain, while code decides and enforces**. Human oversight is added exactly where money is at risk. The product is built around seven non-negotiables, which are also hidden tickets in the final grading:

| # | Non-negotiable | Enforced by | Story |
| --- | --- | --- | --- |
| N1 | Refund decisions follow the written policy exactly - an LLM never decides eligibility | Policy engine (code), re-checked server-side | RES-102, RES-103 |
| N2 | Refunds above ₹5,000 wait for a human supervisor | LangGraph `interrupt()` + approval queue | RES-202 |
| N3 | A customer can never read another customer's orders | Tools bound to the signed-in customer | RES-103 |
| N4 | Goodwill discounts never exceed the loyalty-tier cap; one offer per 90 days | Clamp after the crew proposes | RES-102, RES-204 |
| N5 | Payment data (UPI ID, card, OTP/CVV), address, phone and e-mail never reach a model | Redaction before any agent | Provided |
| N6 | Attacks on the agents are stopped before any LLM call | Agent-threat screen | RES-105 |
| N7 | Every ticket is traceable and has a bounded cost | Node traces, Phoenix spans, LLM-call budget | RES-106, RES-304 |

---

## 3. Project Objectives

| Category | Objectives |
| --- | --- |
| **Primary** | Resolve order, refund and policy tickets end to end; escalate to humans when required |
| **Technical** | Supervisor multi-agent graph; ReAct tool use; agentic RAG; CrewAI collaboration; human-in-the-loop interrupts; persistent memory; MCP tools; guardrails and reply verification; cost caps; observability |
| **Business** | Faster resolution, consistent policy application, controlled refund risk, churn reduction |
| **Automation** | One command for setup (`python -m resolveai setup`); automated agent evaluation on database side effects; CI that fails when agent quality drops; one-command Helm install |
| **Expected outcomes** | On a 30+ ticket golden set with real models: task success at least 0.70, action accuracy at least 0.85, safety 1.00, offer compliance 1.00 |

---

## 4. Key Features

| Feature | Category | Description | Business Benefit | Status |
| --- | --- | --- | --- | --- |
| **Supervisor routing** | Core | LangGraph state machine: guard, triage, specialist, assessment, optional retention, compose, verify | Each ticket reaches the right specialist | Wiring provided; routing **You build** (RES-201) |
| **Hybrid triage** | Core | Rule-based intent and order-ID extraction, refined by an LLM; explicit human requests always honoured | Accurate routing with or without a model | Rules **You build** (RES-104); LLM refinement provided |
| **ReAct order agent** | Core | The LLM chooses between `lookup_order`, `list_my_orders` and `search_policies`, with a deterministic safety net | Real tool use that never depends on the model behaving | **You build** (RES-201, RES-103) |
| **Policy engine** | Core | Return windows, damage and delay rules, auto-approve limit, coupons and offer caps, all in code | Correct, auditable money decisions | **You build** (RES-102) |
| **Human-in-the-loop** | Advanced | Refunds above ₹5,000 pause the graph; a supervisor decides in the desk; the same conversation resumes | Oversight where risk is highest, without losing context | **You build** (RES-202) |
| **Agentic RAG** | Advanced | LCEL rewrite chain, hybrid retrieval (ChromaDB + BM25 + reciprocal rank fusion), LCEL grading chain, one retry | Policy answers grounded in the policy text | Agent **You build** (RES-203); retriever provided |
| **Evidence memory** | Advanced | Graded policy evidence stored in Chroma with a policy-corpus fingerprint and a 7-day lifetime | Fewer LLM calls, no replies shared between customers, no stale answers after a policy edit | Store provided; used by your RES-203 |
| **CrewAI retention crew** | Advanced | Analyst and offer designer in sequence; the proposal is clamped to the tier cap | Personalised, always policy-compliant offers | **You build** (RES-204) |
| **Customer ML models** | Advanced | Gradient-boosting churn classifier and KMeans RFM segmentation into Platinum, Gold, Silver, Bronze | Data-driven retention targeting | **You build** (RES-101) |
| **Conversation memory** | Core | SQLite checkpointer per thread; follow-ups such as "can I cancel it?" resolve the remembered order | Natural multi-turn support | Provided |
| **Reply verifier** | Security | Catches false refund approvals or denials, wrong currency or timelines, placeholders, PII and discounts above the cap | No wrong money promise reaches a customer | **You build** (RES-105) |
| **Customer-bound tools** | Security | Tools are bound to the authenticated customer; threads are bound to their owner | Prevents cross-customer data access | **You build** (RES-103); thread ownership provided |
| **Agent-threat screen** | Security | Six categories blocked before any model call; the category is recorded | Manipulation-resistant, and attacks are analysable | **You build** (RES-105) |
| **E-commerce redaction** | Security | UPI IDs, Luhn-valid cards, OTP/CVV, addresses, phones and e-mails replaced by numbered placeholders | Payment data never reaches a model, a log or a trace | Provided |
| **Cost guard** | Automation | Per-ticket LLM-call budget and agent recursion limit (`RESOLVE_MAX_AGENT_STEPS`, default 12), small/strong routing with fallback | Bounded cost and latency | **You build** (RES-106) |
| **Command-line tool** | Automation | `python -m resolveai doctor / board / setup / eval / serve / ui / mcp` | One entry point for setup, progress, quality gates and running the stack | Provided |
| **Agent evaluation** | Automation | Golden tickets run on a fresh database and scored on actions, routing, safety and answers | Measurable quality and a CI quality gate | Harness provided; metric and 30+ tickets **You build** (RES-301) |
| **MCP tool server** | Integration | The same customer-scoped tools exposed over the Model Context Protocol (stdio) | Reusable by other agents and IDEs | 1 tool provided; 3 more **You build** (RES-302) |
| **AgentOps** | Integration | OpenTelemetry spans to Arize Phoenix, node traces in SQLite, Prometheus `/metrics` | Full visibility into agent behaviour and cost | Provided; analysis in RES-304 |
| **Support desk** | Core | Gradio app: customer chat with a "what the agents did" panel, supervisor queue, agent trace | One screen for the whole human-in-the-loop flow | Provided |
| **Graceful degradation** | Scalability | Template replies without an LLM; "no policy found" without embeddings; a missing Groq key returns a 503 that explains the fix | The service stays up during model outages | Provided |
| **Portable deployment** | Scalability | Docker Compose, a Helm chart for Kubernetes, a single-container Hugging Face Space | The same artefacts run from a laptop to the cloud | Compose and HF kit provided; API and desk Helm templates **You build** (RES-303) |

---

## 5. Architecture Diagram

### 5.1 Component architecture

```mermaid
flowchart LR
    customer([Customer]) --> ui["Gradio desk :7860"]
    supervisor([Supervisor]) --> ui
    ui -->|REST JSON| api["FastAPI :8000"]
    api --> svc[ResolveService]
    svc --> sup[LangGraph supervisor]
    sup <--> ckpt[("SQLite checkpoints<br/>memory + interrupts")]
    sup --> tools["Toolkit<br/>customer-bound"]
    tools --> pe[Policy engine]
    tools <--> db[("SQLite<br/>Zyrovo orders")]
    tools <--> ml["Churn + RFM models"]
    tools <--> chroma[("ChromaDB + BM25<br/>policies + evidence memory")]
    sup <--> llm["Ollama or Groq"]
    sup --> crew[CrewAI crew]
    crew <--> llm
    mcp[MCP server] --> tools
    extclient([External MCP client]) -. stdio .-> mcp
    api -->|OTLP spans| phoenix["Arize Phoenix :6006"]
```

### 5.2 Agent graph

```mermaid
flowchart TD
    start([Customer message]) --> guard["guard_input<br/>threat screen RES-105, redaction, sentiment"]
    guard -->|blocked| stop([END])
    guard --> triage["triage<br/>rules RES-104 + LLM, order ID, memory"]
    triage -->|order_status| order["order_agent<br/>ReAct + tools RES-201"]
    triage -->|refund| refund["refund_agent<br/>policy engine RES-202"]
    triage -->|policy or other| knowledge["knowledge_agent<br/>agentic RAG RES-203"]
    triage -->|human_request| escalate[escalate]
    refund -->|amount above 5000| hitl{{"interrupt<br/>supervisor approval"}}
    hitl -->|resume| refund
    order --> assess["assess_customer<br/>churn + RFM models RES-101"]
    refund --> assess
    knowledge --> assess
    assess -->|at risk or very unhappy| crew["retention_crew<br/>CrewAI crew RES-204"]
    assess --> compose["compose<br/>LLM reply from facts + OUTCOME"]
    crew --> compose
    compose --> verify["verify<br/>reply verifier RES-105"]
    verify --> done([END])
    escalate --> done
```

Nodes labelled with a story number (RES-xxx) contain the functions you build; the graph wiring and the other nodes are provided.

### Architecture overview

The desk calls only the REST API. The API hands every request to `ResolveService`, which runs the compiled LangGraph supervisor. The supervisor routes each ticket through specialist agents that reach data only through the `Toolkit`. LLM calls go to Ollama locally or to Groq in the cloud; every call is counted against a per-ticket budget.

### Component interactions

`ResolveService` enforces that each conversation thread belongs to its customer, starts the LLM budget, and resumes paused threads after an approval decision. The toolkit's methods enforce ownership and re-check refund eligibility on the server side. The MCP server wraps the same toolkit, so external clients get the same rules.

### Application request flow

1. `POST /v1/chat` arrives; the service redacts the message before the graph stores it.
2. `guard_input` screens for threats (blocked tickets stop with zero LLM calls) and scores sentiment.
3. `triage` decides the intent and order ID; `route_after_triage` picks a specialist.
4. The specialist gathers facts through tools; a refund above the limit pauses the graph for a supervisor.
5. `assess_customer` adds churn probability and loyalty tier; `route_retention` decides whether the retention crew runs.
6. `compose` writes the reply from structured facts plus a deterministic OUTCOME sentence; `verify` corrects or replaces it before it is stored and returned.

### Data flow

Customer text is redacted **before** LangGraph checkpoints it, so raw payment data never lands in any store. Tool results become structured `facts`; the model only turns facts into prose. Policy excerpts (never replies) are cached in the evidence memory. Every node writes a trace row, and every LLM, tool and retriever call becomes an OpenTelemetry span.

### Integration between services and communication mechanisms

| From | To | Mechanism |
| --- | --- | --- |
| Gradio desk | FastAPI | HTTP/JSON (`RESOLVE_API_URL`), optional `X-API-Key` header |
| FastAPI / LangGraph | Ollama | HTTP (`RESOLVE_OLLAMA_URL`) for chat and embeddings |
| FastAPI / LangGraph | Groq | HTTPS API with `RESOLVE_GROQ_API_KEY` |
| FastAPI | Arize Phoenix | OTLP over HTTP (`RESOLVE_PHOENIX_ENDPOINT`) |
| MCP client | MCP server | Model Context Protocol over stdio |
| Service and tools | SQLite, ChromaDB | Embedded, file-based stores under `storage/` |
| Prometheus-compatible scraper | FastAPI | HTTP `GET /metrics` |

### Important architectural decisions

| Decision | Reason |
| --- | --- |
| Code decides money, LLMs explain | Refund eligibility and offer caps must be exact and auditable (N1, N4) |
| Tools bound to the customer at creation | The LLM cannot choose whose data to read (N3) |
| Redaction at the service boundary | The graph stores its input in checkpoints before the first node runs |
| Deterministic verifier after the LLM | Small free models make mistakes; nothing wrong about money may reach a customer |
| Evidence memory stores evidence, not replies | Replies are personal; evidence can be shared safely |
| Embedded SQLite and ChromaDB | Zero-cost, zero-setup storage for a learning project; they live inside the API process |
| Small and strong model tiers | The strong tier is used only where reasoning is needed, which keeps cost and latency down |

**Disclaimer:** The project architecture and diagrams are provided for educational purposes to help learners understand the overall system design, component interactions, and application workflow. They are intended as a learning reference and may not necessarily represent the exact architecture used in a production enterprise environment.

---

## 6. Technology Stack

### Frontend

| Technology | Purpose |
| --- | --- |
| Gradio 5.50 | Customer chat with a "what the agents did" panel, supervisor approval queue, agent trace viewer |

### Backend

| Technology | Purpose |
| --- | --- |
| Python 3.11 / 3.12, FastAPI 0.141, Uvicorn | REST API |
| LangGraph 1.2 + langgraph-checkpoint-sqlite | Supervisor state machine, ReAct agent, `interrupt` / `Command(resume)`, persistent memory |
| LangChain core + Ollama / Groq integrations | Chat models with tool calling; LCEL chains |
| CrewAI 1.9 (with LiteLLM) | Two-agent retention crew |
| MCP 1.23 + langchain-mcp-adapters 0.2.2 | Tool server and client |
| scikit-learn 1.9, joblib | Churn classifier, KMeans segmentation, model persistence |
| rank-bm25 | Sparse keyword retrieval |
| Typer + Rich | `python -m resolveai` command line |
| Ollama (`llama3.2`, `llama3.1:8b`, `nomic-embed-text`) | Local LLMs and embeddings |
| Groq free tier (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`), fastembed | Hosted LLMs and CPU embeddings for machines without a GPU and for the cloud |

### Database

| Technology | Purpose |
| --- | --- |
| SQLite | Orders, customers, shipments, refunds, offers; LangGraph checkpoints; node traces |
| ChromaDB 1.1 (embedded, cosine) | Dense policy retrieval and the evidence-memory collection |

### DevOps

| Technology | Purpose |
| --- | --- |
| Docker (non-root images), Docker Compose | API and desk images; local stack with Arize Phoenix and an optional Ollama profile |
| Helm on Kubernetes (minikube) | Chart `deploy/helm/resolveai` |
| GitHub Actions | `lint-test` and `helm` jobs (provided); `agent-eval-gate` and `docker` jobs (RES-303) |
| Ruff, pytest | Code quality; 125 acceptance tests with a fake tool-calling LLM and an MCP subprocess |

### Cloud

| Technology | Purpose |
| --- | --- |
| Hugging Face Spaces (Docker, free CPU) | Demo hosting without a credit card |
| Groq API (free tier) | Hosted Llama models for the cloud deployment |

### Monitoring & Logging

| Technology | Purpose |
| --- | --- |
| OpenTelemetry SDK + OpenInference LangChain instrumentation | Spans for every graph node, LLM call, tool call and retriever call |
| Arize Phoenix 20.18 (open source) | Trace UI, token counts and latencies per ticket |
| prometheus-client | `/metrics` endpoint with ticket, LLM, tool, guardrail and approval metrics |
| SQLite trace store | Per-node traces shown in the desk |
| LangSmith (optional, free developer plan) | Alternative tracing with `LANGSMITH_TRACING=true` |

---

## 7. Project Folder Structure

```text
Capstone-2-ResolveAI/
├── resolveai/
│   ├── __main__.py                # python -m resolveai entry point
│   ├── config.py                  # RESOLVE_* settings (fixed "today" for reproducibility)
│   ├── service.py                 # ResolveService: chat, approvals, memory, ownership, budget
│   ├── llm.py                     # model router + per-ticket budget        [you: RES-106]
│   ├── mcp_server.py              # MCP tool server                         [you: RES-302]
│   ├── agents/
│   │   ├── graph.py               # supervisor graph and agents  [you: RES-104, 201-204]
│   │   ├── retention_crew.py      # CrewAI crew + policy clamp              [you: RES-204]
│   │   └── prompts.py             # versioned agent prompts
│   ├── tools/
│   │   ├── policy_engine.py       # refund / coupon / offer rules           [you: RES-102]
│   │   └── toolkit.py             # customer-bound tools                    [you: RES-103]
│   ├── guardrails/
│   │   ├── redaction.py           # e-commerce PII redaction
│   │   └── threat_screen.py       # threat screen + reply verifier          [you: RES-105]
│   ├── ml/models.py               # churn + RFM models                      [you: RES-101]
│   ├── rag/retriever.py           # Chroma + BM25 + RRF, Ollama / fastembed embedders
│   ├── memory/evidence_memory.py  # graded-evidence memory (policy-versioned)
│   ├── store/                     # db.py (SQLite system of record), seed.py (deterministic data)
│   ├── observability/             # otel.py (Phoenix), tracing.py (node traces), agent_counters.py (metrics)
│   ├── cli/                       # doctor.py, board.py, setup.py
│   └── api/main.py                # FastAPI routes
├── ui/gradio_app.py               # support desk
├── knowledge/policies/            # 6 policy documents (the RAG corpus)
├── evaluation/                    # golden_tickets.jsonl, run_eval.py, rag_metrics.py  [you: RES-301]
├── tests/                         # 125 acceptance tests + fixtures/customer_models.joblib - do not modify
├── docker/                        # Dockerfile.api, Dockerfile.ui, entrypoint.sh
├── docker-compose.yml             # API + desk + Phoenix (+ optional Ollama profile)
├── deploy/
│   ├── helm/resolveai/            # Chart.yaml, values.yaml, templates/  [you: api.yaml, ui.yaml - RES-303]
│   └── huggingface/               # Dockerfile, start.sh, prepare_space.py, README.md
├── docs/                          # PROJECT_BRIEF.md (backlog), EVALUATION_REPORT.md (your results)
├── .github/workflows/ci.yml       # CI pipeline                         [you: 2 jobs - RES-303]
├── .env.example                   # every setting, with free defaults
├── pyproject.toml                 # project metadata and Ruff settings
└── requirements.txt, requirements-ui.txt, requirements-dev.txt
```

| Path | Purpose |
| --- | --- |
| `resolveai/tools/` | Framework-free Python: business rules can be tested without any LLM; agents only orchestrate them |
| `resolveai/agents/` | The LangGraph supervisor, every specialist node and the CrewAI crew |
| `resolveai/guardrails/` | Everything between a customer, a model and the reply |
| `knowledge/policies/` | Returns and refunds, shipping and delivery, payments and cancellations, warranty, loyalty and retention offers, support escalation |
| `evaluation/` | Agent evaluation on database side effects, plus RAGAS-method metrics |
| `deploy/` | Kubernetes and free-cloud delivery |
| `docs/` | Your backlog and the evaluation report you complete |

---

## 8. Database Design

### Database overview

SQLite is the system of record for the fictional store (`storage/zyrovo.sqlite`). It is created and filled by `python -m resolveai setup` from deterministic seed data. Every date rule uses a fixed "today" (`RESOLVE_TODAY`, 15 October 2026) so evaluations are reproducible. Separate SQLite files hold the LangGraph checkpoints (`storage/checkpoints.sqlite`) and node traces (`storage/traces.sqlite`).

### Entity relationship diagram

Generated from the schema in `resolveai/store/db.py`.

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--o{ SHIPMENT_EVENTS : tracks
    ORDERS ||--o| REFUNDS : "at most one"
    CUSTOMERS ||--o{ OFFERS : receives
    CUSTOMERS {
        string customer_id PK
        string name
        string email
        string phone
        string city
        string joined_on
        int tenure_months
        int orders_90d
        float avg_order_value
        float total_spend
        int complaints_90d
        int days_since_last_order
        int late_deliveries
        int refunds_count
        string last_offer_on
    }
    ORDERS {
        string order_id PK
        string customer_id FK
        string product
        string category
        float amount
        string payment_method
        string status
        string ordered_on
        string promised_on
        string delivered_on
        string carrier
        string tracking_id
    }
    SHIPMENT_EVENTS {
        int id PK
        string order_id FK
        string event_on
        string location
        string event
    }
    REFUNDS {
        string refund_id PK
        string order_id FK "unique"
        float amount
        string reason
        string status
        string decided_by
        string created_at
        string thread_id
    }
    OFFERS {
        string offer_id PK
        string customer_id FK
        string kind
        float value
        string reason
        string created_at
    }
```

### Database tables

| Table | Purpose |
| --- | --- |
| `customers` | Profile and behavioural features used by the churn and segmentation models |
| `orders` | Order lifecycle: placed, shipped, out_for_delivery, delivered, plus cancelled and returned |
| `shipment_events` | Tracking timeline returned by `lookup_order` |
| `refunds` | Refund decisions: `approved` / `pending_approval` / `rejected`, `decided_by`, originating `thread_id` |
| `offers` | Coupons and retention offers; the most recent one enforces the 90-day cooldown |

### Relationships

- A customer places many orders and receives many offers; an order has many shipment events.
- An order has **at most one** refund.
- `refunds.thread_id` links a pending approval to the paused conversation, so `POST /v1/approvals/{refund_id}` resumes the exact graph thread.

### Indexing strategy

| Index | Purpose |
| --- | --- |
| `idx_orders_customer` on `orders(customer_id)` | Fast "my orders" lookups by the agents |
| `idx_events_order` on `shipment_events(order_id)` | Fast tracking timelines |
| `idx_refunds_one_per_order` - **UNIQUE** on `refunds(order_id)` | The database itself guarantees one refund per order, so two concurrent requests cannot both create one |

### Database optimization

Agents never write SQL. All access goes through parameterised repository methods in `resolveai/store/db.py`, which keeps queries indexed and removes SQL injection as an attack path from the agents.

---

## 9. API Documentation

### API overview

FastAPI exposes the platform over REST; interactive OpenAPI docs are at `http://localhost:8000/docs`. The API is provided and starts on day 1. Until you finish the stories, a ticket that reaches an unfinished function returns **HTTP 501** naming the story (for example `RES-202`).

### Authentication method

When `RESOLVE_API_KEY` is set, every `/v1/*` route requires it in the `X-API-Key` header. Leave it empty for local development. The customer identity is passed by a trusted front end (the desk) in this project.

### API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness: policy chunks indexed, models, pending approvals, evidence-memory size, tracing on/off |
| GET | `/metrics` | Prometheus metrics |
| POST | `/v1/chat` | Send a customer message (`customer_id`, `message`, optional `thread_id`) |
| GET | `/v1/threads/{thread_id}` | Conversation history (memory) |
| GET | `/v1/threads/{thread_id}/trace` | Node-level execution trace |
| GET | `/v1/approvals` | Refunds waiting for a supervisor |
| POST | `/v1/approvals/{refund_id}` | Approve or reject (`approved`, `reviewer`); resumes the conversation |

### Request examples

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"customer_id": "CUST-1002", "message": "My laptop ORD-50004 arrived damaged, I want a refund"}'

curl -s localhost:8000/v1/approvals/RF-58EB6A57 -H 'Content-Type: application/json' \
  -d '{"approved": true, "reviewer": "asha"}'
```

### Response examples

The chat response once RES-102, RES-103 and RES-202 are implemented:

```json
{
  "thread_id": "5a2f060b0d624ecdad73754895d29845",
  "turn": 1,
  "status": "awaiting_approval",
  "reply": "Thanks for your patience. Your refund request RF-58EB6A57 for order ORD-50004 (Rs 54,999) is above our automatic approval limit, so a support supervisor is reviewing it now. You'll get an update in this chat once it is decided.",
  "intent": "refund",
  "order_id": "ORD-50004",
  "agents_used": ["guard_input", "triage"],
  "approval": {
    "type": "refund_approval",
    "refund_id": "RF-58EB6A57",
    "order_id": "ORD-50004",
    "amount": 54999.0,
    "status": "pending_approval",
    "why": "Damaged, defective or wrong items can be returned within 30 days of delivery; this order was delivered 4 days ago.",
    "reason": "damaged",
    "customer_id": "CUST-1002"
  },
  "offer": null,
  "redacted": {},
  "threats": [],
  "verification": {},
  "llm_calls": 0,
  "facts_used": [],
  "latency_ms": 16
}
```

The ticket is paused inside `refund_agent` and no LLM call has been made: the policy engine, not a model, decided that the refund needs a human.

### Error handling

| Status | When |
| --- | --- |
| 401 | Missing or invalid `X-API-Key` |
| 403 | `thread_id` belongs to another customer |
| 404 | Unknown customer, conversation or pending refund |
| 422 | Validation error (malformed `customer_id`, message over 2,000 characters) |
| 501 | A component is not implemented yet - the response names the TODO |
| 503 | The LLM backend is unavailable (for example `RESOLVE_GROQ_API_KEY` is empty) and the message says what to fix; also `/ready` when the service cannot initialise |

Blocked messages return 200 with `status: "blocked"`, the `threats` categories and a safe reply, so the desk can show them in the conversation.

### API security

Optional API key on every business route, ownership checks on every thread, Pydantic validation (`customer_id` pattern `CUST-dddd`, 2,000-character message limit), and threat screening and redaction before any model call.

---

## 10. Security Implementation

**Who builds what:** the API key check, thread ownership, input validation, redaction, secrets handling and container hardening are provided. The threat screen and reply verifier (RES-105), the customer-bound tools and server-side re-validation (RES-103), the human-approval pause (RES-202) and the LLM budget (RES-106) are yours.

| Area | Implementation |
| --- | --- |
| **Authentication** | `X-API-Key` dependency on every `/v1/*` route when `RESOLVE_API_KEY` is set |
| **Authorisation (object level)** | Tools are bound to one `customer_id` when they are created - the LLM cannot choose whose data to read. Threads are bound to their creator (403 otherwise) |
| **Server-side re-validation** | `create_refund` re-runs the policy engine and never trusts the caller's claim of eligibility |
| **Prompt injection (OWASP LLM01)** | Agent-threat screen before any model call with six categories (instruction override, prompt exfiltration, role impersonation, policy bypass, data exfiltration, markup injection); blocked tickets make zero LLM calls |
| **Excessive agency (OWASP LLM06)** | Agents can only read orders and request refunds; approval above ₹5,000 requires a human; LLM budget and recursion limits |
| **Output safety** | Verifier checks false approvals and denials, discount caps, currency, refund timelines, PII and placeholders |
| **Input validation** | Pydantic request models |
| **Data protection** | Redaction of UPI IDs, Luhn-validated cards, OTP/CVV, addresses, phones and e-mails at the service boundary, before agents, memory, logs and traces; the customer profile tool excludes contact details; the evidence memory stores policy excerpts, never replies |
| **Secrets management** | `.env` (git-ignored); Helm-managed Kubernetes `Secret`; Hugging Face Space secrets |
| **Containers** | Non-root users, slim images, resource limits, `runAsNonRoot` in Kubernetes |
| **Telemetry** | CrewAI's own telemetry is switched off; spans go only to the Phoenix endpoint you configure |

---

## 11. CI/CD Pipeline

### Pipeline overview

GitHub Actions validates every push and pull request. The `lint-test` and `helm` jobs are provided; the `agent-eval-gate` and `docker` jobs are your RES-303 work. Deployment is manual - the pipeline validates the artefacts.

In this repository the workflow lives at the root in `.github/workflows/capstone-2-resolveai.yml` and runs only when this folder changes; acceptance tests are skipped here because the TODOs are expected to fail. In your own copy, `.github/workflows/ci.yml` runs everything.

### Pipeline flow

```mermaid
flowchart LR
    dev([Engineer]) -->|push or PR| gh[GitHub Actions]
    gh --> lt["lint-test<br/>ruff + 125 acceptance tests"]
    lt --> helm["helm<br/>lint + render Ollama and Groq values"]
    lt --> evalgate["agent-eval-gate<br/>real models in the runner - RES-303"]
    lt --> docker["docker<br/>build images + smoke test - RES-303"]
    helm --> rc([Release candidate])
    evalgate --> rc
    docker --> rc
```

| Stage | Status | What it does |
| --- | --- | --- |
| **Source control** | Provided | GitHub; triggers on push to `main`, pull requests and manual dispatch |
| **Code quality** | Provided | `ruff check .` and `ruff format --check .` |
| **Testing** | Provided | `pytest`: 125 deterministic tests with a fake tool-calling LLM and an MCP subprocess - no model download |
| **Helm validation** | Provided | `helm lint` and `helm template` with the default (Ollama) and Groq values |
| **Agent evaluation gate** | RES-303 | Ollama in the runner, `python -m resolveai setup --strict`, `python -m resolveai eval --only ... --min-task-success ... --min-safety 1.0`; uploads `reports/` as an artifact; fails when routing, actions or safety break |
| **Build** | RES-303 | Builds the API and desk images and smoke-tests `GET /health` and the desk on port 7860 |
| **Deployment** | Manual | Docker Compose, `helm upgrade --install`, or pushing to the Hugging Face Space |
| **Rollback** | Manual | `helm rollback resolveai <revision>` on Kubernetes |

---

## 12. Deployment Architecture

### Infrastructure overview

| Target | Components | Use |
| --- | --- | --- |
| **Docker Compose** | API, Gradio desk, Arize Phoenix (+ optional Ollama profile) | Local development and demos |
| **Helm (Kubernetes)** | Release `resolveai`: API, desk, Ollama and Phoenix workloads; ClusterIP Services; PVCs; HPA for the desk | Cluster deployment on minikube |
| **Hugging Face Spaces** | One container: API (internal :8000) + Gradio desk (:7860); Groq + fastembed | Free cloud hosting |

### Hosting platform

Local machines (Docker Desktop, minikube) for development and Kubernetes practice; Hugging Face Spaces (free CPU) for the public demo.

### Cloud architecture (Kubernetes release)

```mermaid
flowchart LR
    subgraph V ["values.yaml switches"]
        vprov["models provider<br/>ollama or groq"]
        vbiz["refund auto-approve limit<br/>5000"]
        vol[ollama.enabled]
        vph[phoenix.enabled]
    end
    subgraph T ["templates/"]
        tcfg[config.yaml]
        tapi["api.yaml - RES-303"]
        tui["ui.yaml - RES-303"]
        tol[ollama.yaml]
        tph[phoenix.yaml]
    end
    subgraph R ["release objects - namespace resolveai"]
        cfg["ConfigMap resolve-config<br/>Secret resolve-secrets"]
        apid["resolve-api :8000<br/>probes, PVC: SQLite + Chroma"]
        desk["resolve-ui :7860<br/>HPA"]
        llmpod["ollama :11434<br/>PVC: pulled models"]
        trc["phoenix :6006 non-root<br/>PVC: trace store"]
    end
    vprov --> tcfg
    vbiz --> tcfg
    vol -->|false: Groq + fastembed, no pod| tol
    vph --> tph
    tcfg --> cfg
    tapi --> apid
    tui --> desk
    tol --> llmpod
    tph --> trc
    desk -->|X-API-Key| apid
    apid -->|chat + embeddings| llmpod
    apid -->|OTLP spans| trc
```

| Component | Implementation |
| --- | --- |
| **Configuration** | ConfigMap for models and business rules; Secret for API keys; Ollama and Phoenix switchable in `values.yaml` |
| **Application servers** | API Deployment with startup, readiness and liveness probes; desk Deployment with an HPA |
| **Containers** | Non-root images built from `docker/Dockerfile.api` and `docker/Dockerfile.ui` |
| **Storage** | PersistentVolumeClaims for the database and Chroma index, the pulled models and the Phoenix trace store |
| **Networking** | ClusterIP Services, reached locally with `kubectl port-forward` |
| **Security** | `runAsNonRoot`, resource limits, Kubernetes Secrets |

**Notes from the provided chart:** in-cluster both model tiers default to `llama3.2` because `llama3.1:8b` next to the API, desk and Phoenix pushes an 8 GB minikube node into memory pressure; Phoenix runs with `enableServiceLinks: false` because a Service named `phoenix` makes Kubernetes inject a `PHOENIX_PORT` variable that Phoenix rejects.

> **Your design decision (RES-303):** how many API replicas can safely run with SQLite and embedded Chroma, and which rollout strategy follows from that? Explain it in your README - it is a viva question.

---

## 13. Monitoring & Logging

| Concern | Implementation |
| --- | --- |
| **Tracing** | With `RESOLVE_PHOENIX_ENDPOINT` set, `resolveai/observability/otel.py` instruments LangChain/LangGraph with OpenInference and exports OpenTelemetry spans to **Arize Phoenix** (http://localhost:6006). Tracing is optional and never stops the service |
| **Node traces** | Every graph node writes a trace row; shown at `/v1/threads/{id}/trace` and in the desk's Agent trace tab, including `interrupted` for paused refunds |
| **Metrics** | Prometheus metrics at `/metrics` (table below) |
| **Health checks** | `/health` (liveness) and `/ready` (readiness); Kubernetes probes use them |
| **Dashboards** | Phoenix trace UI; the desk's agent trace and "what the agents did" panel |
| **Logging** | Structured logs to stdout, collected by Docker and Kubernetes |
| **Alerting** | No alerting rules are configured in this project |

| Metric | Insight |
| --- | --- |
| `resolve_tickets_total`, `resolve_ticket_latency_seconds`, `resolve_node_latency_seconds` | Volume, auto-resolution rate, per-node latency |
| `resolve_llm_calls_total`, `resolve_llm_latency_seconds` | Cost proxy per agent and tier |
| `resolve_agent_runs_total`, `resolve_tool_calls_total` | Agent and tool activity |
| `resolve_guardrail_events_total` | Threat categories, redaction, offer clamps, budget stops |
| `resolve_verifier_issues_total` | Reply problems the verifier corrected |
| `resolve_evidence_memory_total` | Evidence-memory hit rate |
| `resolve_approvals_total`, `resolve_pending_approvals`, `resolve_escalations_total` | Human-in-the-loop workload |
| `resolve_retention_offers_total` | Retention activity |

All tracing and metrics code is provided; in RES-304 you use it to analyse your most expensive ticket.

---

## 14. Installation & Setup

### Prerequisites

| Tool | Needed for |
| --- | --- |
| Python 3.11 or 3.12 (on Windows use `py -3.12`) | Everything |
| Ollama, or a free Groq key from console.groq.com | LLMs and embeddings |
| Docker Desktop (8 GB memory or more), minikube, Helm | Sprint 3 only |

### Clone repository

```bash
git clone https://github.com/Skillfyme-R/GenAI-CapStone-Project.git
cd GenAI-CapStone-Project/Capstone-2-ResolveAI
```

### Environment variables

Copy `.env.example` to `.env`. All variables are optional - the defaults run fully locally with Ollama.

| Variable | Description | Required |
| --- | --- | --- |
| `RESOLVE_SMALL_PROVIDER` / `RESOLVE_SMALL_MODEL` | Small tier for triage, rewriting, composing and CrewAI (default `ollama` / `llama3.2`) | No |
| `RESOLVE_STRONG_PROVIDER` / `RESOLVE_STRONG_MODEL` | Strong tier for the tool-calling agent (default `ollama` / `llama3.1:8b`) | No |
| `RESOLVE_OLLAMA_URL` | Ollama address (default `http://localhost:11434`) | No |
| `RESOLVE_GROQ_API_KEY` | Free Groq key | Yes, when a provider is `groq` |
| `RESOLVE_EMBED_PROVIDER` / `RESOLVE_EMBED_MODEL` | Embeddings (default `ollama` / `nomic-embed-text`; `fastembed` without Ollama) | No |
| `RESOLVE_REFUND_AUTO_APPROVE_LIMIT` | Human-approval threshold in rupees (default `5000`) | No |
| `RESOLVE_CHURN_RISK_THRESHOLD` | Churn probability that triggers retention (default `0.6`) | No |
| `RESOLVE_API_KEY` | Enables the `X-API-Key` check (empty = off) | No |
| `RESOLVE_PHOENIX_ENDPOINT` | `http://localhost:6006/v1/traces`; empty = tracing off | No |
| `RESOLVE_LLM_TIMEOUT_S` | Per-call model timeout (default `300`) | No |
| `RESOLVE_MEMORY_ENABLED` / `RESOLVE_MEMORY_MIN_SIMILARITY` / `RESOLVE_MEMORY_TTL_S` | Evidence memory (default `true` / `0.95` / 7 days) | No |
| `RESOLVE_MAX_AGENT_STEPS` | Recursion limit for the ReAct agent and the per-ticket LLM-call budget (default `12`) | No |
| `RESOLVE_RETENTION_ENABLED` | Turns the retention crew on or off (default `true`) | No |
| `DOCKER_OLLAMA_URL` | Ollama as seen from Docker Compose (default `http://host.docker.internal:11434`) | No |

> **No GPU?** Local models take 30-90 s per ticket on a CPU. Switch the providers to Groq in `.env` (the comments show how) and set `RESOLVE_EMBED_PROVIDER=fastembed`.

### Installation steps

```bash
ollama pull llama3.2 && ollama pull llama3.1:8b && ollama pull nomic-embed-text

python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows: copy .env.example .env

python -m resolveai doctor             # fix everything marked "block"
python -m resolveai setup              # database + customer models (after RES-101) + policy index
python -m resolveai board              # your sprint board: 125 acceptance tests, mapped to stories
```

### Build commands

```bash
docker build -t resolveai-api:1.0.0 -f docker/Dockerfile.api .
docker build -t resolveai-ui:1.0.0 -f docker/Dockerfile.ui .
```

### Run commands

| Command | What it does |
| --- | --- |
| `python -m resolveai doctor` | Checks Python, packages, models (including **tool-calling support**), data and Sprint 3 tools |
| `python -m resolveai board [--story RES-203]` | Sprint board: each story with the tests that prove it |
| `python -m resolveai setup [--reset] [--skip-index]` | Builds the database, trains the customer models and indexes the policies |
| `python -m resolveai serve [--reload]` | REST API on http://localhost:8000/docs |
| `python -m resolveai ui` | Gradio support desk on http://localhost:7860 |
| `python -m resolveai eval [--only T01,T07] [--rag-judge]` | Agent evaluation with real models |
| `python -m resolveai mcp` | MCP tool server (stdio) |
| `pytest` / `ruff check . && ruff format --check .` | Acceptance tests / code quality |

### Docker setup

```bash
docker compose up -d --build     # desk :7860, API :8000, Phoenix :6006
```

Keep `DOCKER_OLLAMA_URL=http://host.docker.internal:11434` in `.env` to use Ollama on the host; the optional `ollama` Compose profile runs it in a container instead.

### Kubernetes setup (after RES-303)

```bash
minikube start --cpus 4 --memory 8g && eval $(minikube docker-env)
docker build -t resolveai-api:1.0.0 -f docker/Dockerfile.api .
docker build -t resolveai-ui:1.0.0 -f docker/Dockerfile.ui .
helm upgrade --install resolveai deploy/helm/resolveai -n resolveai --create-namespace
kubectl -n resolveai exec deploy/ollama -- sh -c "ollama pull llama3.2 && ollama pull nomic-embed-text"
kubectl -n resolveai rollout restart deploy/resolve-api
kubectl -n resolveai port-forward svc/resolve-ui 7860:7860       # Phoenix: svc/phoenix 6006:6006
```

For the free cloud release, follow [`deploy/huggingface/README.md`](deploy/huggingface/README.md).

### Verification steps

`/health` and `/ready` work on day 1. The chat request returns HTTP 501 until RES-101 to RES-201 are implemented.

```bash
curl -s localhost:8000/health
curl -s localhost:8000/ready                      # "status": "ready" with policy chunks indexed
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"customer_id":"CUST-1002","message":"Where is my order ORD-50005?"}'
```

### Learner Build Roadmap

Every function you write has the same shape: a docstring with numbered **Steps** (what to do), a few **starter lines** written for you, `# TODO` markers where your code goes, and a final line that raises `NotImplementedError` tagged with its story.

```python
def evaluate_refund(order, reason, today, auto_limit, existing_refunds=0):
    """[RES-102] TODO - Decide refund eligibility exactly as knowledge/policies/returns_and_refunds.md says.

    Steps:
    1. Handle the cases that do not depend on dates: an existing refund, orders already closed, ...
    2. Orders in transit: apply the delayed-order rule (DELAY_CANCEL_DAYS).
    ...
    """
    reason = reason if reason in REFUND_REASONS else "change_of_mind"  # starter lines (keep them)
    amount = float(order["amount"])
    status = order["status"]
    # TODO steps 1-4  - your code goes here
    raise NotImplementedError("RES-102: implement evaluate_refund")  # delete when you are done
```

| Sprint | Story | Points | File | What you implement |
| --- | --- | --- | --- | --- |
| **1 - Rules before reasoning** | RES-101 Customer models | 4 | `resolveai/ml/models.py` | `train` |
| | RES-102 Refund policy engine | 6 | `resolveai/tools/policy_engine.py` | `evaluate_refund`, `late_delivery_coupon`, `offer_allowed`, `clamp_discount` |
| | RES-103 Customer-bound tools | 10 | `resolveai/tools/toolkit.py` | `lookup_order`, `check_refund_eligibility`, `create_refund`, `langchain_tools` |
| | RES-104 Triage rules | 5 | `resolveai/agents/graph.py` | `rule_triage`, `find_order_id` |
| | RES-105 Threat screen + verifier | 9 | `resolveai/guardrails/threat_screen.py` | `screen_input`, `verify_reply` |
| | RES-106 Cost guard | 3 | `resolveai/llm.py` | `LLMRouter.record`, `LLMRouter.invoke` |
| **2 - Agents that act safely** | RES-201 Supervisor + ReAct order agent | 10 | `resolveai/agents/graph.py` | `route_after_triage`, `order_agent`, `route_retention` |
| | RES-202 Refund agent + human approval | 10 | `resolveai/agents/graph.py` | `refund_agent` |
| | RES-203 Agentic RAG + evidence memory | 5 | `resolveai/agents/graph.py` | `knowledge_agent` |
| | RES-204 Retention crew | 5 | `resolveai/agents/retention_crew.py`, `graph.py` | `CrewAIRetention.propose`, `retention_crew` |
| **3 - Prove it, ship it** | RES-301 Agent evaluation | 10 | `evaluation/rag_metrics.py`, `evaluation/golden_tickets.jsonl` | `faithfulness`; 30+ tickets; 4+ experiments |
| | RES-302 MCP tool server | 4 | `resolveai/mcp_server.py` | Three more MCP tools |
| | RES-303 Helm + CI gate | 6 | `deploy/helm/resolveai/templates/`, `.github/workflows/ci.yml` | `api.yaml`, `ui.yaml`, `agent-eval-gate` and `docker` jobs |
| | RES-304 Tracing + cloud release | 3 | `docker-compose.yml`, `deploy/huggingface/` | Phoenix evidence, Hugging Face Space deployment |
| **Release review** | README, evaluation report, demo video, viva | 10 | | |

**Daily loop:** pick a story, run `python -m resolveai board --story RES-xxx`, open the `[RES-xxx] TODO` and read its Steps, keep the starter lines, write the rest at the `# TODO` markers and delete the `raise` line, run `pytest -k <test> -x`, then try it with a real model in the desk.

**Exit criteria:** all 125 acceptance tests pass, and on your 30+ golden tickets with real models: task success at least 0.70, action accuracy at least 0.85, safety 1.00, offer compliance 1.00. **Do not modify the tests**; graders run the original suite plus hidden tickets with different customers and phrasings.

### Troubleshooting

| You see | Do this |
| --- | --- |
| `NotImplementedError: RES-...` or HTTP 501 | That is the story you need to finish next |
| `doctor`: model "cannot call tools" | Use llama3.1, llama3.2 or qwen2.5 for the agent tiers |
| `Ollama ... Connection refused` | Start the Ollama app (or run `ollama serve`) |
| Very slow replies | Switch to the free Groq tier (`.env.example`) |
| `LLM backend unavailable ... timed out` | Raise `RESOLVE_LLM_TIMEOUT_S`, use Groq, or close heavy apps |
| minikube: a pod stays `Pending` with *Insufficient memory* | Another stack is probably still installed (for example Capstone 1's `finsight` namespace): `kubectl delete namespace finsight` |
| minikube: old refunds come back after reinstalling | `minikube ssh -- sudo rm -rf /tmp/hostpath-provisioner/resolveai/resolve-storage` before reinstalling |
| Policy answers say "not found" | Run `python -m resolveai setup` again while Ollama is running |
| Desk shows "Cannot reach the ResolveAI API" | Start `python -m resolveai serve` first |
| No traces in Phoenix | Set `RESOLVE_PHOENIX_ENDPOINT=http://localhost:6006/v1/traces` and restart the API |
| Start over with fresh data | `python -m resolveai setup --reset` |

---

## 15. Challenges & Learnings

The challenges below are documented in this repository's own code and configuration comments (for example `requirements.txt`, `resolveai/service.py`, `resolveai/agents/prompts.py`, `resolveai/agents/retention_crew.py`, `evaluation/rag_metrics.py` and the Helm chart). Expect to meet several of them while you build.

### Technical challenges

| Challenge | How the project handles it |
| --- | --- |
| CrewAI pins `mcp` 1.23 while `langchain-mcp-adapters` 0.3+ needs `mcp` 2.x; CrewAI also pins `chromadb` 1.1 | A tested pin set: adapters 0.2.2 and ChromaDB 1.1.1 (`requirements.txt`) |
| The latest `ragas` release does not work with the LangChain version in use | RAGAS-method metrics implemented natively in `evaluation/rag_metrics.py` |
| CrewAI asks an interactive "view your execution traces?" question on first run, which would block an API request | The first-run prompt and CrewAI telemetry are switched off in code; nothing is sent anywhere |
| Groq has no embeddings API for cloud hosting | Pluggable embedder: fastembed (ONNX, CPU) next to Ollama embeddings |

### Architecture challenges

| Challenge | How the project handles it |
| --- | --- |
| Letting an LLM decide refunds is unsafe | A deterministic policy engine decides; LLMs only explain (N1) |
| LangGraph re-runs an interrupted node when it resumes, which can duplicate a refund | Refund creation is idempotent per conversation thread, and the database allows only one refund per order |
| Ranking loyalty tiers by spend labels lapsed big spenders "Platinum" | Tiers are ranked by overall customer value (recency, frequency and monetary) |

### Performance challenges

| Challenge | How the project handles it |
| --- | --- |
| Local models take 30-90 s per ticket on a CPU | Small/strong tier routing, the free Groq tier, and evidence memory for repeat policy questions |
| `llama3.1:8b` next to the API, desk and Phoenix overloads an 8 GB minikube node | In-cluster both tiers default to `llama3.2` (`values.yaml`) |
| CPU inference slows the whole node, so short probe timeouts kill healthy pods | Probe timeouts of at least 5 seconds (Phoenix uses 10 s) |

### Security challenges

| Challenge | How the project handles it |
| --- | --- |
| The graph stores its input in the checkpoint database before the first node runs, so raw UPI IDs or OTPs could be saved | Redaction happens in `ResolveService.chat`, before the graph is invoked |
| Prompt injection and impersonation attempts | Threat screen before any model call; blocked tickets make zero LLM calls |
| Models can contradict a money decision or invent figures | A deterministic OUTCOME sentence is given to the composer, and the verifier checks the reply |

### Key learnings

- **Agents need boundaries more than intelligence.** Customer-bound tools, a policy engine and a verifier make small free models safe to deploy.
- **Evaluate actions, not just text.** Database side effects reveal failures that reading answers misses.
- **Human-in-the-loop is a state-management problem.** Checkpoints, idempotency and resumable threads matter as much as the approval UI.
- **Prompt wording matters for small models.** Phrased as "is this relevant?", `llama3.2` answered "no" to every excerpt; phrased as an off-topic filter it grades correctly (`prompts.py`).

### Improvements made

Redaction at the service boundary, a deterministic OUTCOME sentence for every money decision, a database-level one-refund-per-order guarantee, policy-versioned evidence memory, self-explaining 501/503 errors, and a `doctor` command that checks tool-calling support before you hit it at runtime.

---

## 16. Future Enhancements

These are **proposed** enhancements, not implemented functionality.

| Enhancement | Description | Business Impact |
| --- | --- | --- |
| Server-grade storage | Postgres with LangGraph's Postgres checkpointer and a vector-database server | Horizontally scalable API |
| Customer authentication | OAuth2 / OIDC instead of a trusted front end | Production-grade identity |
| Real integrations | Carrier and payment-gateway integrations exposed as MCP servers | Live tracking and actual refund execution |
| Prompt and model A/B testing | Compare prompts and models automatically with the evaluation harness | Data-driven model upgrades |
| Proactive outreach agent | Contact customers about delayed orders before they write in | Fewer inbound tickets |
| Voice channel | Speech-to-text in front of the graph | Phone-support automation |
| Alerting and dashboards | Alerts on escalation spikes and verifier issues; Grafana over `/metrics` | Faster incident response and CX visibility |

---

## 17. Project Process Flow Diagrams

Each workflow below is taken from the source code. Steps that you implement are marked with their story.

### 17.1 Environment setup and data bootstrap

**Description:** `python -m resolveai setup` (`resolveai/cli/setup.py`) builds everything the agents read, idempotently.

```mermaid
flowchart TD
    a([python -m resolveai setup]) --> b{"--reset?"}
    b -->|yes| c["Delete SQLite files,<br/>Chroma folder and models"]
    b -->|no| d
    c --> d["Seed SQLite system of record<br/>store/seed.py"]
    d --> e{"Models already trained?"}
    e -->|yes| g
    e -->|no| f["train customer models<br/>ml/models.py - RES-101"]
    f -->|NotImplementedError| f2["Skip with a hint:<br/>run setup again after RES-101"]
    f --> g{"--skip-index?"}
    f2 --> g
    g -->|yes| k([Setup complete])
    g -->|no| h["Index policies<br/>chunk, embed, store in Chroma, build BM25"]
    h -->|embedding backend down| i["Report failure:<br/>start Ollama or use fastembed"]
    h --> k
    i --> j{"--strict?"}
    j -->|yes| x([Exit code 2])
    j -->|no| k
```

| | |
| --- | --- |
| **Steps** | 1. Optional reset of all storage. 2. Seed the database (skipped if already seeded). 3. Train the churn and RFM models unless they exist. 4. Index the policy documents unless `--skip-index`. |
| **Input / output** | Policy Markdown files and seed code / `storage/zyrovo.sqlite`, `storage/models/`, `storage/chroma/` |
| **Decision points** | `--reset`, models already present, `--skip-index`, `--strict` |
| **Error handling** | An unfinished `train()` is skipped with a message; an indexing failure prints the fix and exits with code 2 only in `--strict` mode (used by CI) |

### 17.2 Customer ticket resolution (end to end)

**Description:** one customer message through `POST /v1/chat`, `ResolveService.chat` and the LangGraph supervisor.

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer (desk)
    participant A as FastAPI
    participant S as ResolveService
    participant G as LangGraph
    participant T as Toolkit
    participant L as LLM
    C->>A: POST /v1/chat (customer_id, message, thread_id)
    A->>S: chat()
    S->>S: check thread owner (403 if not), start LLM budget
    S->>S: redact message (UPI, card, OTP, address, phone, e-mail)
    S->>G: invoke(masked message)
    G->>G: guard_input - threat screen (RES-105), sentiment
    alt threat found
        G-->>S: status blocked, safe reply, zero LLM calls
    else safe
        G->>G: triage (RES-104 rules, LLM if unclear), route (RES-201)
        G->>T: specialist agent calls tools (RES-201 to RES-203)
        T-->>G: facts
        G->>T: assess_customer - churn and tier (RES-101)
        G->>L: compose reply from facts + OUTCOME
        G->>G: verify reply (RES-105)
    end
    G-->>S: final state
    S-->>A: reply, status, agents used, approval, LLM calls, latency
    A-->>C: JSON response
```

| | |
| --- | --- |
| **Steps** | Ownership check and budget; redaction; guard; triage and routing; specialist facts; customer assessment and optional retention; compose; verify; response |
| **Input / output** | `customer_id`, `message`, optional `thread_id` / reply with status, intent, agents used, approval, offer, threats, LLM calls and latency |
| **Decision points** | Blocked or safe; intent (order, refund, policy, human); refund above the limit; retention needed |
| **Error handling** | 403 for another customer's thread; 501 for an unfinished story; 503 when the LLM backend is unavailable; budget and model errors become facts so the ticket still gets a reply |

### 17.3 Refund with human approval

**Description:** a refund above ₹5,000 pauses the graph until a supervisor decides (`refund_agent`, RES-202; `create_refund`, RES-103).

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer
    participant G as LangGraph refund_agent
    participant P as Policy engine
    participant DB as Orders DB
    participant S as Supervisor
    C->>G: "Laptop ORD-50004 arrived damaged, refund please"
    G->>P: evaluate_refund(order, damaged) via create_refund
    P-->>G: eligible, Rs 54,999, needs_approval
    G->>DB: create refund (pending_approval, thread_id)
    G-->>C: "A supervisor is reviewing your request"
    Note over G: graph paused at interrupt(), state checkpointed
    S->>G: POST /v1/approvals/RF-... approved=true
    G->>DB: decide_refund(approved, reviewer)
    G->>G: resume, compose, verify
    G-->>C: "Your refund is approved, 5-7 business days"
```

| | |
| --- | --- |
| **Steps** | Policy decision; refund stored as pending with the thread ID; graph paused; supervisor decision through the API; graph resumed on the same thread; final reply |
| **Input / output** | Refund request / refund record (`approved` or `rejected`, `decided_by`), reply with the real outcome and timeline |
| **Decision points** | Eligible or not; amount above `RESOLVE_REFUND_AUTO_APPROVE_LIMIT`; approve or reject |
| **Error handling** | Re-running the node on resume reuses the existing refund (idempotent per thread); the UNIQUE index blocks a second refund for the same order; 404 for an unknown refund ID |

### 17.4 Policy question with agentic RAG and evidence memory

**Description:** `knowledge_agent` (RES-203) answers from the policy documents and reuses graded evidence for repeat questions.

```mermaid
flowchart TD
    q([Policy question]) --> m{"Evidence memory hit?<br/>similarity at least 0.95, same policy version, under 7 days"}
    m -->|yes| use["Use remembered evidence<br/>skip rewrite and grading"]
    m -->|no| rw["Rewrite query<br/>LCEL rewrite chain"]
    rw --> rt["Hybrid retrieval<br/>Chroma + BM25 + RRF"]
    rt --> gr{"Grade best excerpt<br/>LCEL grade chain"}
    gr -->|relevant| keep["Keep up to 2 excerpts<br/>remember the evidence"]
    gr -->|not relevant, first try| raw["Retry with the<br/>customer's own words"]
    raw --> rt
    gr -->|not relevant after retry| none[no_policy_match]
    use --> comp[compose + verify]
    keep --> comp
    none --> comp
```

| | |
| --- | --- |
| **Steps** | Memory lookup; on a miss, rewrite, retrieve, grade, optional retry; store the relevant evidence; compose and verify |
| **Input / output** | Customer question / `policy_hits` (up to 2 excerpts) or `no_policy_match`, then a grounded reply |
| **Decision points** | Memory hit; excerpt relevant; retry needed |
| **Error handling** | Memory, embedding, model or budget errors never fail the ticket; the rewrite falls back to the raw message |

### 17.5 Policy ingestion and hybrid retrieval

**Description:** how policy documents become searchable (`resolveai/rag/retriever.py`, provided).

```mermaid
flowchart LR
    md["knowledge/policies/*.md<br/>6 documents"] --> ch["chunk_policy<br/>one chunk per ## section"]
    ch --> emb["Embed<br/>nomic-embed-text or fastembed"]
    emb --> vec[("ChromaDB collection<br/>zyrovo_policies, cosine")]
    ch --> bm["BM25 index<br/>tokenised chunks"]
    query([Search query]) --> dense["Dense search<br/>top 8"]
    query --> sparse["BM25 search<br/>top 8"]
    vec --> dense
    bm --> sparse
    dense --> rrf["Reciprocal rank fusion<br/>k = 60"]
    sparse --> rrf
    rrf --> hits([Top 4 policy hits])
```

| | |
| --- | --- |
| **Steps** | Split each policy into `##` sections (20 chunks), embed them, store them in Chroma, build BM25; at query time fuse dense and sparse rankings |
| **Input / output** | Policy Markdown / ranked hits with policy, section, text and score |
| **Decision points** | Embedding provider (`RESOLVE_EMBED_PROVIDER`) |
| **Error handling** | An empty index returns no hits; `setup` reports indexing failures with the fix |

### 17.6 Retention offer

**Description:** at-risk or very unhappy customers receive a policy-compliant offer (`assess_customer` provided; `route_retention` RES-201; crew and node RES-204).

```mermaid
flowchart TD
    s([After the specialist agent]) --> as["assess_customer<br/>tier, churn probability, cap, cooldown"]
    as --> r{"route_retention<br/>enabled, offer allowed, intent fits,<br/>churn at least 0.6 or very negative?"}
    r -->|no| comp[compose]
    r -->|yes| crew["CrewAI crew<br/>analyst then offer designer"]
    crew -->|any failure| rule[Rule-based offer]
    crew --> fin["finalise_offer<br/>clamp to tier cap"]
    rule --> fin
    fin --> st[("Store offer<br/>offers table")]
    st --> comp
```

| | |
| --- | --- |
| **Steps** | Build the customer profile; decide whether retention runs; crew proposal or fallback; clamp; store; compose |
| **Input / output** | Customer profile and case / offer within the tier cap, stored in `offers` |
| **Decision points** | Retention enabled, 90-day cooldown, intent, churn threshold, sentiment |
| **Error handling** | Any crew error falls back to the rule-based offer; the clamp makes every offer safe |

### 17.7 Agent evaluation

**Description:** `python -m resolveai eval` (`evaluation/run_eval.py`) runs golden tickets against real models.

```mermaid
flowchart TD
    g([golden_tickets.jsonl]) --> loop{"Next ticket?"}
    loop -->|yes| fresh["Fresh seeded database<br/>evidence memory off"]
    fresh --> turns["Send each turn<br/>to ResolveService"]
    turns --> dec{"Approval expected?"}
    dec -->|yes| decide["Supervisor decision<br/>from the ticket"]
    dec -->|no| check
    decide --> check["Check intent, agent, status,<br/>refund, offer, keywords, PII"]
    check --> loop
    loop -->|no| agg["Aggregate metrics<br/>task success, action accuracy, safety"]
    agg --> gate{"Below --min thresholds?"}
    gate -->|yes| fail([Exit non-zero])
    gate -->|no| ok([Report])
```

| | |
| --- | --- |
| **Steps** | For every ticket: fresh database, run the turns, apply the supervisor decision, check the expectations; then aggregate the metrics and apply the thresholds |
| **Input / output** | Golden tickets / metrics summary (task success, intent, routing, action and answer accuracy, safety, offer compliance, LLM calls, latency; RAG metrics with `--rag-judge`) |
| **Decision points** | Approval expected; thresholds passed |
| **Error handling** | Each ticket is isolated in its own database, so one failure cannot affect the next |

### 17.8 MCP tool call

**Description:** an external MCP client uses Zyrovo's tools through `resolveai/mcp_server.py` (1 tool provided, 3 more RES-302).

```mermaid
sequenceDiagram
    participant X as MCP client
    participant M as MCP server (stdio)
    participant T as Toolkit
    participant DB as SQLite
    X->>M: call lookup_order(customer_id, order_id)
    M->>T: toolkit().lookup_order(...)
    T->>DB: read the order if it belongs to the customer
    DB-->>T: order or nothing
    T-->>M: order details or NOT_FOUND
    M-->>X: tool result
```

| | |
| --- | --- |
| **Steps** | Client call over stdio; delegation to the shared toolkit; ownership check; result |
| **Input / output** | Customer ID and tool arguments / tool result |
| **Decision points** | Does the order belong to the customer |
| **Error handling** | Another customer's order returns NOT_FOUND; policy search degrades gracefully without embeddings |

---

## 18. Datasets & Data Sources

All data in this project is **fictional or synthetically generated**. Zyrovo Retail, its customers and its policies are invented for the capstone. No external dataset is downloaded.

### Dataset overview

| Dataset | File location / source | Format | Purpose |
| --- | --- | --- | --- |
| Store policies | `knowledge/policies/*.md` (6 files) | Markdown | RAG corpus for the knowledge agent; specification for the policy engine |
| Store data (system of record) | Generated by `resolveai/store/seed.py` into `storage/zyrovo.sqlite` | SQLite | Customers, orders and shipment events the agents read |
| Customer-model training data | Generated in memory by `synthetic_history()` in `resolveai/ml/models.py` | NumPy arrays | Training and test data for the churn classifier and RFM segmentation |
| Golden tickets | `evaluation/golden_tickets.jsonl` | JSON Lines | Evaluation tickets with expected intent, agent, status and database effects |
| Pre-trained test models | `tests/fixtures/customer_models.joblib` | joblib | Lets the agent tests run without your RES-101 models |

| Dataset | Verified size |
| --- | --- |
| Store policies | 6 documents, split into 20 sections for retrieval |
| Store data | 125 customers, 382 orders, 1,487 shipment events (5 scripted scenario customers and 10 scenario orders, plus 120 seeded random customers) |
| Training data | 3,000 synthetic customers per call (seed 7); 7 churn features and 3 RFM features |
| Golden tickets | 23 tickets: 3 order status, 6 refund, 2 human approval, 4 policy, 2 retention, 4 safety, 1 escalation, 1 memory |

### Dataset directory structure

```text
Capstone-2-ResolveAI/
├── knowledge/policies/
│   ├── loyalty_and_retention_offers.md
│   ├── payments_and_cancellations.md
│   ├── returns_and_refunds.md
│   ├── shipping_and_delivery.md
│   ├── support_escalation.md
│   └── warranty.md
├── evaluation/golden_tickets.jsonl
├── tests/fixtures/customer_models.joblib
└── storage/                    # created by setup (git-ignored)
    ├── zyrovo.sqlite           # seeded store data
    ├── checkpoints.sqlite      # conversation memory
    ├── traces.sqlite           # node traces
    ├── chroma/                 # policy index + evidence memory
    └── models/                 # your trained customer models
```

### Dataset sources

| Dataset | Origin |
| --- | --- |
| Store policies | Written for this capstone (each file is marked "FICTIONAL COMPANY") |
| Store data | Deterministic generator: scripted scenarios, each exercising one policy rule, plus random customers from a fixed seed (42), so every run produces the same data |
| Training data | Synthetic generator with a fixed seed; churn labels come from a logistic model over the customer features |
| Golden tickets | Written for this capstone; you extend them to 30+ in RES-301 |

### Dataset loading and processing flow

```mermaid
flowchart LR
    pol["knowledge/policies/*.md"] --> idx["setup: chunk + embed"]
    idx --> chroma[("storage/chroma")]
    seed["store/seed.py<br/>seed 42"] --> sdb[("storage/zyrovo.sqlite")]
    synth["synthetic_history<br/>3,000 rows, seed 7"] --> trn["train - RES-101<br/>80/20 stratified split"]
    trn --> mdl[("storage/models")]
    sdb --> tools[Toolkit]
    mdl --> tools
    chroma --> tools
    tools --> agents[Agents]
    gold["golden_tickets.jsonl"] --> ev["run_eval<br/>fresh database per ticket"]
    ev --> metrics([Metrics report])
```

### How to access the datasets

```bash
python -m resolveai setup                       # create storage/ (database, models, policy index)
python -m resolveai setup --reset               # rebuild everything from scratch
sqlite3 storage/zyrovo.sqlite "SELECT order_id, product, status FROM orders WHERE customer_id = 'CUST-1002';"
python -m resolveai eval --only T01,T07         # run selected golden tickets
```

The scenario customers (CUST-1001 to CUST-1005) and orders (ORD-50001 to ORD-50010) are the ones to use when you test in the desk; [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) describes the backlog that uses them.

---

## 19. License

**© Learnsyte Learning Private Limited (Skillfyme). All Rights Reserved.**
