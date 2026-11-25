# FinSight AI - Compliance-Aware Financial Research Copilot

### Capstone 1 - A cited, guardrailed RAG copilot for bank research, credit and compliance teams

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.143-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.66-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6F00)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Groq-000000)
![LangChain](https://img.shields.io/badge/LangChain-1.4%20experiment-1C3C3C)
![Monitoring](https://img.shields.io/badge/Monitoring-Prometheus%20%2B%20Grafana-E6522C)
![Kubernetes](https://img.shields.io/badge/Kubernetes-minikube-326CE5?logo=kubernetes&logoColor=white)
![Tests](https://img.shields.io/badge/acceptance%20tests-92-blue)
![Cost](https://img.shields.io/badge/Cost-%E2%82%B90-success)

> [!IMPORTANT]
> **This is the learner project. The GenAI core is NOT implemented yet - building it is your capstone.**
>
> - The platform around the core is **provided and runs**: REST API, Streamlit UI, Ollama and Groq clients, document loaders, metric definitions, the evaluation harness, helper scripts (`doctor`, `progress`, `ingest`), Docker files and 92 acceptance tests.
> - The core is **unfinished**: 54 functions in 13 files contain a `"""[W1] TODO ..."""` docstring, most also a few starter lines and numbered `# TODO` steps, and end with `raise NotImplementedError(...)` naming the task (for example `"W1: implement _sections"`). You write the rest. On a fresh clone **89 of the 92 tests fail**, and an API request that reaches an unfinished function returns **HTTP 501** naming the missing TODO. This is expected.
> - This README describes the **finished system you will build**. Status labels: **Provided** = works now, **You build** = does not work until you implement it, **Future** = proposed enhancement only.
>
> **Start here:** read [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) (scenario, weekly milestones, rubric), see the [Build Roadmap](#15-build-roadmap-your-tasks) for every function you write, and run `python -m scripts.progress` to track your progress.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [Architecture Diagram](#5-architecture-diagram)
6. [Technology Stack](#6-technology-stack)
7. [Project Folder Structure](#7-project-folder-structure)
8. [Data Storage Design](#8-data-storage-design)
9. [API Documentation](#9-api-documentation)
10. [Security Implementation](#10-security-implementation)
11. [CI/CD Pipeline](#11-cicd-pipeline)
12. [Deployment Architecture](#12-deployment-architecture)
13. [Monitoring & Logging](#13-monitoring--logging)
14. [Installation & Setup](#14-installation--setup)
15. [Build Roadmap: Your Tasks](#15-build-roadmap-your-tasks)
16. [Challenges & Learnings](#16-challenges--learnings)
17. [Future Enhancements](#17-future-enhancements)
18. [Project Process Flow Diagrams](#18-project-process-flow-diagrams)
19. [Datasets & Data Sources](#19-datasets--data-sources)
20. [License](#20-license)

---

## 1. Project Overview

| | |
| --- | --- |
| **Project Name** | FinSight AI (`finsight-ai`, version 1.0.0) |
| **Domain** | Banking, Financial Services & Insurance (BFSI) |
| **Type** | Retrieval-Augmented Generation (RAG) platform with guardrails and LLMOps |
| **Target Users** | Research analysts, credit officers and compliance teams of a regulated bank |
| **Delivery** | Individual capstone, 3 weeks, after Module 6 (LLM Application Development) |
| **Running cost** | ₹0. Every model, database and tool is free and open source |

### Project Description
FinSight AI answers natural-language questions about annual reports, quarterly results, investor presentations and regulatory circulars. Every answer is generated **only from the uploaded documents** and cites the exact **document, page and section**. Before any text reaches a language model, the system blocks prompt-injection attempts and masks customer PII. Simple questions go to a small, cheap model, analytical questions to a stronger one, and repeated questions are answered from a semantic cache.

### Architecture
FinSight AI is a **modular, layered Python application** with a REST API in front of a single orchestration engine:

| Layer | Component | Responsibility | Status |
| --- | --- | --- | --- |
| Presentation | Streamlit UI (`ui/streamlit_app.py`) | Upload documents, chat, view citations, text analytics | Provided |
| API | FastAPI (`finsight/api/main.py`) | REST endpoints, API-key check, error mapping, metrics middleware, background auto-ingest | Provided |
| Orchestration | RAG engine (`finsight/rag/engine.py`) | Ingestion, retrieval, guardrails, memory, cache, routing, generation, grounding | You build |
| Retrieval | Vector store + hybrid search (`finsight/retrieval/`) | ChromaDB dense search, BM25 keyword search, Reciprocal Rank Fusion, re-ranking | You build |
| Safety | Guardrails (`finsight/guardrails/`) | PII masking, injection and advice detection, citation validation | You build |
| Cost | Semantic cache, model router (`finsight/cache/`, `finsight/llm/router.py`) | Reuse answers; small vs. strong model with fallback | You build |
| Models | LLM and embedding clients (`finsight/llm/providers.py`) | Ollama and Groq chat clients, Ollama embeddings | Provided |
| Ingestion | Loaders + chunker (`finsight/ingestion/`) | PDF/Markdown/text loading provided; structure-aware chunking you build | Partly provided |
| Observability | Prometheus metrics (`finsight/observability/metrics.py`) | Request, latency, token, routing, cache and guardrail metrics | Provided |

### Project Purpose
To give learners an end-to-end, production-style GenAI engineering project in a regulated domain, covering RAG, guardrails, cost optimisation, evaluation, containerisation, Kubernetes, CI/CD and observability, using only free tools.

### Business Value
Analysts spend around 30 minutes searching PDFs for a single figure, such as *"How did the Gross NPA of this lender move over the last five quarters?"*. Once built, FinSight AI answers in seconds, with an audit trail back to the source page and controls that a compliance team requires.

### High-Level Summary
Documents are loaded, split into section-aware chunks, embedded and indexed in ChromaDB and a BM25 keyword index. A question passes through input guardrails, follow-up rewriting, the semantic cache, hybrid retrieval, the model router, grounded generation and output guardrails, and returns an answer with citations, routing reasons, token usage and latency. Quality is measured on a golden question set and enforced in CI.

---

## 2. Business Problem

### What problem this project solves
Banks read hundreds of pages of disclosures and circulars every day. Finding a figure, comparing it across periods or confirming a regulatory requirement is slow, manual and error-prone.

### Existing challenges and limitations of current approaches

| Challenge | Limitation of existing approaches | Business impact |
| --- | --- | --- |
| Information is spread across long PDFs | Manual search and keyword search miss context | Hours spent on look-ups instead of analysis |
| Generic chatbots hallucinate numbers | No grounding, no citations | Unverifiable answers are a **compliance and reputational risk** |
| Questions and documents can contain customer PII | Text is sent to an LLM unfiltered | Possible breach of **DPDP Act** obligations |
| LLMs follow malicious instructions | No prompt-injection defence | Manipulated or leaked output |
| Users ask for investment advice | Chatbots answer anyway | Regulatory exposure |
| One large model for every question | No routing, no caching | Cost and latency grow with usage |

### How this implementation addresses them
Grounded generation with mandatory `[n]` citations and a fixed refusal sentence; PII masking **before** embedding or any LLM call; pattern-based injection blocking; an investment-advice disclaimer; an explainable small/strong router with fallback; a semantic cache; and an evaluation harness that can fail the CI pipeline when quality drops.

---

## 3. Project Objectives

| Category | Objectives |
| --- | --- |
| **Primary** | Answer financial questions accurately, with verifiable citations to document, page and section |
| **Technical** | Hybrid retrieval (dense + BM25 + RRF), optional cross-encoder re-ranking, versioned prompts, conversation memory, automated evaluation, containerised deployment, Prometheus metrics |
| **Business** | Shorter research time, lower compliance risk, near-zero inference cost through routing and caching |
| **Automation** | Background auto-ingest at API start-up, an evaluation quality gate in CI, Docker smoke tests, auto-provisioned Grafana |
| **Expected outcomes** | 92/92 acceptance tests, retrieval hit-rate@5 ≥ 0.90, answer accuracy ≥ 0.70, 100% of injections blocked, 100% of out-of-scope questions refused, a running Kubernetes deployment and an LLMOps dashboard |

---

## 4. Key Features

| Feature | Description | Business Benefit | Status |
| --- | --- | --- | --- |
| **Document loading** | PDF (text + tables via pdfplumber), Markdown and text; page markers; scanned PDFs rejected with an OCR hint | Works with real disclosures | Provided |
| **Structure-aware chunking** | Recursive splitting with overlap, markdown section paths, tables kept whole, citation metadata | Context keeps its meaning and its source | You build |
| **Hybrid retrieval** | ChromaDB cosine search + BM25 keyword search fused with Reciprocal Rank Fusion (k = 60) | Finds both meaning and exact jargon (GNPA, CRAR) | You build |
| **Re-ranking** | Optional cross-encoder `ms-marco-MiniLM-L-6-v2` (model loading provided, scoring you build) | Higher precision in the final 5 chunks | Partly provided |
| **Grounded answers** | Answers only from numbered sources, `[n]` citations, exact refusal sentence | Auditable answers, no invented numbers | You build |
| **Self-correction** | Invalid citations trigger one retry on the strong model; unverified answers are flagged | Fewer ungrounded answers reach users | You build |
| **Conversation memory** | Follow-ups ("and in Q1?") rewritten into standalone questions | Natural multi-turn research | You build |
| **PII masking** | PAN, Aadhaar, card (Luhn-checked), IFSC, phone, account, email | DPDP-aligned data protection | You build |
| **Injection blocking** | Pattern-based detection; the API returns HTTP 422 | Protects system behaviour | You build |
| **Advice disclaimer** | Investment-advice questions get a regulatory disclaimer | Regulatory compliance | You build |
| **Semantic cache** | SQLite + NumPy, cosine ≥ 0.95, 24 h TTL, scoped by document filter | Repeated questions cost nothing | You build |
| **Model router** | Rule-based complexity score with human-readable reasons and fallback | Lower cost and latency | You build |
| **Financial analytics** | Sentiment (FinBERT or lexicon) provided; financial NER regexes + optional spaCy you build | Structured insight from text | Partly provided |
| **Evaluation harness** | Hit-rate, MRR, accuracy, citation, refusal and guardrail rates, ROUGE-L, relevancy, optional LLM-as-judge; `--min-*` gates | Measurable, regression-tested quality | Harness provided, metrics you build |
| **API-key authentication** | Optional `X-API-Key` header on all `/v1/*` endpoints | Controlled access | Provided |
| **Observability** | Prometheus counters, histograms and a gauge at `/metrics`; Grafana provisioning | LLMOps visibility | Metrics provided, dashboard you build |
| **Containers & Kubernetes** | Multi-stage non-root images, Compose stack and Ollama on minikube provided; API/UI manifests + HPA you build | Repeatable deployment | Partly provided |
| **LoRA fine-tuning (bonus)** | Qwen2.5-0.5B on free Colab, served through Ollama | Cheaper domain-tuned small tier | You build (bonus) |

---

## 5. Architecture Diagram

### System architecture

```mermaid
flowchart LR
    User(["Analyst"]) --> UI["Streamlit UI :8501"]
    UI -->|"REST + optional X-API-Key"| API["FastAPI :8000"]

    subgraph ENGINE["FinSightEngine - finsight/rag/engine.py"]
        direction TB
        G1["Input guardrails<br/>injection check + PII mask"]
        MEM["Follow-up rewriting"]
        CACHE["Semantic cache"]
        RET["Hybrid retrieval<br/>dense + BM25 + RRF"]
        RR["Re-ranker"]
        ROUTE["Model router"]
        GEN["Grounded generation"]
        G2["Output guardrails<br/>citations, PII, disclaimer"]
        G1 --> MEM --> CACHE --> RET --> RR --> ROUTE --> GEN --> G2
    end

    API --> ENGINE
    RET <--> CHROMA[("ChromaDB<br/>storage/chroma")]
    RET <--> BM25[("BM25 index<br/>in memory")]
    CACHE <--> SQLITE[("SQLite<br/>storage/semantic_cache.sqlite")]
    ROUTE --> OLLAMA["Ollama<br/>llama3.2 / llama3.1:8b"]
    ROUTE -.->|optional| GROQ["Groq free tier"]
    RET --> EMB["nomic-embed-text<br/>via Ollama"]
    API -->|"/metrics"| PROM["Prometheus"] --> GRAF["Grafana"]
```

### Architecture overview and component responsibilities
- **Streamlit UI** calls the API only (`FINSIGHT_API_URL`). It uploads files, lists documents, sends questions with chat history, document filters, cache and tier options, shows citations, and calls the analytics endpoints.
- **FastAPI** validates input with Pydantic, enforces the optional API key, maps engine errors to HTTP codes (422 guardrail, 501 unfinished TODO, 503 model unavailable), counts requests per endpoint and runs auto-ingest in a background thread.
- **FinSightEngine** is the single orchestration point. It receives every component through its constructor (dependency injection), which is how the tests replace models with deterministic fakes.
- **ChromaDB** is the source of truth for vectors, text and metadata; the **BM25 index** is rebuilt from Chroma in memory, so both indexes stay consistent without extra infrastructure.
- **Model clients** speak to Ollama's `/api/chat` and `/api/embed` endpoints or to Groq's OpenAI-compatible API over HTTP (httpx). Embeddings get nomic's `search_query:` / `search_document:` task prefixes.

### Request flow and data flow
1. **Ingestion:** file → loader (pages, tables) → chunker → embeddings → ChromaDB upsert → BM25 rebuild → cache cleared.
2. **Query:** question → guardrails → rewrite → embedding → cache lookup → hybrid retrieval → re-rank → routing → generation → citation validation (retry once) → output guardrails → cache store → JSON response.
3. **Observability:** every request, LLM call, cache lookup, routing decision and guardrail event updates a Prometheus metric.

### Important architectural decisions
| Decision | Reason |
| --- | --- |
| Embedded ChromaDB + in-memory BM25 | Zero extra servers; one process owns the index (ingest through the API while it runs) |
| Reciprocal Rank Fusion | Dense and BM25 scores are on different scales; RRF combines ranks, so no normalisation is needed |
| Rule-based router | Explainable, free to compute, testable |
| Constructor dependency injection | Fast, deterministic tests with fake models; no GPU or model download in CI |
| Background auto-ingest | `/health` answers immediately, so Kubernetes liveness probes do not kill the pod during indexing |

> **Disclaimer:** The project architecture and diagrams are provided for educational purposes to help learners understand the overall system design, component interactions, and application workflow. They are intended as a learning reference and may not necessarily represent the exact architecture used in a production enterprise environment.
>
> The diagrams show the **target architecture** defined by the provided code, the TODO docstrings and the acceptance tests. Components marked **You build** in this README become functional only after you implement them.

---

## 6. Technology Stack

### Frontend
| Technology | Purpose |
| --- | --- |
| Streamlit 1.66 | Analyst UI: upload, document filter, chat with citations, model/cache options, text analytics |

### Backend
| Technology | Purpose |
| --- | --- |
| Python 3.12 | Core language (`requires-python >=3.11,<3.13`) |
| FastAPI 0.143 + Uvicorn 0.54 | REST API with OpenAPI docs at `/docs` |
| Pydantic 2.14 / pydantic-settings 2.16 | Request validation; `FINSIGHT_`-prefixed configuration |
| httpx 0.28 | HTTP clients for Ollama and Groq |
| pypdf 6.20, pdfplumber 0.11 | PDF text and table extraction |
| rank-bm25 0.2 | BM25 keyword retrieval |
| NumPy | Vector maths for the semantic cache and metrics |
| Ollama models `llama3.2`, `llama3.1:8b`, `nomic-embed-text` | Small tier, strong tier, embeddings |
| Groq API (optional) | Hosted strong tier, e.g. `llama-3.3-70b-versatile` |
| sentence-transformers, transformers, spaCy (optional, `requirements-ml.txt`) | Cross-encoder re-ranker, FinBERT sentiment, spaCy NER |
| LangChain 1.4 (`requirements-experiments.txt`) | Framework comparison experiment (`EnsembleRetriever`, LCEL) |
| PEFT, Transformers, Datasets (bonus, Colab) | LoRA fine-tuning |

### Database
| Technology | Purpose |
| --- | --- |
| ChromaDB 1.5 (embedded, persistent) | Chunk vectors, text and metadata, cosine distance |
| SQLite (Python standard library) | Semantic cache storage |
| Local filesystem | `storage/` (index and cache), `data/uploads/` (uploaded files) |

### DevOps
| Technology | Purpose |
| --- | --- |
| Docker (multi-stage, non-root UID 10001) | API and UI images |
| Docker Compose | Local stack: API, UI, Prometheus, Grafana, optional Ollama profile |
| Kubernetes (minikube or kind) | Namespace, ConfigMap, Secret, PVCs, Deployments, Services, HPA |
| GitHub Actions | Lint (ruff), tests (pytest), evaluation gate and Docker smoke test |
| ruff, pytest | Linting/formatting and 92 acceptance tests |

### Monitoring & Logging
| Technology | Purpose |
| --- | --- |
| prometheus-client 0.26 | Application metrics at `/metrics` |
| Prometheus 3.4 | Scrapes the API every 15 s |
| Grafana OSS 12.0 | Dashboards with an auto-provisioned Prometheus data source |
| Python `logging` | Application logs (ingestion, LLM failures, auto-ingest status) |

---

## 7. Project Folder Structure

```text
Capstone-1-FinSight-AI/
├── finsight/
│   ├── config.py                [provided] Settings (env vars prefixed FINSIGHT_)
│   ├── api/main.py              [provided] FastAPI app, endpoints, auth, auto-ingest, metrics middleware
│   ├── llm/providers.py         [provided] Ollama / Groq chat clients, Ollama embedder
│   ├── llm/router.py            [you build] Complexity scoring + fallback router
│   ├── ingestion/loaders.py     [provided] PDF / Markdown / text loaders
│   ├── ingestion/chunker.py     [you build] Structure-aware chunking
│   ├── retrieval/store.py       [you build] ChromaDB vector store + BM25 index
│   ├── retrieval/hybrid.py      [you build] Reciprocal Rank Fusion + re-ranker (model loading provided)
│   ├── rag/prompts.py           [you build] System prompt and prompt builders (templates provided)
│   ├── rag/engine.py            [you build] Ingestion, retrieval, memory and the query pipeline
│   ├── guardrails/pii.py        [you build] PII masking
│   ├── guardrails/policy.py     [you build] Injection, advice and citation checks
│   ├── cache/semantic_cache.py  [you build] Semantic cache
│   ├── analytics/sentiment.py   [provided] FinBERT / lexicon sentiment
│   ├── analytics/entities.py    [you build] Financial NER (spaCy loader provided)
│   └── observability/metrics.py [provided] Prometheus metric definitions
├── ui/streamlit_app.py          [provided] Analyst UI
├── evaluation/
│   ├── run_eval.py              [provided] Evaluation harness and CI quality gate
│   ├── metrics.py               [you build] Tokens, LCS, ROUGE-L, cosine, answer relevancy
│   └── golden_set.jsonl         [you build] 19 questions provided, extend to 30+
├── experiments/langchain_baseline.py  [you build] LangChain vs. own retriever comparison
├── scripts/                     [provided] doctor.py (environment check), progress.py, ingest.py
├── data/sample/                 [provided] 4 synthetic financial documents
├── tests/                       [provided] 92 acceptance tests + 2 PDF fixtures (do not modify)
├── docker/                      [provided] Dockerfiles, Prometheus config, Grafana provisioning
│   └── grafana/dashboards/      [you build] Your LLMOps dashboard JSON
├── docker-compose.yml           [provided] Full local stack
├── k8s/finsight.yaml            [provided] Namespace, ConfigMap, Secret, Ollama · [you build] API + UI manifests
├── finetune/                    [you build] Bonus: LoRA training script, Modelfile, guide
├── docs/                        [provided] PROJECT_BRIEF.md · [you build] EVALUATION_REPORT.md (template)
├── pyproject.toml, requirements*.txt, .env.example
└── README.md
```
The CI workflow for this project is at the repository root: [`../.github/workflows/capstone-1-finsight-ai.yml`](../.github/workflows/capstone-1-finsight-ai.yml).

| Path | Why it matters |
| --- | --- |
| `finsight/rag/engine.py` | Every request passes through it; it wires all other components |
| `finsight/guardrails/` | The compliance controls |
| `evaluation/` | The quality contract: its thresholds gate the pipeline |
| `tests/` | The acceptance criteria for every component, using fake models |
| `scripts/doctor.py`, `scripts/progress.py` | Environment check and per-week progress |

---

## 8. Data Storage Design

FinSight AI uses no relational business database. It keeps two stores whose schemas are defined in the code (implemented by you):

- **ChromaDB collection** `finsight_docs` (cosine distance): one record per chunk.
- **SQLite table** `cache`: one row per cached answer.

```mermaid
erDiagram
    DOCUMENT ||--o{ CHUNK : "split into"
    DOCUMENT {
        string doc_id "SHA-1 of file name, 12 hex"
        string title
        string source "file name"
    }
    CHUNK {
        string chunk_id PK "16 hex"
        vector embedding "nomic-embed-text"
        string document "chunk text with [section] prefix"
        string doc_id FK
        string title
        string source
        int page
        string section "heading path"
        string type "text or table"
    }
    CACHE_ENTRY {
        int id PK
        string scope "sorted doc_ids, comma-joined"
        string question
        blob embedding "L2-normalised float32"
        string payload "QueryResult JSON"
        real created "Unix time"
    }
```

| Store / table | Purpose |
| --- | --- |
| ChromaDB `finsight_docs` | Vectors, text and metadata of every chunk; citations are built from the metadata |
| BM25 index (in memory) | Keyword search, rebuilt from ChromaDB after every write |
| SQLite `cache` | Previously answered questions and their results |

**Relationships:** `DOCUMENT` is logical, not a stored table: a document exists as the set of chunks sharing a `doc_id`. Cache entries are independent of chunks; the whole cache is cleared whenever a document is added or deleted.

**Indexing & optimisation:** ChromaDB maintains an HNSW index with cosine distance. Cache embeddings are stored L2-normalised, so cosine similarity is a dot product, and lookups are filtered by `scope` and TTL in SQL before any vector maths. Re-ingesting a document deletes its old chunks first, so nothing is duplicated.

---

## 9. API Documentation

### API overview
FastAPI application `FinSight AI` (provided) with interactive OpenAPI docs at **http://localhost:8000/docs**. Endpoints that depend on an unfinished TODO return **HTTP 501** naming the TODO.

### Authentication method
If `FINSIGHT_API_KEY` is set, every `/v1/*` endpoint requires the header `X-API-Key: <key>`; a missing or wrong key returns 401. Empty (the default) disables authentication for local development.

### API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness: `{"status": "ok", "version": ...}` |
| `GET` | `/ready` | Readiness: indexed chunks, re-ranker, entity backend, models, auto-ingest state; 503 while ingesting or when the engine failed |
| `GET` | `/metrics` | Prometheus metrics (hidden from the OpenAPI schema) |
| `POST` | `/v1/query` | Ask a question |
| `POST` | `/v1/documents` | Upload and index a `.pdf`, `.md` or `.txt` file |
| `GET` | `/v1/documents` | List indexed documents |
| `DELETE` | `/v1/documents/{doc_id}` | Remove a document and its chunks |
| `POST` | `/v1/analyze/sentiment` | Financial sentiment of a text |
| `POST` | `/v1/analyze/entities` | Financial entities in a text |
| `DELETE` | `/v1/cache` | Clear the semantic cache |

### Request example
```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $FINSIGHT_API_KEY" \
  -d '{
        "question": "And in Q1 FY2025-26?",
        "history": [
          {"role": "user", "content": "What was Trivenza Bank'\''s NIM in FY2024-25?"},
          {"role": "assistant", "content": "The NIM was 3.9% [1]."}
        ],
        "doc_ids": null,
        "use_cache": true,
        "force_tier": null
      }'
```
Field limits: `question` 3–2,000 characters; `history` at most 10 turns, roles `user`/`assistant`, 4,000 characters each; `force_tier` is `small`, `strong` or null. Analytics endpoints take `{"text": ...}` (3–20,000 characters).

### Response example
The response is the engine's `QueryResult` (field names fixed by `finsight/rag/engine.py`):
```json
{
  "answer": "… [1]",
  "citations": [
    {"n": 1, "doc_id": "…", "title": "…", "source": "…", "page": 2,
     "section": "…", "snippet": "…", "scores": {"dense": 0.0, "bm25": 0.0, "rrf": 0.0}}
  ],
  "grounded": true,
  "model": "llama3.2",
  "tier": "small",
  "route_reasons": ["…"],
  "cache_hit": false,
  "cache_similarity": null,
  "pii_masked": {},
  "advice_disclaimer": false,
  "latency_ms": 0,
  "tokens": {"prompt": 0, "completion": 0},
  "rewritten_question": "…",
  "prompt_version": "v0.1"
}
```

### Error handling

| Status | When |
| --- | --- |
| 400 | Unsupported upload file type |
| 401 | Missing or invalid `X-API-Key` |
| 404 | Document not found on delete |
| 413 | Upload larger than `FINSIGHT_MAX_UPLOAD_MB` (25 MB default) |
| 422 | Request validation error; guardrail violation `{"guardrail": "prompt_injection", "message": …}`; unreadable document (e.g. scanned PDF) |
| 501 | A required TODO is not implemented yet (message names it) |
| 503 | LLM or embedding backend unavailable; service not ready |

### API security
Pydantic length limits and enumerated values on every field, a role whitelist for history, a file-type allow-list, uploads streamed in 1 MB blocks with a size limit, and filename sanitisation (`Path(...).name`).

---

## 10. Security Implementation

| Control | Implementation | Status |
| --- | --- | --- |
| **Authentication** | Optional shared API key in `X-API-Key` | Provided |
| **Input validation** | Pydantic schemas, length limits, role whitelist, upload type and size checks | Provided |
| **Secrets management** | `.env` (git-ignored) locally; Kubernetes Secret `finsight-secrets` for the API and Groq keys | Provided |
| **Container hardening** | Slim multi-stage images, non-root user UID 10001 | Provided |
| **Data residency** | Default configuration runs fully local with Ollama; no data leaves the machine | Provided |
| **PII protection** | PAN, Aadhaar, card (Luhn), IFSC, phone, account, email masked **before** embedding and any LLM call, including chat history and the answer | You build |
| **Prompt-injection defence (OWASP LLM01)** | Pattern-based detection, HTTP 422; the system prompt treats sources as data | You build |
| **Output validation** | Citation validation, one corrective retry, visible warning for unverified answers | You build |
| **Regulatory guardrail** | Investment-advice disclaimer | You build |

Guardrails can be switched with `FINSIGHT_PII_MASKING` and `FINSIGHT_INJECTION_BLOCKING`. No authorisation roles (RBAC), JWT or OAuth are implemented; CORS is open (`*`) for local development.

---

## 11. CI/CD Pipeline

### Pipeline overview
GitHub Actions workflow `Capstone-1-FinSight-AI` (`.github/workflows/capstone-1-finsight-ai.yml` at the repository root). It runs on pushes to `main` and pull requests that change `Capstone-1-FinSight-AI/**`, and on manual dispatch, with `Capstone-1-FinSight-AI` as working directory.

```mermaid
flowchart LR
    DEV["Developer push / PR"] --> GH["GitHub"]
    GH --> LT["lint-test (provided)<br/>pip install, ruff check,<br/>ruff format --check, pytest"]
    LT --> EG["eval-gate (you build)<br/>Ollama + small models,<br/>ingest data/sample,<br/>run_eval --min-hit-rate --min-accuracy"]
    LT --> DK["docker (you build)<br/>build API + UI images,<br/>smoke-test GET /health"]
    EG --> ART[("reports/ artifact")]
```

| Stage | What happens | Status |
| --- | --- | --- |
| Source control | GitHub; path-filtered triggers | Provided |
| Build & code quality | Python 3.12, pip cache, `ruff check .`, `ruff format --check .` | Provided |
| Tests | 92 acceptance tests with fake models: fast, deterministic, no model download. Skipped in the original project repository (it contains only the TODOs); they run in your copy | Provided |
| Evaluation quality gate | Fails the pipeline when hit-rate or accuracy fall below your thresholds | You build |
| Docker smoke test | Builds both images and checks `/health` | You build |
| Artifacts | Evaluation reports uploaded | You build |

No deployment or rollback stage is part of the pipeline; deployment is to local Docker Compose or minikube.

---

## 12. Deployment Architecture

### Docker Compose (local, provided)
```mermaid
flowchart TB
    subgraph HOST["Your machine"]
        OLH["Ollama on host<br/>GPU / Apple Metal"]
        subgraph COMPOSE["docker compose"]
            UI["ui :8501"] --> API["api :8000"]
            PROM["prometheus :9090"] -->|"scrape /metrics"| API
            GRAF["grafana :3000"] --> PROM
            OLC["ollama :11434<br/>profile: ollama"]
        end
        VOL[("volume finsight-storage")]
    end
    API --> VOL
    API -->|"host.docker.internal"| OLH
    API -.->|optional| OLC
```
The API auto-ingests `/app/data/sample` on first start (`FINSIGHT_AUTO_INGEST_DIR`), and `/ready` returns 503 until indexing finishes.

### Kubernetes (minikube)
```mermaid
flowchart TB
    subgraph NS["namespace finsight"]
        CM["ConfigMap finsight-config (provided)"]
        SEC["Secret finsight-secrets (provided)"]
        OD["Deployment ollama (provided)<br/>Recreate, 2 CPU, 6-10 Gi"] --> OPVC[("PVC ollama-models 15Gi (provided)")]
        OSVC["Service ollama :11434 (provided)"] --> OD
        AD["Deployment finsight-api (you build)<br/>probes /ready + /health, limits, non-root"] --> APVC[("PVC finsight-storage 2Gi (you build)")]
        ASVC["Service finsight-api :8000 (you build)"] --> AD
        UD["Deployment finsight-ui (you build)<br/>HPA 1-3 replicas at 70% CPU"]
        USVC["Service finsight-ui :8501 (you build)"] --> UD
        UD --> ASVC
        AD --> OSVC
        CM -.-> AD
        SEC -.-> AD
    end
    User(["Analyst"]) -->|"kubectl port-forward"| USVC
```

| Component | Design |
| --- | --- |
| Hosting | Local minikube or kind cluster; images built inside minikube (`finsight-api:1.0.0`, `finsight-ui:1.0.0`) |
| Ollama | One replica with `Recreate` strategy, because one ReadWriteOnce model volume cannot be shared by two pods |
| API | Embedded ChromaDB on a persistent volume: think about whether it can run more than one replica (a required question in your report) |
| UI | Stateless, horizontally autoscaled |

There is no cloud deployment, load balancer or CDN in this project.

---

## 13. Monitoring & Logging

| Metric | Type | Labels | Insight |
| --- | --- | --- | --- |
| `finsight_requests_total` | Counter | endpoint, status | Traffic and error rate |
| `finsight_query_latency_seconds` | Histogram | – | End-to-end query latency (p50/p95) |
| `finsight_llm_latency_seconds` | Histogram | model | Model response time |
| `finsight_llm_tokens_total` | Counter | model, kind | Token usage per model |
| `finsight_route_total` | Counter | tier | Small vs. strong split |
| `finsight_cache_total` | Counter | result | Cache hit rate |
| `finsight_guardrail_events_total` | Counter | type | Injection blocks, PII masks, disclaimers |
| `finsight_ungrounded_answers_total` | Counter | – | Answers without valid citations |
| `finsight_indexed_chunks` | Gauge | – | Knowledge-base size |

- **Collection (provided):** metrics are defined in `finsight/observability/metrics.py`; request counting is done by API middleware; the other metrics are recorded by the engine you build.
- **Prometheus (provided):** scrapes `api:8000/metrics` every 15 s (`docker/prometheus/prometheus.yml`).
- **Grafana:** data source and dashboard folder are provisioned; the LLMOps dashboard JSON in `docker/grafana/dashboards/` is yours to build.
- **Health checks (provided):** `/health` (liveness), `/ready` (readiness), Docker `HEALTHCHECK` in the API image.
- **Logging (provided):** Python logging for ingestion, LLM failures and auto-ingest status. No alerting or incident management is configured.

---

## 14. Installation & Setup

### Prerequisites
| Tool | Version / source | Needed for |
| --- | --- | --- |
| Python | 3.12 ([python.org](https://www.python.org/downloads/)) | Everything |
| Ollama | [ollama.com/download](https://ollama.com/download) | Local LLMs and embeddings |
| Docker Desktop | [docker.com](https://www.docker.com/products/docker-desktop/) | Week 3 |
| minikube + kubectl | [minikube.sigs.k8s.io](https://minikube.sigs.k8s.io/docs/start/) | Week 3 |

**Hardware:** 16 GB RAM recommended. Without a GPU, a local 8B model takes about 50 s per answer, so use Groq for the strong model. On 8 GB RAM use `llama3.2:1b` as the small model.

### Clone the repository
Work in **your own public GitHub repository**: push a copy of this repository to it (keep the folder structure), then:
```bash
git clone <your-repository-url>
cd <your-repository>/Capstone-1-FinSight-AI
```

### Download the models
```bash
ollama pull llama3.2          # small tier (2 GB)
ollama pull llama3.1:8b       # strong tier (4.9 GB)
ollama pull nomic-embed-text  # embeddings (274 MB)
```

### Installation steps
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env              # Windows: copy .env.example .env

# optional: re-ranker, FinBERT, spaCy (Intel Mac: requirements-ml-intel-mac.txt)
pip install -r requirements-ml.txt && python -m spacy download en_core_web_sm
```
> **Windows:** use PowerShell or Windows Terminal, install Python from python.org (tick *Add to PATH*), and use `py -3.12 -m venv .venv` if `python3.12` is not found.

### Environment variables
All settings are in [`finsight/config.py`](finsight/config.py); override them in `.env`. Never commit `.env`.

| Variable | Description | Required |
| --- | --- | --- |
| `FINSIGHT_OLLAMA_URL` | Ollama endpoint (default `http://localhost:11434`) | No |
| `DOCKER_OLLAMA_URL` | Ollama as seen from Docker Compose (default `http://host.docker.internal:11434`) | No |
| `FINSIGHT_SMALL_PROVIDER` / `FINSIGHT_SMALL_MODEL` | Small tier (default `ollama` / `llama3.2`) | No |
| `FINSIGHT_STRONG_PROVIDER` / `FINSIGHT_STRONG_MODEL` | Strong tier (default `ollama` / `llama3.1:8b`; `groq` supported) | No |
| `FINSIGHT_GROQ_API_KEY` | Groq free-tier key | Only when a provider is `groq` |
| `FINSIGHT_EMBED_MODEL` | Embedding model (default `nomic-embed-text`) | No |
| `FINSIGHT_CHUNK_SIZE` / `FINSIGHT_CHUNK_OVERLAP` | Chunking (default 900 / 150) | No |
| `FINSIGHT_TOP_K_DENSE` / `_SPARSE` / `_FINAL` | Retrieval depth (default 12 / 12 / 5) | No |
| `FINSIGHT_RERANKER_ENABLED` | Cross-encoder re-ranking (default `true`) | No |
| `FINSIGHT_CACHE_ENABLED` / `_THRESHOLD` / `_TTL_S` | Semantic cache (default `true` / 0.95 / 86400) | No |
| `FINSIGHT_PII_MASKING` / `FINSIGHT_INJECTION_BLOCKING` | Guardrails (default `true`) | No |
| `FINSIGHT_API_KEY` | Enables `X-API-Key` auth when set | No |
| `FINSIGHT_LLM_TIMEOUT_S` | LLM timeout in seconds (default 300) | No |
| `FINSIGHT_AUTO_INGEST_DIR` | Folder the API indexes at start-up when the index is empty | No |
| `FINSIGHT_MAX_UPLOAD_MB` | Upload limit (default 25) | No |

### Verify the environment and track progress
```bash
python -m scripts.doctor      # Python, packages, Ollama, models, RAM, GPU, Docker
python -m scripts.progress    # passing tests per week: 3/92 at the start
```
Do not start coding until `doctor` reports **Environment ready**.

### Run commands
```bash
python -m scripts.ingest data/sample                      # index (API not running)
uvicorn finsight.api.main:app --reload                    # API  -> http://localhost:8000/docs
streamlit run ui/streamlit_app.py                         # UI   -> http://localhost:8501
python -m scripts.ingest data/sample --api http://localhost:8000   # ingest while the API runs
python -m evaluation.run_eval                             # evaluation -> reports/ (add --judge)
pytest                                                    # 92 acceptance tests
```

### Docker setup
```bash
docker compose up -d --build
# API :8000/docs · UI :8501 · Prometheus :9090 · Grafana :3000 (admin/admin)
docker compose --profile ollama up -d   # bundled Ollama; set DOCKER_OLLAMA_URL=http://ollama:11434
```

### Kubernetes setup
```bash
minikube start --cpus 4 --memory 8g
eval $(minikube docker-env)
docker build -t finsight-api:1.0.0 -f docker/Dockerfile.api .
docker build -t finsight-ui:1.0.0  -f docker/Dockerfile.ui .
kubectl apply -f k8s/finsight.yaml                # after you complete the API + UI manifests
kubectl -n finsight exec deploy/ollama -- ollama pull llama3.2   # repeat for llama3.1:8b, nomic-embed-text
kubectl -n finsight port-forward svc/finsight-ui 8501:8501
```

### Verification steps
```bash
curl http://localhost:8000/health      # {"status":"ok","version":"1.0.0"}
curl http://localhost:8000/ready       # {"status":"ready","indexed_chunks": ...}
kubectl get pods -n finsight           # all pods Running
```
Then ask in the UI: *"What was Trivenza Bank's net profit in FY2024-25?"*. The answer must include a citation.

---

## 15. Build Roadmap: Your Tasks

**How to work on a function**
1. Read its `"""[W1] TODO ..."""` docstring and the matching test in `tests/`. The test shows concrete inputs and expected results.
2. Keep the starter lines (they are correct), then write the code for each numbered `# TODO` step.
3. Delete the final `raise NotImplementedError(...)` and run the function's tests until they pass.

```bash
grep -rn "TODO" finsight evaluation experiments k8s finetune ../.github/workflows/capstone-1-finsight-ai.yml
pytest tests/test_chunker.py -x
```

### Week 1: ingestion, hybrid retrieval and grounded answers
| # | File | What you implement | Tests |
| --- | --- | --- | --- |
| 1.1 | `finsight/ingestion/chunker.py` | `_split_recursive`, `_sections`, `chunk_document` | `test_chunker.py` |
| 1.2 | `finsight/retrieval/store.py` | `tokenize`, `VectorStore` (setup, `upsert`, `delete_document`, BM25 index, `count`, `documents`), `dense_search`, `sparse_search` | `test_retrieval_cache_router.py -k "sparse or doc_filter"` |
| 1.3 | `finsight/retrieval/hybrid.py` | `reciprocal_rank_fusion` | `test_retrieval_cache_router.py -k rrf` |
| 1.4 | `finsight/llm/router.py` | `ANALYTICAL_PATTERNS`, `score_complexity`, `ModelRouter` | `test_retrieval_cache_router.py -k "routes or falls_back"` |
| 1.5 | `finsight/analytics/entities.py` | `MONEY`, `FISCAL_PERIOD`, `METRIC` patterns, `extract_entities` | `test_entities.py` |
| 1.6 | `finsight/rag/prompts.py` | `SYSTEM_PROMPT`, `format_sources`, `build_messages` | via `test_engine.py` |
| 1.7 | `finsight/rag/engine.py` | `__init__`, `ingest_file`, `ingest_directory`, `delete_document`, `retrieve`, basic `query` | `test_engine.py` |

### Week 2: guardrails, caching, memory and evaluation
| # | File | What you implement | Tests |
| --- | --- | --- | --- |
| 2.1 | `finsight/guardrails/pii.py` | Aadhaar, card, IFSC, phone, account regexes; `_luhn_ok`; `mask_pii` | `test_guardrails.py` |
| 2.2 | `finsight/guardrails/policy.py` | Injection and advice patterns, `detect_injection`, `is_advice_request`, `validate_citations`, `strip_invalid_citations` | `test_guardrails.py` |
| 2.3 | `finsight/cache/semantic_cache.py` | SQLite setup, `_norm`, `lookup`, `store`, `clear`, `size` | `test_retrieval_cache_router.py -k "hit_miss or ttl"` |
| 2.4 | `finsight/rag/engine.py`, `prompts.py` | `rewrite_query`, `build_rewrite_messages` | `test_engine.py` |
| 2.5 | `finsight/rag/engine.py` | Production `query`: guardrails, memory, cache, routing, escalation, retry, metrics | `test_engine.py`, `test_api.py` |
| 2.6 | `finsight/retrieval/hybrid.py` | Cross-encoder scoring in `rerank` | – |
| 2.7 | `evaluation/metrics.py` | `tokens`, `lcs_length`, `rouge_l_f1`, `cosine`, `answer_relevancy` | `test_metrics.py` |
| 2.8 | `evaluation/golden_set.jsonl` | Extend from 19 to 30+ questions with reference answers | `run_eval` |
| 2.9 | `experiments/langchain_baseline.py` | LangChain retriever, comparison table, LCEL chain | `python -m experiments.langchain_baseline` |
| 2.10 | `docs/EVALUATION_REPORT.md` | 4+ experiments, LangChain comparison, failure analysis | – |

### Week 3: deployment, CI/CD and observability
| # | File | What you implement |
| --- | --- | --- |
| 3.1 | `docker-compose.yml` (provided) | Run and verify the full stack |
| 3.2 | `k8s/finsight.yaml` | API + UI Deployments and Services, storage PVC, probes, limits, non-root, HPA |
| 3.3 | `.github/workflows/capstone-1-finsight-ai.yml` | `eval-gate` and `docker` jobs |
| 3.4 | `docker/grafana/dashboards/` | LLMOps dashboard |
| 3.5 | `README.md`, `docs/` | Your README, evaluation report, demo video |

**Bonus (+15):** LoRA fine-tuning in `finetune/train_lora.py` (+10); 5+ real RBI/SEBI documents in `data/raw/` with 10+ golden questions (+5).

**Targets:** 92/92 tests (do not modify them), hit-rate@5 ≥ 0.90, accuracy ≥ 0.70, 100% injections blocked, 100% out-of-scope refused. When you finish, delete the `[tool.ruff.lint.per-file-ignores]` section in `pyproject.toml` and keep `ruff check .` green.

**Assessment:** 100 points + 15 bonus (ingestion 10, retrieval 10, generation 10, guardrails 15, cost 10, evaluation 15, deployment 15, observability 5, docs and demo 10), a 5–8 minute demo video and a 10-minute viva. Full rubric: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

---

## 16. Challenges & Learnings

These are the engineering challenges this design addresses. Each one is visible in the provided code, the TODO specifications or the tests.

### Technical challenges
| Challenge | Approach in this project |
| --- | --- |
| Financial jargon (GNPA, CRAR, LCR) is poorly matched by embeddings | Hybrid dense + BM25 retrieval |
| Dense and BM25 scores have incompatible scales | Reciprocal Rank Fusion on ranks |
| Splitting tables destroys their meaning | Tables kept whole as separate `table` chunks |
| Follow-up questions lack context for retrieval | Rewriting into standalone questions from recent history |
| Small models falsely refuse on dense financial text | One escalation to the strong model before answering "not found" |

### Architecture challenges
- **Embedded vector store:** only one process may write to ChromaDB, so ingestion runs through the API while it is up (`scripts.ingest --api`), and auto-ingest runs inside the API process.
- **Slow start-up vs. liveness probes:** auto-ingest runs in a background thread, and `/ready` reports 503 until it finishes.
- **Container networking:** separate `DOCKER_OLLAMA_URL`, because `localhost` inside a container is the container itself.

### Performance challenges
- An 8B model on CPU needs about 50 s per answer (default timeout 300 s): the router keeps simple questions on the small tier, and the strong tier can use Groq.
- The semantic cache removes LLM cost for repeated questions; it is scoped by document filter and expires after a TTL.

### Security challenges
- PII must never reach a model or the vector store, so masking runs **before** embedding, on chat history too, and again on the answer.
- Retrieved documents may contain instructions (indirect injection), so the system prompt must treat sources as data.

### Key learnings
- In regulated domains, evaluation is a release gate, not an afterthought.
- Explainable routing makes cost optimisation auditable.
- Versioned prompts (`PROMPT_VERSION`) make prompt changes traceable in evaluation reports.
- Dependency injection makes LLM systems testable without real models.

---

## 17. Future Enhancements

Proposed enhancements. **None of these is implemented or required for the capstone.**

| Enhancement | Description | Business Impact |
| --- | --- | --- |
| Client-server vector database | Chroma server, Qdrant or pgvector instead of embedded Chroma | API can scale beyond one replica |
| Role-based document access | Per-team document scopes, RBAC | Need-to-know access to confidential documents |
| SSO / OAuth2 | Enterprise identity instead of a shared API key | Auditable user access |
| ML-based guardrails | Classifier models for injection and PII | Catch attacks and formats that regexes miss |
| Streaming responses | Token streaming to the UI | Faster perceived latency |
| Alerting | Prometheus alert rules for latency and ungrounded-answer spikes | Proactive incident response |
| Automated regulatory feeds | Scheduled ingestion of new RBI/SEBI circulars | Always up-to-date knowledge base |
| High availability | Multiple replicas with shared storage and backups | Resilience and disaster recovery |

---

## 18. Project Process Flow Diagrams

Each flow shows the behaviour defined by the provided code and by the TODO specifications and acceptance tests.

### 18.1 Document ingestion (you build; loaders provided)
**Description:** turns an uploaded or local file into searchable, citable chunks.

```mermaid
flowchart TD
    A["File: POST /v1/documents, scripts.ingest or auto-ingest"] --> B{"Extension .pdf .md .txt?"}
    B -- No --> E1["HTTP 400 / ValueError"]
    B -- Yes --> C["load_document: pages, tables, title, doc_id"]
    C --> D{"Any text?"}
    D -- "No (scanned PDF)" --> E2["HTTP 422: run OCR first"]
    D -- Yes --> F["chunk_document: sections, tables, recursive split"]
    F --> G{"Chunks produced?"}
    G -- No --> E3["ValueError: no indexable text"]
    G -- Yes --> H["Delete old chunks of this doc_id"]
    H --> I["embed_documents via nomic-embed-text"]
    I --> J["Upsert into ChromaDB, rebuild BM25"]
    J --> K["Clear semantic cache, update indexed-chunks gauge"]
    K --> L["Return summary: pages, chunks, tables, sample entities"]
```
1. The file arrives through the API, the CLI or background auto-ingest.
2. The loader checks the type, extracts pages (and PDF tables) and builds a stable `doc_id` from the file name.
3. The chunker creates section-aware text chunks and whole-table chunks with citation metadata.
4. Old chunks of the same document are deleted, so re-ingesting replaces instead of duplicating.
5. Chunks are embedded, stored in ChromaDB and the BM25 index is rebuilt.
6. The cache is cleared, because answers may change with new documents.

**Input:** a `.pdf`, `.md` or `.txt` file. **Output:** an ingest summary. **Decisions:** supported type, extractable text, non-empty chunks. **Errors:** 400 unsupported type, 413 too large, 422 unreadable document, 503 embedding backend down.

### 18.2 Question answering (you build)
**Description:** the full query pipeline behind `POST /v1/query`.

```mermaid
flowchart TD
    Q["Question + optional history, doc_ids, tier"] --> I1{"Injection detected?"}
    I1 -- Yes --> X1["Count event, HTTP 422"]
    I1 -- No --> P1["Mask PII in question and history"]
    P1 --> RW["Rewrite follow-up if history exists"]
    RW --> EM["Embed question"]
    EM --> C1{"Cache hit within TTL and scope?"}
    C1 -- Yes --> OUT1["Return cached answer, cache_hit = true"]
    C1 -- No --> RT["Hybrid retrieval, top 5"]
    RT --> H{"Any hits?"}
    H -- No --> NF["Answer: not found"]
    H -- Yes --> RO["Route: small or strong"]
    RO --> GEN["Generate with numbered sources"]
    GEN --> RF{"Small model refused?"}
    RF -- Yes --> ESC["Ask strong model once"]
    RF -- No --> VC
    ESC --> VC{"Citations valid?"}
    VC -- No --> RETRY["Retry once on strong model"]
    VC -- Yes --> OG
    RETRY --> OG["Strip invalid citations, flag if unverified"]
    OG --> PM["Mask PII in answer, add disclaimer if advice"]
    PM --> ST["Store grounded answer in cache, record metrics"]
    ST --> OUT2["QueryResult with citations"]
```
1. Input guardrails block injection and mask PII **before** any embedding or LLM call.
2. A follow-up is rewritten into a standalone question using up to 6 earlier turns.
3. The cache is checked by meaning (cosine ≥ 0.95) within the TTL and the same document scope.
4. Hybrid retrieval returns the top 5 chunks; no chunks means a "not found" answer.
5. The router picks a tier; a small-model refusal is escalated once.
6. Citations are validated; ungrounded answers get one corrective retry on the strong model.
7. Output guardrails mask PII and add the advice disclaimer; grounded answers are cached.

**Input:** question, history, document filter, cache flag, forced tier. **Output:** `QueryResult`. **Decisions:** injection, cache hit, empty retrieval, refusal, grounding. **Errors:** 422 guardrail, 503 model unavailable (after router fallback), visible warning for unverified answers.

### 18.3 Hybrid retrieval (you build)
```mermaid
flowchart LR
    Q["Question + embedding"] --> D["Dense search<br/>ChromaDB, top 12"]
    Q --> S["BM25 search<br/>top 12"]
    D --> F["Reciprocal Rank Fusion<br/>k = 60"]
    S --> F
    F --> R{"Re-ranker loaded?"}
    R -- Yes --> CE["Cross-encoder scores"]
    R -- No --> T["Keep fused order"]
    CE --> K["Top 5 chunks"]
    T --> K
```
Dense search finds meaning, BM25 finds exact terms, RRF merges by rank (each chunk once), and the optional cross-encoder re-orders the best 12 before the top 5 are kept. Both searches honour the optional `doc_ids` filter.

### 18.4 Model routing with fallback (you build)
```mermaid
flowchart TD
    Q["Question"] --> S["Score: +2 per analytical term,<br/>+1 if over 25 words, +2 if 2+ periods"]
    S --> T{"Score >= 2?"}
    T -- Yes --> ST["Strong tier"]
    T -- No --> SM["Small tier"]
    ST --> C{"Call succeeds?"}
    SM --> C
    C -- Yes --> OK["Response + tier used + reasons"]
    C -- No --> FB["Try the other tier"]
    FB --> C2{"Succeeds?"}
    C2 -- Yes --> OK
    C2 -- No --> ERR["LLMError -> HTTP 503"]
```
The scoring rules shown are the suggested design; you may design your own and justify it in your report.

### 18.5 Evaluation and quality gate (harness provided, metrics you build)
```mermaid
flowchart TD
    G["evaluation/golden_set.jsonl"] --> L["Load cases"]
    L --> T{"Case type"}
    T -- injection --> I["Expect GuardrailViolation"]
    T -- out_of_scope --> O["Expect refusal"]
    T -- "factual / analytical / pii" --> R["Retrieve: hit-rate@5, MRR"]
    R --> A["Answer: keywords, citations, ROUGE-L, relevancy"]
    A --> J{"--judge?"}
    J -- Yes --> F["LLM-as-judge faithfulness"]
    I --> SUM
    O --> SUM
    J -- No --> SUM["Summary + reports/eval_*.json"]
    F --> SUM
    SUM --> GATE{"Below --min-hit-rate or --min-accuracy?"}
    GATE -- Yes --> FAIL["Exit 1: quality gate failed"]
    GATE -- No --> PASS["Quality gate passed"]
```
A slow or failing model call is scored as a failed case instead of stopping the run. The report contains per-case rows and a summary with hit-rate, MRR, accuracy, citation, refusal and guardrail rates, ROUGE-L, relevancy, faithfulness and latency.

### 18.6 Learner development workflow (provided tooling)
1. Run `python -m scripts.doctor` until it reports **Environment ready**.
2. Pick a TODO, read its docstring and the matching test in `tests/`.
3. Write the code and delete the final `raise NotImplementedError`.
4. Run that test file with `pytest tests/<file>.py -x`; repeat until it passes.
5. Check `python -m scripts.progress`, then commit and push so CI runs.

### 18.7 LoRA fine-tuning (bonus, you build)
1. Download the Hugging Face dataset `virattt/financial-qa-10K` and shuffle it with seed 42: 50 rows are held out for testing, up to 3,000 rows are used for training.
2. Measure the base model `Qwen2.5-0.5B-Instruct` with token-F1 on the held-out rows.
3. Tokenize prompt + answer and mask the prompt tokens in the labels with -100, so only answer tokens are trained.
4. Train LoRA adapters with the Hugging Face Trainer on a free Colab T4 GPU.
5. Measure the fine-tuned model with token-F1, then save the adapter and the merged model.
6. Convert the merged model to GGUF and serve it through Ollama as the small tier (see `finetune/README.md`).

---

## 19. Datasets & Data Sources

### Dataset overview
| Dataset Name | File Location / Source | Format | Purpose |
| --- | --- | --- | --- |
| Sample corpus (4 documents) | `data/sample/*.md` | Markdown | Default knowledge base; indexed by `scripts.ingest` and auto-ingest |
| Golden evaluation set | `evaluation/golden_set.jsonl` | JSON Lines (19 rows) | Evaluation: 11 factual, 4 analytical, 2 out-of-scope, 1 injection, 1 PII |
| PDF test fixtures | `tests/fixtures/kestrel_bank_q2_results.pdf`, `scanned_no_text.pdf` | PDF | Acceptance tests for PDF text/table extraction and scanned-PDF detection |
| Fine-tuning data (bonus) | Hugging Face `virattt/financial-qa-10K` (downloaded at run time) | Hugging Face dataset | LoRA training and held-out evaluation |
| Your real documents (bonus) | `data/raw/` (git-ignored, created by you) | PDF / Markdown / text | Optional real RBI/SEBI documents |

> **The sample corpus is synthetic.** Trivenza Bank, Solvantra Finance and the regulator FSRA are fictional; all figures were invented for teaching so the evaluation set has verifiable answers. It is sample data, not a production or training dataset.

### Dataset directory structure
```text
Capstone-1-FinSight-AI/
├── data/sample/
│   ├── README.md
│   ├── trivenza_bank_annual_report_fy2025.md                # annual report, 4 pages (page markers)
│   ├── trivenza_bank_q1_fy2026_results.md                   # quarterly results
│   ├── solvantra_finance_investor_presentation_q4_fy2025.md # investor presentation
│   └── fsra_circular_digital_lending_kyc_2025.md            # regulatory circular
├── evaluation/golden_set.jsonl
└── tests/fixtures/
    ├── kestrel_bank_q2_results.pdf
    └── scanned_no_text.pdf
```

### Dataset sources
- `data/sample/`, `golden_set.jsonl` and `tests/fixtures/` are included in the repository.
- `virattt/financial-qa-10K` (question, answer and context from SEC 10-K filings) is downloaded from Hugging Face by `finetune/train_lora.py` in Colab.
- Real documents are downloaded by you from public sources listed in `data/sample/README.md` (RBI, SEBI, NSE/BSE, company investor-relations pages) into `data/raw/`. Do not commit third-party PDFs.

### Dataset loading & processing flow
```mermaid
flowchart LR
    S["data/sample or data/raw"] --> L["Loaders: pages via markers or PDF pages, tables"]
    U["UI / API upload"] --> UP["data/uploads"] --> L
    L --> C["Chunker"] --> E["Embeddings"] --> V[("ChromaDB + BM25")]
    G["golden_set.jsonl"] --> EV["run_eval"]
    V --> EV
    HF["Hugging Face dataset"] --> FT["train_lora.py on Colab"]
```
Golden-set rows contain `id`, `type`, `question`, `expected_source`, `expected_keywords` and `reference_answer`.

### How to access the datasets
```bash
python -m scripts.ingest data/sample                 # index the sample corpus
mkdir data/raw && python -m scripts.ingest data/raw  # index your own documents
python -m evaluation.run_eval                        # evaluate on the golden set
# bonus, in Google Colab: !python train_lora.py --max-train 3000
```
Scanned PDFs must be converted first with `ocrmypdf input.pdf output.pdf`.

---

## 20. License

**© Learnsyte Learning Private Limited (Skillfyme). All Rights Reserved.**
