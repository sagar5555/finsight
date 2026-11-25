# FinSight AI - Capstone 1

**A compliance-aware financial research copilot for a bank.** Analysts ask questions about annual reports, quarterly results, investor presentations and regulatory circulars, and get answers that cite the exact document, page and section, with PII masking, prompt-injection protection, semantic caching, model routing, automated evaluation and full LLMOps.

Built entirely with free, open-source tools (Ollama, ChromaDB, FastAPI, Streamlit, Docker, minikube, GitHub Actions, Prometheus, Grafana).

> [!IMPORTANT]
> **This is a project for you to build.** Only the *scaffolding* is provided (API, UI, LLM clients, document loaders, metric definitions, helper scripts, tests) so you can focus on the GenAI engineering.
> In the 13 Python files you work on, most of the code is **not written**. Every function has a `"""[W1] TODO ..."""` docstring that explains what to build; most also give you a few starter lines and numbered `# TODO` steps for the rest. You write the remaining code and replace the final `raise NotImplementedError` (for example `W1: implement _sections`).
> At the start 89 of the 92 tests fail. **That is expected: the failing tests are your to-do list.** Your goal is 92/92 by the end of Week 3.

📄 **Read first: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md)**: business scenario, weekly milestones, submission checklist and grading rubric.

---

## Contents

1. [What you will build](#1-what-you-will-build)
2. [Provided vs. you build](#2-provided-vs-you-build)
3. [Setup](#3-setup)
4. [Your tasks, week by week](#4-your-tasks-week-by-week)
5. [Daily workflow](#5-daily-workflow)
6. [How you are assessed](#6-how-you-are-assessed)
7. [Project structure](#7-project-structure)
8. [API reference (provided)](#8-api-reference-provided)
9. [Configuration](#9-configuration)
10. [Troubleshooting](#10-troubleshooting)
11. [License](#11-license)

---

## 1. What you will build

Because the copilot is for a **regulated financial institution**, it must meet a higher bar than a normal chatbot:

| Requirement | How FinSight AI meets it |
| --- | --- |
| Every answer is traceable | Citations `[n]` to document, page and section |
| It never invents numbers | Answers only from retrieved sources; says *"I could not find this in the provided documents."* otherwise |
| Customer PII never reaches an LLM | PAN, Aadhaar, card, IFSC, phone, account and email masked first (DPDP Act) |
| It resists prompt injection | Malicious instructions are detected and blocked |
| No investment advice | Advice questions get a regulatory disclaimer |
| It runs cheaply | Simple questions go to a small model; repeated questions come from a cache |

### Target architecture

Boxes marked 🛠 are what you implement; everything else is provided.

```mermaid
flowchart LR
    User([Analyst]) --> UI[Streamlit UI]
    UI --> API[FastAPI]
    subgraph Engine["Query pipeline - finsight/rag/engine.py 🛠"]
        direction TB
        G1["1. Input guardrails 🛠<br/>injection + PII mask"]
        MEM["2. Follow-up rewriting 🛠"]
        C["3. Semantic cache 🛠"]
        R["4. Hybrid search 🛠<br/>Chroma + BM25 + RRF"]
        RR["5. Re-ranker 🛠 (optional)"]
        RT["6. Model router 🛠<br/>small / strong"]
        GEN["7. Grounded answer<br/>system prompt 🛠"]
        G2["8. Output guardrails 🛠<br/>citations, PII, advice"]
        G1 --> MEM --> C --> R --> RR --> RT --> GEN --> G2
    end
    API --> Engine
    R <--> DB[(ChromaDB + BM25)]
    RT --> LLM[Ollama / Groq]
    API -->|/metrics| PROM[Prometheus] --> GRAF["Grafana dashboard 🛠"]
```

---

## 2. Provided vs. you build

| ✅ Provided (do not spend time here) | 🛠 You build (graded) |
| --- | --- |
| Configuration (`finsight/config.py`) | Structure-aware chunking (splitting, sections, tables, metadata) |
| Ollama + Groq LLM and embedding clients | Chroma vector store + BM25 index, dense and keyword search, Reciprocal Rank Fusion, re-ranking |
| PDF / Markdown / text loaders | Explainable small/strong model router (rules + fallback) |
| FastAPI app and all endpoints | Financial NER patterns (money, percent, fiscal periods, banking metrics) and extraction |
| Streamlit UI | Production system prompt and prompt builders |
| Sentiment analysis, Prometheus metric definitions | RAG engine: setup, ingestion, retrieval, query pipeline, follow-up rewriting |
| Evaluation harness (`evaluation/run_eval.py`) | PII masking, injection and advice detection, citation validation |
| Dockerfiles, Docker Compose, Prometheus config | Semantic cache |
| Ollama part of the Kubernetes manifest | Answer metrics (tokens, ROUGE-L, cosine, relevancy), 30+ question golden set, experiments |
| 4 sample documents, 92 acceptance tests | LangChain comparison experiment |
| Helper scripts: `doctor`, `progress`, `ingest` | API + UI Kubernetes manifests, CI quality gate, Grafana dashboard |
| | README, evaluation report, demo video |

---

## 3. Setup

About 20 minutes, all free.

### 3.1 Get your own copy
Work in **your own public GitHub repository**: create a new repository and push a copy of this one to it (keep the folder structure). You work inside `Capstone-1-FinSight-AI/`. Its CI workflow is [`.github/workflows/capstone-1-finsight-ai.yml`](../.github/workflows/capstone-1-finsight-ai.yml) at the repository root, and it runs the tests in your copy.

### 3.2 Install the prerequisites
| Tool | Install | Needed for |
| --- | --- | --- |
| Python 3.12 | [python.org](https://www.python.org/downloads/) | Everything |
| Ollama | [ollama.com/download](https://ollama.com/download) | Local LLMs and embeddings |
| Docker Desktop | [docker.com](https://www.docker.com/products/docker-desktop/) | Week 3 |
| minikube + kubectl | [minikube.sigs.k8s.io](https://minikube.sigs.k8s.io/docs/start/) | Week 3 |

### 3.3 Download the free models
```bash
ollama pull llama3.2          # small tier (2 GB)
ollama pull llama3.1:8b       # strong tier (4.9 GB)
ollama pull nomic-embed-text  # embeddings (274 MB)
```
> **No GPU, or only 8 GB RAM?** Local 8B models take about 50 s per answer on CPU. Use the free Groq tier for the strong model (`FINSIGHT_STRONG_PROVIDER=groq`, `FINSIGHT_STRONG_MODEL=llama-3.3-70b-versatile`, `FINSIGHT_GROQ_API_KEY=...` from [console.groq.com](https://console.groq.com)). On 8 GB RAM use `llama3.2:1b` as the small model.

### 3.4 Create the Python environment
```bash
cd Capstone-1-FinSight-AI
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env              # Windows: copy .env.example .env
```
> **Windows:** use PowerShell or Windows Terminal, install Python from python.org (tick *Add to PATH*), and use `py -3.12 -m venv .venv` if `python3.12` is not found.

Optional extras (re-ranker, FinBERT, spaCy NER; CPU is fine):
```bash
pip install -r requirements-ml.txt && python -m spacy download en_core_web_sm
# Intel Mac: use requirements-ml-intel-mac.txt instead
```

### 3.5 Check your environment (do this first)
```bash
python -m scripts.doctor      # checks Python, packages, Ollama, models, RAM, GPU, Docker
python -m scripts.progress    # shows which tests pass, per week
```
Do not start coding until `doctor` reports **Environment ready**. At the start, `progress` shows **3/92** (only the provided PDF-loader tests pass). That is your starting point.

---

## 4. Your tasks, week by week

How to work on a function:
1. Read its `"""[W1] TODO ..."""` docstring and the matching test in `tests/`. The test shows concrete inputs and expected results.
2. Keep the starter lines (they are correct), then write the code for each numbered `# TODO` step.
3. Delete the final `raise NotImplementedError(...)` and run the function's tests until they pass.

Find every TODO with:
```bash
grep -rn "TODO" finsight evaluation experiments k8s finetune ../.github/workflows/capstone-1-finsight-ai.yml
```

> When everything is done, delete the `[tool.ruff.lint.per-file-ignores]` section in `pyproject.toml` (it hides the unused imports and variables of unfinished starter code), clean up what `ruff check .` reports, and keep CI green.

### Week 1: ingestion, hybrid retrieval and grounded answers
**Goal:** ask a question about the sample documents and get an answer with a citation.

| # | File | What you implement | Tests |
| --- | --- | --- | --- |
| 1.1 | `finsight/ingestion/chunker.py` | `_split_recursive` (size + overlap), `_sections` (heading paths), `chunk_document` (tables, metadata) | `test_chunker.py` |
| 1.2 | `finsight/retrieval/store.py` | `tokenize`, `VectorStore` (Chroma setup, `upsert`, `delete_document`, BM25 index, `count`, `documents`), `dense_search`, `sparse_search` | `test_retrieval_cache_router.py -k "sparse or doc_filter"` |
| 1.3 | `finsight/retrieval/hybrid.py` | `reciprocal_rank_fusion` (the re-ranker already passes hits through when it is off) | `test_retrieval_cache_router.py -k rrf` |
| 1.4 | `finsight/llm/router.py` | `ANALYTICAL_PATTERNS`, `score_complexity`, `ModelRouter` with fallback | `test_retrieval_cache_router.py -k "routes or falls_back"` |
| 1.5 | `finsight/analytics/entities.py` | `MONEY`, `PERCENT`, `FISCAL_PERIOD`, `METRIC` patterns, `extract_entities` | `test_entities.py` |
| 1.6 | `finsight/rag/prompts.py` | `SYSTEM_PROMPT` (cite every fact, exact figures, refusal sentence), `format_sources`, `build_messages` | via `test_engine.py` |
| 1.7 | `finsight/rag/engine.py` | Engine setup (`__init__`), `ingest_file`, `ingest_directory`, `delete_document`, `retrieve`, minimum viable `query` | `test_engine.py` |

**Done when:** `scripts.progress` shows every Week 1 line at 100%, `python -m scripts.ingest data/sample` indexes the 4 documents, and the UI answers *"What was Trivenza Bank's net profit in FY2024-25?"* with a citation.

### Week 2: guardrails, caching, memory and evaluation
**Goal:** make the copilot safe, cheap and measurable.

| # | File | What you implement | Tests |
| --- | --- | --- | --- |
| 2.1 | `finsight/guardrails/pii.py` | Email, PAN, Aadhaar, card, IFSC, phone, account regexes; `_luhn_ok`; `mask_pii` | `test_guardrails.py` |
| 2.2 | `finsight/guardrails/policy.py` | Injection patterns, `detect_injection`, `is_advice_request`, `validate_citations`, `strip_invalid_citations` | `test_guardrails.py` |
| 2.3 | `finsight/cache/semantic_cache.py` | SQLite setup, `_norm`, `lookup` (threshold, TTL, scope), `store`, `clear`, `size` | `test_retrieval_cache_router.py -k "hit_miss or ttl"` |
| 2.4 | `finsight/rag/engine.py`, `finsight/rag/prompts.py` | `rewrite_query`, `build_rewrite_messages` (follow-up questions) | `test_engine.py` |
| 2.5 | `finsight/rag/engine.py` | Production `query`: guardrails, memory, cache, routing, escalation, retry, metrics | `test_engine.py`, `test_api.py` |
| 2.6 | `finsight/retrieval/hybrid.py` | Cross-encoder `rerank` | – |
| 2.7 | `evaluation/metrics.py` | `tokens`, `lcs_length`, `rouge_l_f1`, `cosine`, `answer_relevancy` | `test_metrics.py` |
| 2.8 | `evaluation/golden_set.jsonl` | Extend from 19 to **30+** questions with reference answers | `run_eval` |
| 2.9 | `experiments/langchain_baseline.py` | Load chunks, same retriever in LangChain, comparison table, LCEL chain | `python -m experiments.langchain_baseline` |
| 2.10 | `docs/EVALUATION_REPORT.md` | Run `evaluation.run_eval`, try **4+ experiments**, log the results | – |

**Done when:** all 92 tests pass, hit-rate@5 ≥ 0.90, answer accuracy ≥ 0.70, 100% of injections blocked, 100% of out-of-scope questions refused.

### Week 3: deployment, CI/CD and observability
**Goal:** ship it the way a real team would.

| # | File | What you implement |
| --- | --- | --- |
| 3.1 | `docker-compose.yml` (provided) | Run the full stack with `docker compose up -d --build` |
| 3.2 | `k8s/finsight.yaml` | API + UI Deployments and Services, storage PVC, probes, limits, non-root, HPA; deploy to minikube |
| 3.3 | `.github/workflows/capstone-1-finsight-ai.yml` (repo root) | `eval-gate` job (fails below quality thresholds) and `docker` smoke-test job |
| 3.4 | `docker/grafana/dashboards/` | LLMOps dashboard: volume, p95 latency, cache hit-rate, router split, tokens, guardrail events |
| 3.5 | `README.md`, `docs/` | Your README, architecture diagram, evaluation report, demo video |

### Bonus (+15)
| File | Task |
| --- | --- |
| `finetune/train_lora.py` | Prompt building, evaluation and the full LoRA training run for Qwen2.5-0.5B on free Colab; serve via Ollama, compare (+10) |
| `data/raw/` | 5+ real RBI/SEBI documents with OCR, 10+ golden questions (+5) |

---

## 5. Daily workflow

```bash
# work on one TODO at a time, running only its tests
pytest tests/test_chunker.py -x
pytest tests/test_chunker.py -k overlap -x

# track progress per week
python -m scripts.progress

# once Week 1 is done: index the sample documents (API NOT running)
python -m scripts.ingest data/sample
# ...while the API is running, ALWAYS ingest through it (one process must own the Chroma index)
python -m scripts.ingest data/sample --api http://localhost:8000

# run the API (http://localhost:8000/docs) and the UI (http://localhost:8501)
uvicorn finsight.api.main:app --reload
streamlit run ui/streamlit_app.py

# measure quality after every change
python -m evaluation.run_eval            # add --judge for LLM-as-judge faithfulness

# Week 2 framework comparison
pip install -r requirements-experiments.txt
python -m experiments.langchain_baseline

# Week 3 full stack: API :8000, UI :8501, Prometheus :9090, Grafana :3000 (admin/admin)
docker compose up -d --build
```

Commit and push after every finished task, so your CI history shows your progress.

---

## 6. How you are assessed

**Submit:** a public GitHub repository link and a 5-8 minute demo video by the end of Week 3.

| Area | Points |
| --- | --- |
| Ingestion, chunking and NER | 10 |
| Hybrid retrieval | 10 |
| Grounded generation, prompt and memory | 10 |
| Guardrails | 15 |
| Cost optimisation | 10 |
| Evaluation | 15 |
| Deployment and CI/CD | 15 |
| Observability | 5 |
| Documentation and demo | 10 |
| Bonus: LoRA fine-tuning / real documents | +10 / +5 |

**Grade bands:** 85+ Distinction · 70-84 Merit · 60-69 Pass · below 60 Resubmit. There is also a 10-minute viva on your design choices.

**Rules**
- **Do not modify the tests.** Graders run the original test suite.
- AI coding assistants are allowed, but you must be able to explain every line.
- Use only free tools.
- Trivenza Bank, Solvantra Finance and the regulator FSRA are **fictional**. Do not present answers about them as real financial information.

The full checklist and rubric are in [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

---

## 7. Project structure

```text
Capstone-1-FinSight-AI/
├── finsight/
│   ├── config.py              ✅ settings (env vars prefixed FINSIGHT_)
│   ├── api/main.py            ✅ FastAPI app
│   ├── llm/                   ✅ providers.py (Ollama/Groq)   🛠 router.py
│   ├── ingestion/             ✅ loaders.py                   🛠 chunker.py
│   ├── retrieval/             🛠 store.py (Chroma + BM25), hybrid.py (RRF + re-ranker)
│   ├── rag/                   🛠 engine.py, prompts.py
│   ├── guardrails/            🛠 pii.py, policy.py
│   ├── cache/                 🛠 semantic_cache.py
│   ├── analytics/             ✅ sentiment.py                 🛠 entities.py (spaCy loader provided)
│   └── observability/         ✅ metrics.py (Prometheus)
├── ui/streamlit_app.py        ✅ analyst UI
├── evaluation/                ✅ run_eval.py   🛠 metrics.py, golden_set.jsonl
├── experiments/               🛠 langchain_baseline.py
├── scripts/                   ✅ doctor.py, progress.py, ingest.py
├── data/sample/               ✅ 4 synthetic financial documents (fictional companies)
├── tests/                     ✅ 92 acceptance tests - do not modify
├── docker/                    ✅ Dockerfiles, Prometheus, Grafana provisioning   🛠 grafana/dashboards/
├── docker-compose.yml         ✅ full local stack
├── k8s/finsight.yaml          ✅ namespace, config, Ollama   🛠 API + UI manifests
├── finetune/                  🛠 bonus: LoRA on Colab
└── docs/                      ✅ PROJECT_BRIEF.md   🛠 EVALUATION_REPORT.md
```

---

## 8. API reference (provided)

Interactive docs at **http://localhost:8000/docs** once the API is running. If `FINSIGHT_API_KEY` is set, `/v1/*` endpoints need the header `X-API-Key`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness: index size, models, re-ranker; 503 while ingesting |
| `GET` | `/metrics` | Prometheus metrics |
| `POST` | `/v1/query` | Ask a question (`question`, optional `doc_ids`, `use_cache`, `force_tier`, `history`) |
| `POST` | `/v1/documents` | Upload a `.pdf`, `.md` or `.txt` file |
| `GET` | `/v1/documents` | List indexed documents |
| `DELETE` | `/v1/documents/{doc_id}` | Remove a document |
| `POST` | `/v1/analyze/sentiment` | Financial sentiment of a text |
| `POST` | `/v1/analyze/entities` | Financial entities in a text |
| `DELETE` | `/v1/cache` | Clear the semantic cache |

While a TODO is unfinished, the endpoints that need it return **HTTP 501** with the name of the TODO to implement.

---

## 9. Configuration

All settings live in [`finsight/config.py`](finsight/config.py) and can be overridden in `.env` with the `FINSIGHT_` prefix.

| Variable | Default | Purpose |
| --- | --- | --- |
| `FINSIGHT_OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |
| `FINSIGHT_SMALL_PROVIDER` / `_MODEL` | `ollama` / `llama3.2` | Small tier |
| `FINSIGHT_STRONG_PROVIDER` / `_MODEL` | `ollama` / `llama3.1:8b` | Strong tier (`groq` supported) |
| `FINSIGHT_GROQ_API_KEY` | – | Groq free-tier key |
| `FINSIGHT_EMBED_MODEL` | `nomic-embed-text` | Embeddings |
| `FINSIGHT_CHUNK_SIZE` / `_OVERLAP` | `900` / `150` | Chunking |
| `FINSIGHT_TOP_K_FINAL` | `5` | Chunks sent to the LLM |
| `FINSIGHT_RERANKER_ENABLED` | `true` | Cross-encoder re-ranking |
| `FINSIGHT_CACHE_THRESHOLD` / `_TTL_S` | `0.95` / `86400` | Semantic cache |
| `FINSIGHT_PII_MASKING` / `FINSIGHT_INJECTION_BLOCKING` | `true` | Guardrails |
| `FINSIGHT_API_KEY` | empty | Require `X-API-Key` when set |
| `FINSIGHT_LLM_TIMEOUT_S` | `300` | Raise on slow CPUs |

Never commit `.env`. It is already git-ignored.

---

## 10. Troubleshooting

| Problem | Fix |
| --- | --- |
| Almost every test fails | Expected at the start: each failure is a TODO you have not implemented yet |
| `NotImplementedError: W1: ...` or HTTP 501 | That function is your next TODO |
| `Ollama call failed ... Connection refused` | Start Ollama (`ollama serve`, or open the Ollama app) |
| Answers are very slow (no GPU) | Use the free Groq tier for the strong model (see 3.3) |
| `LLM backend unavailable ... timed out` | Set `FINSIGHT_LLM_TIMEOUT_S=600` in `.env`, or use Groq. Close other heavy apps during evaluation |
| API errors after running `scripts.ingest` while the API was up | Restart the API, and from now on ingest with `--api http://localhost:8000` |
| Docker container cannot reach Ollama | Keep `DOCKER_OLLAMA_URL=http://host.docker.internal:11434` (Linux: `http://172.17.0.1:11434`) |
| Scanned PDF has no text | `ocrmypdf input.pdf output.pdf` (free), then ingest the output |

---

## 11. License

© Learnsyte Learning Private Limited (Skillfyme). All rights reserved.
