"""FinSight query engine - the full RAG flow in one place.

question
  -> injection guardrail -> PII masking
  -> embed -> semantic cache lookup ............................ (hit: return)
  -> hybrid retrieval (dense + BM25 -> RRF) -> cross-encoder rerank
  -> model router (small vs strong) -> grounded generation
  -> citation validation (1 self-correction retry) -> PII mask + advice disclaimer
  -> cache store -> metrics
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from finsight.analytics.entities import extract_entities
from finsight.cache.semantic_cache import SemanticCache
from finsight.config import Settings, get_settings
from finsight.guardrails import pii, policy
from finsight.ingestion.chunker import chunk_document
from finsight.ingestion.loaders import SUPPORTED_EXTENSIONS, doc_id_for, load_document
from finsight.llm.providers import Embedder, LLMError, OllamaEmbedder, build_chat_model
from finsight.llm.router import ModelRouter, score_complexity
from finsight.observability import metrics as M
from finsight.rag.prompts import PROMPT_VERSION, build_messages, build_rewrite_messages
from finsight.retrieval.hybrid import Reranker, reciprocal_rank_fusion
from finsight.retrieval.store import VectorStore

log = logging.getLogger(__name__)

NOT_FOUND = "I could not find this in the provided documents."


class GuardrailViolation(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    source: str
    page: int
    section: str
    snippet: str
    scores: dict


@dataclass
class QueryResult:
    answer: str
    citations: list[Citation]
    grounded: bool
    model: str = ""
    tier: str = ""
    route_reasons: list[str] = field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = None
    pii_masked: dict = field(default_factory=dict)
    advice_disclaimer: bool = False
    latency_ms: int = 0
    tokens: dict = field(default_factory=dict)
    rewritten_question: str | None = None
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


class FinSightEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        router: ModelRouter | None = None,
        store: VectorStore | None = None,
        cache: SemanticCache | None = None,
        reranker: Reranker | None = None,
    ):
        """[W1] TODO - Wire the engine's components together.

        Every argument is optional: use the one passed in (the tests pass fakes), otherwise build the default.
          - self.s        = settings or get_settings()
          - self.embedder = embedder or OllamaEmbedder(self.s.embed_model, self.s.ollama_url)
          - self.router   = router or ModelRouter(small, strong), each model created with
                            build_chat_model(<provider>, <model>, self.s) from the small_/strong_ settings
          - self.store    = store or VectorStore(self.s.chroma_dir, self.s.collection)
          - self.cache    = cache or SemanticCache(self.s.cache_db, self.s.cache_threshold, self.s.cache_ttl_s)
          - self.reranker = reranker or Reranker(self.s.reranker_model, self.s.reranker_enabled)
        Finally publish the index size: M.INDEXED_CHUNKS.set(self.store.count()).
        The API, the UI and the evaluation harness use these attribute names.
        """
        self.s = settings or get_settings()
        self.embedder = embedder or OllamaEmbedder(self.s.embed_model, self.s.ollama_url)
        # TODO 1: self.router = router or ModelRouter(small model, strong model) - build each model with
        #         build_chat_model(self.s.small_provider, self.s.small_model, self.s) and the strong_ equivalents.
        # TODO 2: self.store, self.cache and self.reranker - use the argument or build the default (see above).
        # TODO 3: M.INDEXED_CHUNKS.set(self.store.count())
        raise NotImplementedError("W1: implement FinSightEngine.__init__")

    # ------------------------------------------------------------------ ingestion
    def ingest_file(self, path: Path) -> dict:
        """[W1] TODO - Index one file (used by POST /v1/documents and scripts.ingest).

        1. doc = load_document(path); chunks = chunk_document(doc, chunk_size, chunk_overlap from self.s).
           No chunks -> raise ValueError(f"{path.name}: no indexable text found")  (the API turns it into HTTP 422).
        2. Re-ingesting must REPLACE a document, never duplicate it: delete its old chunks first.
        3. Embed all chunk texts with self.embedder.embed_documents(...) and upsert them into the store.
        4. Clear the semantic cache - cached answers may be wrong once the documents change.
        5. Update M.INDEXED_CHUNKS.
        6. Return {"doc_id", "title", "source", "pages", "chunks", "tables": <number of table chunks>,
           "entities_sample": the first 15 extract_entities(...) results on the first 20,000 characters}.
        """
        doc = load_document(path)
        chunks = chunk_document(doc, self.s.chunk_size, self.s.chunk_overlap)
        if not chunks:
            raise ValueError(f"{path.name}: no indexable text found")
        # TODO 1: delete the document's old chunks (self.store.delete_document) - re-ingest must replace, not duplicate.
        # TODO 2: embeddings = self.embedder.embed_documents([c.text for c in chunks]); self.store.upsert(chunks, embeddings)
        # TODO 3: self.cache.clear() and M.INDEXED_CHUNKS.set(self.store.count())
        # TODO 4: return the summary dict described above.
        raise NotImplementedError("W1: implement ingest_file")

    def ingest_directory(self, directory: Path, skip_existing: bool = False) -> list[dict]:
        """[W1] TODO - Ingest every supported file under `directory` (recursively, in sorted order).

        - Only files whose suffix is in SUPPORTED_EXTENSIONS; skip files whose name starts with "README".
        - skip_existing=True makes it resumable: skip documents whose doc_id_for(path) is already in
          self.store.documents(), so an interrupted run (e.g. a pod restart) completes on the next attempt.
        - Return the list of ingest_file(...) results.
        """
        existing = {d["doc_id"] for d in self.store.documents()} if skip_existing else set()
        results: list[dict] = []
        # TODO 1: for path in sorted(directory.rglob("*")): keep files whose suffix (lower-case) is in SUPPORTED_EXTENSIONS
        #         and whose name does not start with "README"; skip them when doc_id_for(path) is in `existing`.
        # TODO 2: log.info("Ingesting %s", path); results.append(self.ingest_file(path)); finally return results.
        raise NotImplementedError("W1: implement ingest_directory")

    def delete_document(self, doc_id: str) -> int:
        """[W1] TODO - Delete a document from the store, clear the cache, update M.INDEXED_CHUNKS.

        Return the number of chunks removed (0 when the document does not exist - the API then returns 404).
        """
        raise NotImplementedError("W1: implement delete_document")

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, query_embedding: list[float], doc_ids: list[str] | None = None):
        """[W1] TODO - Hybrid retrieval.

        dense_search (top_k_dense) + sparse_search (top_k_sparse) -> reciprocal_rank_fusion (rrf_k)
        -> reranker.rerank on the first top_k_dense fused hits -> return top_k_final hits.
        All k values are in self.s (Settings).
        """
        dense = self.store.dense_search(query_embedding, self.s.top_k_dense, doc_ids)
        # TODO 1: sparse = self.store.sparse_search(question, self.s.top_k_sparse, doc_ids)
        # TODO 2: fused = reciprocal_rank_fusion([dense, sparse], k=self.s.rrf_k)
        # TODO 3: return self.reranker.rerank(question, fused[: self.s.top_k_dense], self.s.top_k_final)
        raise NotImplementedError("W1: implement retrieve")

    # ------------------------------------------------------------------ memory
    def rewrite_query(self, question: str, history: list[dict] | None) -> str:
        """[W2] TODO - Conversation memory + query rewriting (Module 6, Sessions 4 & 6).

        Turn a follow-up such as "And in Q1 FY2025-26?" into a standalone question.
          - No history -> return the question unchanged (and make NO LLM call).
          - Otherwise call the SMALL tier with build_rewrite_messages(question, history), temperature 0.
          - Use the first line of the reply, stripped of quotes. If it is empty or longer than 500 characters,
            or the LLM call raises LLMError, return the original question.
        """
        if not history:
            return question
        # TODO 1: resp, _ = self.router.chat("small", build_rewrite_messages(question, history), temperature=0.0)
        #         - return `question` if it raises LLMError.
        # TODO 2: rewritten = the first line of resp.text, stripped of spaces and quotes.
        # TODO 3: return `question` if rewritten is empty or longer than 500 characters, else return rewritten.
        raise NotImplementedError("W2: implement rewrite_query")

    # ------------------------------------------------------------------ query
    def query(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        use_cache: bool = True,
        force_tier: str | None = None,
        history: list[dict] | None = None,
    ) -> QueryResult:
        """Answer a question. Build it in two steps:

        [W1] TODO - minimum viable RAG:
          1. q_emb = self.embedder.embed_query(question)
          2. hits = self.retrieve(question, q_emb, doc_ids); if no hits -> return QueryResult(answer=NOT_FOUND, ...)
          3. resp, tier = self.router.chat("small", build_messages(question, hits), temperature=self.s.temperature)
          4. Return QueryResult with the answer and a Citation for every retrieved hit.

        [W2] TODO - make it production-grade (tests/test_engine.py describes every behaviour):
          a. Input guardrails: if self.s.injection_blocking and policy.detect_injection(...).blocked
             -> M.GUARDRAIL.labels("prompt_injection").inc() and raise GuardrailViolation("prompt_injection", ...)
             PII-mask the question (pii.mask_pii) BEFORE embedding it or sending it to any LLM.
          b. Memory: PII-mask every history turn too, then q = self.rewrite_query(masked_question, history).
             Set result.rewritten_question when q differs from the masked question. Use q from here on.
          c. Semantic cache: lookup with scope=",".join(sorted(doc_ids or [])); on hit return the cached
             QueryResult with cache_hit=True (rebuild Citation objects from dicts). Count hits/misses in M.CACHE.
          d. Routing: decision = score_complexity(q); tier = force_tier or decision.tier; M.ROUTE.labels(tier).inc()
          e. Refusal escalation: if the SMALL tier refuses, ask the strong tier once before answering NOT_FOUND
             (add a route reason containing "escalated").
          f. Grounding: report = policy.validate_citations(resp.text, len(hits)). If not grounded, retry ONCE on the
             "strong" tier with build_messages(..., retry=True). Strip invalid citations; if refused, answer = NOT_FOUND;
             if still ungrounded, M.UNGROUNDED.inc() and append a visible "could not be fully verified" warning.
          g. Output guardrails: PII-mask the answer; if policy.is_advice_request(q) append policy.DISCLAIMER.
          h. Only include citations whose number was actually cited. Fill model, tier, route_reasons, tokens,
             pii_masked, advice_disclaimer, rewritten_question, latency_ms.
          i. Store grounded answers in the cache. Record M.LLM_LATENCY, M.LLM_TOKENS and M.QUERY_LATENCY.
        """
        start = time.perf_counter()
        question = question.strip()
        # TODO [W2] a-b: guardrails and memory (see the steps above) - they come BEFORE the embedding.
        # TODO [W1] 1: q_emb = self.embedder.embed_query(question)
        # TODO [W2] c: semantic cache lookup
        # TODO [W1] 2: hits = self.retrieve(...); no hits -> return QueryResult(answer=NOT_FOUND, citations=[], grounded=True)
        # TODO [W2] d-e: routing and refusal escalation      [W1] 3: resp, tier = self.router.chat("small", ...)
        # TODO [W2] f-i: grounding, output guardrails, cache store, metrics
        # TODO [W1] 4: build the Citation list and return the QueryResult
        #             (latency_ms = int((time.perf_counter() - start) * 1000))
        raise NotImplementedError("W1/W2: implement query")
