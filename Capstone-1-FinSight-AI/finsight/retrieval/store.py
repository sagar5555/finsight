"""Chroma vector store + BM25 keyword index.

Chroma is the single source of truth (vectors, text, metadata). The BM25 index is
rebuilt from Chroma in memory, which keeps both indexes consistent with zero
extra infrastructure.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from finsight.ingestion.chunker import Chunk

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "for",
    "is",
    "was",
    "what",
    "how",
    "did",
    "does",
    "by",
    "with",
    "as",
    "at",
    "its",
    "it",
    "be",
    "are",
    "were",
    "from",
    "that",
    "this",
    "which",
    "their",
}


def tokenize(text: str) -> list[str]:
    """[W1] TODO - Tokenizer for BM25: lower-case alphanumeric tokens (decimals kept together), no STOPWORDS.

    Example: "What was the CRAR in FY25?" -> ["crar", "fy25"]
    """
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    # TODO: return the words that are not in STOPWORDS.
    raise NotImplementedError("W1: implement tokenize")


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    score: float = 0.0
    scores: dict = field(default_factory=dict)  # per-stage scores for explainability


class VectorStore:
    def __init__(self, persist_dir: Path, collection: str):
        """[W1] TODO - Open the vector store (Module 6, Session 3: vector databases).

        Chroma keeps vectors, text and metadata on disk; BM25 is rebuilt in memory from Chroma.
        The API serves requests from several threads, so every Chroma access goes through self._lock.
        """
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        # TODO 1: self._col = the collection named `collection`, created if missing, with cosine distance
        #         (get_or_create_collection(..., metadata={"hnsw:space": "cosine"})).
        # TODO 2: self._lock = threading.Lock(); BM25 state: self._bm25 = None and empty lists
        #         self._bm25_ids, self._bm25_docs, self._bm25_meta.
        # TODO 3: build the BM25 index from what is already stored: self._rebuild_bm25().
        raise NotImplementedError("W1: implement VectorStore.__init__")

    # ---- writes ---------------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """[W1] TODO - Add or replace chunks, then rebuild the BM25 index so keyword search sees them."""
        ids = [c.chunk_id for c in chunks]
        # TODO 1: under self._lock: self._col.upsert(ids=ids, embeddings=embeddings,
        #         documents=<chunk texts>, metadatas=<chunk metadata>).
        # TODO 2: self._rebuild_bm25().
        raise NotImplementedError("W1: implement VectorStore.upsert")

    def delete_document(self, doc_id: str) -> int:
        """[W1] TODO - Remove every chunk of one document; return how many chunks were removed."""
        with self._lock:
            ids = self._col.get(where={"doc_id": doc_id})["ids"]
            # TODO 1: if ids is not empty, delete them with self._col.delete(ids=ids).
        # TODO 2: rebuild the BM25 index and return len(ids).
        raise NotImplementedError("W1: implement VectorStore.delete_document")

    def _rebuild_bm25(self) -> None:
        """[W1] TODO - Rebuild the in-memory BM25 index from everything stored in Chroma."""
        with self._lock:
            data = self._col.get(include=["documents", "metadatas"])
            # TODO 1: self._bm25_ids = data["ids"]; self._bm25_docs / self._bm25_meta = data["documents"] /
            #         data["metadatas"] (use `or []` - Chroma returns None when empty).
            # TODO 2: self._bm25 = BM25Okapi([tokenize(d) for d in self._bm25_docs]) or None when there are no documents.
        raise NotImplementedError("W1: implement VectorStore._rebuild_bm25")

    # ---- reads ------------------------------------------------------------------------
    def count(self) -> int:
        """[W1] TODO - Number of chunks in the collection (Chroma collections have a count() method)."""
        raise NotImplementedError("W1: implement VectorStore.count")

    def documents(self) -> list[dict]:
        """[W1] TODO - One summary per indexed document (used by GET /v1/documents and the UI).

        Return a list sorted by title of {"doc_id", "title", "source", "chunks": <count>, "pages": <distinct pages>}.
        """
        docs: dict[str, dict] = {}
        # TODO 1: for each meta in self._bm25_meta: d = docs.setdefault(meta["doc_id"], {"doc_id": ..., "title": ...,
        #         "source": ..., "chunks": 0, "pages": set()}); d["chunks"] += 1; d["pages"].add(meta["page"]).
        # TODO 2: return the values sorted by title, with "pages" replaced by len(pages).
        raise NotImplementedError("W1: implement VectorStore.documents")

    def dense_search(self, query_embedding: list[float], k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        """[W1] TODO - Semantic search with Chroma (Module 6, Session 3: vector databases).

        Chroma returns cosine *distance*; convert to similarity = 1 - distance.
        Return Hit(chunk_id, text, metadata, score=similarity, scores={"dense": similarity}).
        """
        if self.count() == 0:
            return []
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        # TODO 1: res = self._col.query(query_embeddings=[query_embedding], n_results=min(k, self.count()), where=where)
        # TODO 2: res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0] are parallel lists:
        #         build one Hit per result with similarity = 1 - distance, and return the list.
        raise NotImplementedError("W1: implement dense_search")

    def sparse_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        """[W1] TODO - BM25 keyword search (Module 6, Session 4: hybrid retrieval).

        Return the top-k chunks with score > 0, honouring the optional doc_ids filter, with scores={"bm25": score}.
        """
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # TODO 1: walk through `order`: stop when the score is <= 0 or you already have k hits;
        #         skip chunks whose self._bm25_meta[i]["doc_id"] is not in doc_ids (when doc_ids is given).
        # TODO 2: build Hit(self._bm25_ids[i], self._bm25_docs[i], self._bm25_meta[i], score, {"bm25": score}).
        raise NotImplementedError("W1: implement sparse_search")
