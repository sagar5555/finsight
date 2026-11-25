"""Framework comparison experiment (Module 6, Session 5: LangChain & LCEL).

Rebuilds FinSight's hybrid retrieval with LangChain components and compares it with the
hand-built FinSight retriever on the golden set - same chunks, same embedding model:

  LangChain:  Chroma (OllamaEmbeddings) + BM25Retriever -> EnsembleRetriever (weighted RRF)
  FinSight:   Chroma + BM25 -> RRF (k=60) [-> optional cross-encoder]

Then answers one question with an LCEL chain:  ChatPromptTemplate | ChatOllama | StrOutputParser

Usage:
  pip install -r requirements-experiments.txt
  python -m experiments.langchain_baseline                 # retrieval comparison table
  python -m experiments.langchain_baseline --ask "What was Trivenza Bank's CRAR?"
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from finsight.config import get_settings
from finsight.ingestion.chunker import chunk_document
from finsight.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from finsight.rag.engine import FinSightEngine
from finsight.rag.prompts import SYSTEM_PROMPT

# Windows consoles/pipes may default to cp1252; never crash on ₹, ✅ or box characters.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

SAMPLE_DIR = Path("data/sample")
GOLDEN = Path("evaluation/golden_set.jsonl")
K = 5


def load_chunks_as_documents() -> list[Document]:
    """[W2] TODO - Use the SAME chunks as your own retriever, so the comparison is fair.

    For every supported file in SAMPLE_DIR (skip README files), chunk it with your chunk_document(...)
    (chunk_size / chunk_overlap from get_settings()) and wrap each chunk as
    Document(page_content=chunk.text, metadata=chunk.metadata, id=chunk.chunk_id).
    """
    s = get_settings()
    docs: list[Document] = []
    # TODO 1: for path in sorted(SAMPLE_DIR.iterdir()): keep supported files (SUPPORTED_EXTENSIONS) that are not README files.
    # TODO 2: for each chunk in chunk_document(load_document(path), s.chunk_size, s.chunk_overlap): docs.append(Document(...)).
    # TODO 3: return docs
    raise NotImplementedError("W2: implement load_chunks_as_documents")


def build_langchain_retriever(docs: list[Document], persist_dir: str) -> EnsembleRetriever:
    """[W2] TODO - Build the same hybrid retriever with LangChain (Module 6, Session 5).

    - OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_url)
    - Chroma.from_documents(docs, embeddings, collection_name="lc_baseline", persist_directory=persist_dir)
      and .as_retriever(search_kwargs={"k": settings.top_k_dense})
    - BM25Retriever.from_documents(docs, k=settings.top_k_sparse)
    - EnsembleRetriever(retrievers=[dense, sparse], weights=[0.5, 0.5])
    In your evaluation report: compare hit-rate/MRR with your own retriever and explain the differences
    (hint: does LangChain's OllamaEmbeddings add nomic's search_query:/search_document: prefixes?).
    """
    s = get_settings()
    embeddings = OllamaEmbeddings(model=s.embed_model, base_url=s.ollama_url)
    # TODO 1: dense = Chroma.from_documents(...).as_retriever(search_kwargs={"k": s.top_k_dense})
    # TODO 2: sparse = BM25Retriever.from_documents(docs, k=s.top_k_sparse)
    # TODO 3: return EnsembleRetriever(retrievers=[dense, sparse], weights=[0.5, 0.5])
    raise NotImplementedError("W2: implement build_langchain_retriever")


def rank_of(sources: list[str], expected: str) -> int | None:
    """[W2] TODO - 1-based position of `expected` in `sources`, or None if it is not there."""
    raise NotImplementedError("W2: implement rank_of")


def compare(retriever: EnsembleRetriever) -> None:
    """[W2] TODO - Compare both retrievers on the golden set and print the results.

    - engine = FinSightEngine(); ingest SAMPLE_DIR first if the store is empty.
    - Load GOLDEN (one JSON object per line); keep only cases that have an "expected_source".
    - For each case, get the top-K source file names from retriever.invoke(question) (metadata["source"])
      and from engine.retrieve(question, engine.embedder.embed_query(question)); compute rank_of(...) for each.
    - Print one row per case (id, LangChain rank, FinSight rank, question), then a summary table with
      hit_rate@K (share of cases found) and MRR (mean of 1/rank, 0 when not found) for both retrievers.
    Copy the summary table into docs/EVALUATION_REPORT.md.
    """
    engine = FinSightEngine()
    if engine.store.count() == 0:
        engine.ingest_directory(SAMPLE_DIR)
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = [c for c in cases if c.get("expected_source")]
    # TODO 1: for each case: top-K sources from retriever.invoke(question) and from engine.retrieve(...);
    #         rank_of(...) for both; print one row per case.
    # TODO 2: print hit_rate@K and MRR (statistics.mean of 1/rank, 0 when not found) for both retrievers.
    raise NotImplementedError("W2: implement compare")


def ask(retriever: EnsembleRetriever, question: str) -> None:
    """[W2] TODO - Answer `question` with an LCEL chain:  ChatPromptTemplate | ChatOllama | StrOutputParser.

    Reuse SYSTEM_PROMPT, format the top-K retrieved documents as numbered sources (same format as
    finsight.rag.prompts.format_sources) and print the chain's answer.
    """
    s = get_settings()
    llm = ChatOllama(model=s.small_model, base_url=s.ollama_url, temperature=s.temperature)
    # TODO 1: prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "...{sources}...{question}...")])
    # TODO 2: chain = prompt | llm | StrOutputParser()   (this is LCEL)
    # TODO 3: docs = retriever.invoke(question)[:K]; number them as sources;
    #         print(chain.invoke({"sources": ..., "question": ...}))
    raise NotImplementedError("W2: implement the LCEL chain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ask", help="Answer this question with an LCEL chain instead of running the comparison")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        retriever = build_langchain_retriever(load_chunks_as_documents(), tmp)
        ask(retriever, args.ask) if args.ask else compare(retriever)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:  # a TODO this command needs is not done yet
        print(
            f"\nThis command needs a TODO you have not implemented yet: {exc}\n"
            "Implement it, then try again. See your progress with: python -m scripts.progress"
        )
        sys.exit(1)
