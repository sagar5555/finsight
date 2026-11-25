"""Text-similarity metrics for answer quality (Module 6, Session 10).

- rouge_l_f1:        ROUGE-L F1 (longest common subsequence) between the answer and a reference answer.
- answer_relevancy:  cosine similarity between question and answer embeddings - a RAGAS-style
                     signal that the answer actually addresses the question (no LLM call needed).

Both are dependency-free so they run in CI.
"""

from __future__ import annotations

import re

import numpy as np

_CITATION = re.compile(r"\[\d+\]")


def tokens(text: str) -> list[str]:
    """[W2] TODO - Tokens used by ROUGE-L. Financial figures stay whole.

    Example: "Net profit was ₹6,120 crore [1], up 18.4%." ->
             ["net", "profit", "was", "6,120", "crore", "up", "18.4%"]
    """
    text = _CITATION.sub(" ", text.lower().replace("₹", " "))
    # TODO: return the tokens of `text`: runs of letters/digits, keeping digit groups joined by "," or "."
    #       and a trailing "%" together (re.findall with a suitable regex).
    raise NotImplementedError("W2: implement tokens")


def lcs_length(a: list[str], b: list[str]) -> int:
    """[W2] TODO - length of the longest common subsequence of two token lists (dynamic programming)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    # TODO: for each token x in a, build a new row `cur` starting with 0: for each (j, y) in enumerate(b, start=1),
    #       cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]); then prev = cur.
    #       Return prev[-1].
    raise NotImplementedError("W2: implement lcs_length")


def rouge_l_f1(prediction: str, reference: str) -> float:
    """[W2] TODO - ROUGE-L F1 = harmonic mean of LCS/len(prediction) and LCS/len(reference),
    computed on tokens(...) of each text, rounded to 4 decimals; 0.0 when there is no overlap."""
    p, r = tokens(prediction), tokens(reference)
    lcs = lcs_length(p, r)
    # TODO: return 0.0 when lcs is 0; otherwise precision = lcs / len(p), recall = lcs / len(r),
    #       F1 = 2 * precision * recall / (precision + recall), rounded to 4 decimals.
    raise NotImplementedError("W2: implement rouge_l_f1")


def cosine(a: list[float], b: list[float]) -> float:
    """[W2] TODO - Cosine similarity of two vectors, rounded to 4 decimals; 0.0 if either vector is all zeros."""
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    # TODO: denominator = norm(va) * norm(vb); return round(dot(va, vb) / denominator, 4), or 0.0 when it is 0.
    raise NotImplementedError("W2: implement cosine")


def answer_relevancy(embedder, question: str, answer: str) -> float:
    """[W2] TODO - cosine(embedder.embed_query(question), embedder.embed_query(answer without [n] markers))."""
    raise NotImplementedError("W2: implement answer_relevancy")
