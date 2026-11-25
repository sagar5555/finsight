"""Hybrid retrieval: dense (semantic) + BM25 (exact terms like 'GNPA', 'CRAR'),
fused with Reciprocal Rank Fusion, then optionally re-ranked by a cross-encoder.

Why hybrid? Financial questions mix meaning ("how healthy is the loan book") with
exact jargon/numbers ("Gross NPA FY25") - neither retriever alone handles both.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from finsight.retrieval.store import Hit

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """[W1] TODO - Reciprocal Rank Fusion.

    score(chunk) = sum over every list containing it of 1 / (k + rank), rank starting at 1.
      - Merge hits by chunk_id (a chunk found by BOTH retrievers must appear once).
      - Merge the per-stage `scores` dicts and add scores["rrf"] = fused score.
      - Return the hits sorted by fused score, highest first.
    """
    fused: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            entry = fused.get(hit.chunk_id)
            # TODO 1: if entry is None, create Hit(hit.chunk_id, hit.text, hit.metadata, 0.0, {}) and store it in fused.
            # TODO 2: add 1 / (k + rank) to entry.score and merge hit.scores into entry.scores.
    # TODO 3: set h.scores["rrf"] = h.score for every fused hit; return them sorted by score, highest first.
    raise NotImplementedError("W1: implement reciprocal_rank_fusion")


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception as exc:  # optional dependency
        log.info("Reranker disabled (%s). Install requirements-ml.txt to enable it.", exc)
        return None


class Reranker:
    def __init__(self, model_name: str, enabled: bool = True):
        self.model = _load_cross_encoder(model_name) if enabled else None

    @property
    def active(self) -> bool:
        return self.model is not None

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """[W2] TODO - Cross-encoder re-ranking.

        Score every (query, hit.text) pair with the cross-encoder, store it in hit.scores["rerank"]
        and hit.score, sort descending and return the top_k.
        """
        if not self.model or not hits:
            return hits[:top_k]
        scores = self.model.predict([(query, h.text) for h in hits])
        # TODO 1: for each (hit, score) pair: hit.scores["rerank"] = score and hit.score = score (as float).
        # TODO 2: return the hits sorted by score, highest first, cut to top_k.
        raise NotImplementedError("W2: implement cross-encoder re-ranking")
