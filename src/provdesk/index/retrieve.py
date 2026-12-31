"""Hybrid retrieval: BM25 + vectors fused with Reciprocal Rank Fusion, then a
graph-aware rerank.

Why RRF: BM25 scores and cosine similarities live on different scales; RRF only
uses ranks (score = sum 1/(k + rank)), so no weight tuning per corpus.

Why a graph-aware rerank instead of a cross-encoder: the question an analyst
asks is about *one company*. The ownership graph already knows that company's
aliases and its neighbours, so a passage that names them is very likely relevant.
This is cheap, explainable ("boosted: mentions Corvid Holding"), and measured in
the evals against plain hybrid.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from provdesk.index.store import EvidenceStore, tokenize
from provdesk.models import Evidence

Mode = Literal["bm25", "vector", "hybrid", "hybrid_graph"]
# A tie-breaker, not a filter: RRF scores of neighbouring ranks differ by only a few
# percent, so a strong prior would bury the best passage under a weaker official one.
TRUST_PRIOR = {"official": 1.0, "third_party": 0.99, "upload": 0.98, "supplier": 0.97}
RRF_K = 60


@dataclass(frozen=True)
class Filters:
    kinds: tuple[str, ...] = ()
    trust: tuple[str, ...] = ()
    min_year: int | None = None
    exclude_flagged: bool = False

    def chroma_where(self) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if self.kinds:
            clauses.append({"kind": {"$in": list(self.kinds)}})
        if self.trust:
            clauses.append({"trust": {"$in": list(self.trust)}})
        if self.min_year is not None:
            clauses.append({"year": {"$gte": self.min_year}})
        if self.exclude_flagged:
            clauses.append({"flagged": False})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return dict(scores)


class Retriever:
    def __init__(self, store: EvidenceStore) -> None:
        self.store = store

    def _passes(self, chunk_id: str, filters: Filters) -> bool:
        chunk = self.store.chunks[chunk_id]
        if filters.kinds and chunk.kind not in filters.kinds:
            return False
        if filters.trust and chunk.trust not in filters.trust:
            return False
        if filters.min_year is not None and int(chunk.date[:4]) < filters.min_year:
            return False
        return not (filters.exclude_flagged and chunk.injection_flags)

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        mode: Mode = "hybrid_graph",
        filters: Filters | None = None,
        focus_terms: list[str] | None = None,
        focus_entities: list[str] | None = None,
        pool: int = 30,
    ) -> list[Evidence]:
        filters = filters or Filters()
        # BM25 has no native filter, so filter its candidates in Python.
        keyword = [
            cid for cid, _ in self.store.keyword_search(query, pool) if self._passes(cid, filters)
        ]
        vector = [cid for cid, _ in self.store.vector_search(query, pool, filters.chroma_where())]
        if mode == "bm25":
            fused = {cid: 1.0 / (RRF_K + r) for r, cid in enumerate(keyword, start=1)}
        elif mode == "vector":
            fused = {cid: 1.0 / (RRF_K + r) for r, cid in enumerate(vector, start=1)}
        else:
            fused = rrf([keyword, vector])

        why: dict[str, str] = {}
        if mode == "hybrid_graph":
            fused, why = self._graph_rerank(fused, focus_terms or [], focus_entities or [])

        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [
            Evidence(
                chunk=self.store.chunks[cid], score=round(score, 6), rank=i, why=why.get(cid, "")
            )
            for i, (cid, score) in enumerate(ranked, start=1)
        ]

    def _graph_rerank(
        self, fused: dict[str, float], terms: list[str], entities: list[str]
    ) -> tuple[dict[str, float], dict[str, str]]:
        term_tokens = [set(tokenize(t)) for t in terms if tokenize(t)]
        out: dict[str, float] = {}
        why: dict[str, str] = {}
        for cid, score in fused.items():
            chunk = self.store.chunks[cid]
            text_tokens = set(tokenize(chunk.header() + " " + chunk.text))
            hits = [t for t, toks in zip(terms, term_tokens, strict=False) if toks <= text_tokens]
            tagged = [e for e in entities if e in chunk.entities]
            boost = 1.0 + 0.5 * min(len(hits), 2) + 0.25 * min(len(tagged), 2)
            out[cid] = score * boost * TRUST_PRIOR.get(chunk.trust, 0.95)
            if hits or tagged:
                why[cid] = "mentions " + ", ".join(sorted(set(hits)) or tagged)
        return out, why
