"""Chroma vector store + BM25 keyword index over the same chunks.

Chroma runs embedded (in-process, persisted to a folder) for development and as
a server in Docker compose. We pass our own vectors (`embedding_function=None`),
so Chroma never downloads its default model and the embedder stays swappable.

The chunk list (JSONL) is the source of truth; both indexes are rebuilt from it.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bm25s
import chromadb
import chromadb.config

from provdesk.index.embed import Embedder
from provdesk.ingest.corpus import iter_texts
from provdesk.models import Chunk

COLLECTION = "provdesk-evidence"
WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumerics minus stop words. No stemming: names must stay exact."""
    return [t for t in WORD.findall(text.lower()) if t not in STOP]


class EmbedderMismatchError(RuntimeError):
    pass


class EvidenceStore:
    def __init__(self, embedder: Embedder, path: Path | None = None) -> None:
        settings = chromadb.config.Settings(anonymized_telemetry=False, allow_reset=True)
        self._client = (
            chromadb.PersistentClient(path=str(path), settings=settings)
            if path
            else chromadb.EphemeralClient(settings=settings)
        )
        self.embedder = embedder
        # Ephemeral Chroma clients share one in-memory system per process, so an
        # in-memory store gets its own collection name or it would see other stores' vectors.
        self.collection_name = COLLECTION if path else f"{COLLECTION}-{uuid.uuid4().hex[:8]}"
        self.chunks: dict[str, Chunk] = {}
        self._order: list[str] = []
        self._bm25: bm25s.BM25 | None = None
        self._collection = self._open_collection()
        stored = (self._collection.metadata or {}).get("embedder")
        if stored != embedder.name:
            raise EmbedderMismatchError(
                f"collection was built with {stored!r}, current embedder is {embedder.name!r}; "
                "run `provdesk ingest --rebuild`"
            )

    def _open_collection(self) -> Any:
        return self._client.get_or_create_collection(
            self.collection_name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedder": self.embedder.name},
        )

    # ---- building -------------------------------------------------------
    def add(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        texts = iter_texts(chunks)
        vectors = self.embedder.embed(texts)
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=texts,
            metadatas=[self._metadata(c) for c in chunks],
        )
        for chunk in chunks:
            if chunk.id not in self.chunks:
                self._order.append(chunk.id)
            self.chunks[chunk.id] = chunk
        self._bm25 = None
        return len(chunks)

    def restore(self, chunks: Sequence[Chunk]) -> None:
        """Re-register chunks whose vectors are already persisted in Chroma."""
        for chunk in chunks:
            if chunk.id not in self.chunks:
                self._order.append(chunk.id)
            self.chunks[chunk.id] = chunk
        self._bm25 = None

    @staticmethod
    def _metadata(chunk: Chunk) -> dict[str, Any]:
        # Chroma metadata values must be scalars (or lists of scalars); keep filters flat.
        return {
            "doc_id": chunk.doc_id,
            "kind": chunk.kind,
            "trust": chunk.trust,
            "jurisdiction": chunk.jurisdiction,
            "year": int(chunk.date[:4]),
            "flagged": bool(chunk.injection_flags),
        }

    def reset(self) -> None:
        """Drop every vector and chunk (used by `ingest --rebuild`)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._open_collection()
        self.chunks.clear()
        self._order.clear()
        self._bm25 = None

    # ---- querying -------------------------------------------------------
    def vector_search(
        self, query: str, k: int, where: dict[str, Any] | None = None
    ) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        vector = self.embedder.embed([query])[0]
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=min(k, len(self.chunks)),
            where=where,
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = (result.get("distances") or [[]])[0]
        # Ignore vectors whose chunk this process does not know (e.g. written by another
        # process after we loaded the chunk list) instead of failing the whole query.
        return [
            (i, 1.0 - float(d)) for i, d in zip(ids, distances, strict=True) if i in self.chunks
        ]

    def keyword_search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        if self._bm25 is None:
            corpus = [tokenize(t) for t in iter_texts(self.chunks[i] for i in self._order)]
            self._bm25 = bm25s.BM25(k1=1.2, b=0.75)
            self._bm25.index(corpus, show_progress=False)
        tokens = tokenize(query)
        if not tokens:
            return []
        docs, scores = self._bm25.retrieve(
            [tokens], k=min(k, len(self._order)), show_progress=False
        )
        return [
            (self._order[int(d)], float(s))
            for d, s in zip(docs[0], scores[0], strict=True)
            if float(s) > 0
        ]

    # ---- persistence of the chunk list -----------------------------------
    def save_chunks(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for chunk_id in self._order:
                fh.write(self.chunks[chunk_id].model_dump_json() + "\n")

    @staticmethod
    def read_chunks(path: Path) -> list[Chunk]:
        if not path.exists():
            return []
        return [Chunk.model_validate(json.loads(line)) for line in path.read_text().splitlines()]
