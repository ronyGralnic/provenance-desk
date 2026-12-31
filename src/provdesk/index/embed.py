"""Embedders: an offline feature-hashing embedder and a local Ollama embedder.

Both satisfy the same small protocol, so the store and the evals do not care
which one is active. The store records `embedder.name` in the collection metadata
and refuses to mix vectors from two embedders (a classic silent RAG bug).
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic bag of words + character trigrams, hashed into `dim` buckets.

    Not semantic: "owner" and "shareholder" share nothing. It exists so the whole
    pipeline, tests and CI run with no model download, and as the lexical baseline
    the evals compare real embeddings against.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        words = TOKEN.findall(text.lower())
        grams = [w[i : i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        return words + [f"#{g}" for g in grams]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OllamaEmbedder:
    """Embeddings from a local Ollama server (`POST /api/embed`).

    Local embeddings keep supplier documents on the analyst's machine, cost
    nothing per call, and avoid a second vendor. The price: you run a model server.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        client: httpx.Client | None = None,
        batch: int = 32,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=60.0)
        self.batch = batch
        self.name = f"ollama-{model}"
        self.dim = 0  # learned from the first response

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            part = texts[start : start + self.batch]
            response = self._client.post(
                f"{self.base_url}/api/embed", json={"model": self.model, "input": part}
            )
            response.raise_for_status()
            data = response.json()["embeddings"]
            if len(data) != len(part):
                raise RuntimeError("Ollama returned a different number of vectors than inputs")
            vectors.extend(data)
        if vectors:
            self.dim = len(vectors[0])
        return vectors


def make_embedder(kind: str, *, ollama_url: str = "", ollama_model: str = "") -> Embedder:
    if kind == "hash":
        return HashingEmbedder()
    if kind == "ollama":
        return OllamaEmbedder(ollama_model, ollama_url)
    raise ValueError(f"unknown embedder {kind!r}")
