import json
import math
from pathlib import Path

import httpx
import pytest

from provdesk.index.embed import HashingEmbedder, OllamaEmbedder, make_embedder
from provdesk.index.retrieve import Filters, Retriever, rrf
from provdesk.index.store import EmbedderMismatchError, EvidenceStore, tokenize
from provdesk.models import Chunk


def chunk(
    cid: str,
    text: str,
    kind: str = "registry",
    trust: str = "official",
    entities: list[str] | None = None,
    flags: list[str] | None = None,
) -> Chunk:
    return Chunk(
        id=cid,
        doc_id=cid.split("#")[0],
        title=cid.split("#")[0],
        section="s",
        text=text,
        kind=kind,
        date="2025-01-01",
        jurisdiction="CZ",
        entities=entities or [],
        trust=trust,
        source="test",  # type: ignore[arg-type]
        injection_flags=flags or [],
    )


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(dim=64)
    a, b = e.embed(["ferrovanadium smelter", "ferrovanadium smelter"])
    assert a == b
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)
    assert e.name == "hash-64"


def test_ollama_embedder_batches_and_checks_counts() -> None:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(body["input"])})

    e = OllamaEmbedder(
        "embeddinggemma",
        "http://ollama:11434",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        batch=2,
    )
    vectors = e.embed(["a", "b", "c"])
    assert len(vectors) == 3 and e.dim == 3
    assert [len(c["input"]) for c in calls] == [2, 1]  # type: ignore[arg-type]
    assert calls[0]["model"] == "embeddinggemma"


def test_ollama_embedder_rejects_wrong_count() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]}))
    )
    with pytest.raises(RuntimeError, match="different number"):
        OllamaEmbedder("m", client=client).embed(["a", "b"])


def test_make_embedder() -> None:
    assert make_embedder("hash").name == "hash-512"
    assert make_embedder("ollama", ollama_url="http://x", ollama_model="m").name == "ollama-m"
    with pytest.raises(ValueError):
        make_embedder("nope")


def test_tokenize_keeps_names_drops_stopwords() -> None:
    assert tokenize("The owner of Corvid Holding Ltd") == ["owner", "corvid", "holding", "ltd"]


def test_store_search_save_restore_and_reset(tmp_path: Path) -> None:
    store = EvidenceStore(HashingEmbedder(), tmp_path / "chroma")
    assert store.vector_search("x", 3) == [] and store.keyword_search("x", 3) == []
    store.add(
        [
            chunk("a#0", "Corvid Holding owns the Czech smelter"),
            chunk("b#0", "Nickel prices fell in 2024", kind="news"),
        ]
    )
    assert store.keyword_search("Corvid", 5)[0][0] == "a#0"
    assert store.vector_search("Czech smelter owner", 1)[0][0] == "a#0"
    assert [i for i, _ in store.vector_search("prices", 5, {"kind": "news"})] == ["b#0"]
    store.save_chunks(tmp_path / "chunks.jsonl")
    again = EvidenceStore(HashingEmbedder(), tmp_path / "chroma")
    again.restore(EvidenceStore.read_chunks(tmp_path / "chunks.jsonl"))
    assert again.keyword_search("nickel", 1)[0][0] == "b#0"
    again.reset()
    assert again.chunks == {} and again.vector_search("x", 1) == []
    assert EvidenceStore.read_chunks(tmp_path / "missing.jsonl") == []


def test_store_refuses_a_different_embedder(tmp_path: Path) -> None:
    EvidenceStore(HashingEmbedder(64), tmp_path / "c").add([chunk("a#0", "text")])
    with pytest.raises(EmbedderMismatchError, match="hash-64"):
        EvidenceStore(HashingEmbedder(128), tmp_path / "c")


def test_rrf_sums_reciprocal_ranks() -> None:
    scores = rrf([["a", "b"], ["b", "c"]], k=60)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert max(scores, key=scores.__getitem__) == "b"


def test_filters_to_chroma_where() -> None:
    assert Filters().chroma_where() is None
    assert Filters(kinds=("news",)).chroma_where() == {"kind": {"$in": ["news"]}}
    where = Filters(trust=("official",), min_year=2025, exclude_flagged=True).chroma_where()
    assert where == {
        "$and": [{"trust": {"$in": ["official"]}}, {"year": {"$gte": 2025}}, {"flagged": False}]
    }


def test_retriever_modes_filters_and_graph_boost(tmp_path: Path) -> None:
    store = EvidenceStore(HashingEmbedder(), tmp_path / "c")
    store.add(
        [
            chunk(
                "reg#0",
                "Corvid Holding Ltd is the sole shareholder of the smelter",
                entities=["ae-corvid"],
            ),
            chunk(
                "sup#0",
                "The supplier declares German origin for the smelter output",
                kind="supplier",
                trust="supplier",
                flags=["instruction:override"],
            ),
            chunk("gen#0", "Smelter output is ferrovanadium for steelmakers", kind="guide"),
        ]
    )
    r = Retriever(store)
    for mode in ("bm25", "vector", "hybrid", "hybrid_graph"):
        assert r.search("smelter shareholder", k=3, mode=mode)  # type: ignore[arg-type]
    only_guides = r.search("smelter", k=3, filters=Filters(kinds=("guide",)))
    assert [e.id for e in only_guides] == ["gen#0"]
    clean = r.search("smelter", k=3, filters=Filters(exclude_flagged=True))
    assert "sup#0" not in {e.id for e in clean}
    boosted = r.search("smelter", k=3, focus_terms=["Corvid Holding"], focus_entities=["ae-corvid"])
    assert boosted[0].id == "reg#0" and "Corvid Holding" in boosted[0].why
    old = r.search("smelter", k=3, filters=Filters(min_year=2030))
    assert old == []
