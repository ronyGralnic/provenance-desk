"""`Desk`: one object that owns every data service (store, graph, lists, trade).

API, MCP, CLI, agents and evals all build a Desk; nobody else opens files.
That gives one place to decide "offline or live" and one object to fake in tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

from provdesk.config import Settings
from provdesk.graph.ownership import OwnershipGraph
from provdesk.index.embed import Embedder, make_embedder
from provdesk.index.retrieve import Retriever
from provdesk.index.store import EvidenceStore
from provdesk.ingest.corpus import load_corpus
from provdesk.screening.sanctions import LocalSanctionsList, OpenSanctionsClient
from provdesk.trade.analytics import TradeData

AS_OF = date(2026, 12, 21)  # demo data is frozen at this date; live mode uses today()


@dataclass
class Desk:
    settings: Settings
    as_of: date = AS_OF
    persist: bool = False

    @cached_property
    def embedder(self) -> Embedder:
        return make_embedder(
            self.settings.embedder,
            ollama_url=self.settings.ollama_url,
            ollama_model=self.settings.ollama_embed_model,
        )

    @cached_property
    def store(self) -> EvidenceStore:
        path: Path | None = self.settings.chroma_dir if self.persist else None
        store = EvidenceStore(self.embedder, path)
        saved = EvidenceStore.read_chunks(self.settings.chunks_path) if self.persist else []
        if saved:
            # Vectors are already in Chroma; restore the chunk list for BM25 and lookups.
            store.restore(saved)
        else:
            store.add(load_corpus(self.settings.data_dir / "corpus"))
            if self.persist:
                store.save_chunks(self.settings.chunks_path)
        return store

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.store)

    @cached_property
    def sanctions(self) -> LocalSanctionsList:
        return LocalSanctionsList.load(self.settings.data_dir / "sanctions" / "targets.json")

    @cached_property
    def opensanctions(self) -> OpenSanctionsClient | None:
        key = self.settings.opensanctions_api_key
        return OpenSanctionsClient(key) if key else None

    @cached_property
    def graph(self) -> OwnershipGraph:
        return OwnershipGraph.load(self.settings.data_dir, self.sanctions, self.as_of)

    @cached_property
    def trade(self) -> TradeData:
        return TradeData(self.settings.data_dir)

    def person_names(self) -> list[str]:
        """Names and aliases of natural persons in the registry (for pseudonymisation)."""
        names: list[str] = []
        for _, data in self.graph.g.nodes(data=True):
            if data.get("schema") == "Person":
                names.extend([data["name"], *data.get("aliases", [])])
        return names

    def chain_countries(self, entity_id: str) -> set[str]:
        """Countries of the subject and of its suppliers up to two steps upstream."""
        g = self.graph
        countries = {str(g.node(entity_id).get("country", ""))}
        frontier = [entity_id]
        for _ in range(2):
            nxt = []
            for node in frontier:
                for e in g.edges(node, "supply", "in"):
                    countries.add(str(g.node(e["source"]).get("country", "")))
                    nxt.append(e["source"])
            frontier = nxt
        return countries - {""}
