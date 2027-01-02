"""Ownership / people / supply graph and the rules that turn paths into findings.

Why a graph and not just RAG: "is this supplier owned 50% or more by blocked
persons, directly or indirectly, in aggregate?" is arithmetic over a chain of
shareholdings. A language model reading passages gets this wrong; a graph walk
gets it right and can show its work (the path). The LLM's job is to explain and
weigh the findings, not to compute them.

Every edge carries `start`/`end` dates, so questions are asked "as of" a date:
Ferrum Group SA owned the Czech smelter until 2024-03-20 - a *historical* link
that matters as a red flag but not for the 50% rule today.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import networkx as nx

from provdesk.models import GraphFinding
from provdesk.screening.names import normalize, score_names
from provdesk.screening.sanctions import LocalSanctionsList

WESTERN = ("US-OFAC", "UK-OFSI", "EU")
MASS_REGISTRATION = 100
RECENT_YEARS = 3


@dataclass(frozen=True)
class Listing:
    target_id: str
    programs: tuple[str, ...]

    @property
    def western(self) -> bool:
        return any(p.split(":")[0] in WESTERN for p in self.programs)

    def authorities(self) -> set[str]:
        return {p.split(":")[0] for p in self.programs}


def _d(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


class OwnershipGraph:
    def __init__(
        self, registry: dict[str, Any], sanctions: LocalSanctionsList, as_of: date
    ) -> None:
        self.as_of = as_of
        self.g: nx.MultiDiGraph = nx.MultiDiGraph()
        self.sanctions = sanctions
        for e in registry["entities"]:
            self.g.add_node(e["id"], **e)
        for r in registry["relations"]:
            self.g.add_edge(r["source"], r["target"], key=r["id"], **r)
        self.listings = self._link_sanctions()
        self.blocked = {a: self._blocked(a) for a in WESTERN}

    @classmethod
    def load(
        cls, data_dir: Path, sanctions: LocalSanctionsList, as_of: date | None = None
    ) -> OwnershipGraph:
        registry = json.loads((data_dir / "registry" / "entities.json").read_text(encoding="utf-8"))
        return cls(registry, sanctions, as_of or date.today())

    # ---- basic accessors ---------------------------------------------------
    def name(self, node: str) -> str:
        return str(self.g.nodes[node].get("name", node)) if node in self.g else node

    def node(self, node: str) -> dict[str, Any]:
        return dict(self.g.nodes[node])

    def current(self, edge: dict[str, Any]) -> bool:
        start, end = _d(edge.get("start")), _d(edge.get("end"))
        return (start is None or start <= self.as_of) and (end is None or end > self.as_of)

    def edges(self, node: str, kind: str, direction: str = "out") -> list[dict[str, Any]]:
        it = (
            self.g.out_edges(node, data=True)
            if direction == "out"
            else self.g.in_edges(node, data=True)
        )
        return [d for _, _, d in it if d["type"] == kind]

    # ---- sanctions linkage ----------------------------------------------------
    def _link_sanctions(self) -> dict[str, Listing]:
        """Link registry nodes to list entries: near-exact name AND same country.

        Registry-to-list linkage must be strict (0.95 + country) because a wrong
        link here poisons every downstream finding.
        """
        links: dict[str, Listing] = {}
        for node, data in self.g.nodes(data=True):
            if data.get("schema") == "Address":
                continue
            hits = self.sanctions.screen(
                data["name"], data.get("country"), schema=data.get("schema"), threshold=0.95
            )
            same_country = [h for h in hits if h.country == data.get("country")]
            if same_country:
                hit = same_country[0]
                links[node] = Listing(hit.target_id, tuple(hit.programs))
        return links

    def _blocked(self, authority: str) -> set[str]:
        """Fixed point of the ownership rule for one authority.

        OFAC: blocked if blocked owners hold >= 50% in aggregate (direct shares
        of blocked entities; indirect ownership flows because an entity that is
        blocked counts as a blocked owner in the next iteration). EU/UK: > 50%.
        """
        blocked = {n for n, lst in self.listings.items() if authority in lst.authorities()}
        changed = True
        while changed:
            changed = False
            for node in self.g.nodes:
                if node in blocked:
                    continue
                share = sum(
                    float(e.get("share", 0))
                    for e in self.edges(node, "ownership", "in")
                    if self.current(e) and e["source"] in blocked
                )
                if (share >= 0.5) if authority == "US-OFAC" else (share > 0.5):
                    blocked.add(node)
                    changed = True
        return blocked

    def is_flagged(self, node: str) -> bool:
        return node in self.listings or any(node in b for b in self.blocked.values())

    def flag_reason(self, node: str) -> str:
        if node in self.listings:
            return "listed by " + ", ".join(sorted(self.listings[node].authorities()))
        rules = [a for a, b in self.blocked.items() if node in b]
        return (
            "blocked under the " + "/".join(rules) + " ownership rule" if rules else "not flagged"
        )

    def sanctioned_family(self) -> set[str]:
        """Entities ever owned (directly/indirectly) by a Western-listed entity."""
        roots = [n for n, lst in self.listings.items() if lst.western]
        family: set[str] = set(roots)
        frontier = list(roots)
        while frontier:
            node = frontier.pop()
            for e in self.edges(node, "ownership", "out"):
                if e["target"] not in family:
                    family.add(e["target"])
                    frontier.append(e["target"])
        return family

    # ---- findings -------------------------------------------------------------
    def findings(self, subject: str) -> list[GraphFinding]:
        if subject not in self.g:
            return []
        out: list[GraphFinding] = []
        family = self.sanctioned_family()
        add = out.append
        n = self.name

        listing = self.listings.get(subject)
        if listing:
            add(
                GraphFinding(
                    kind="listed",
                    subject=subject,
                    path=[subject],
                    explanation=f"{n(subject)} is on a sanctions list ({', '.join(listing.programs)}).",
                    weight=1.0 if listing.western else 0.35,
                )
            )
        for authority, blocked in self.blocked.items():
            if subject in blocked and not (listing and authority in listing.authorities()):
                add(
                    GraphFinding(
                        kind="blocked_by_ownership",
                        subject=subject,
                        path=[subject],
                        explanation=f"{n(subject)} is blocked under the {authority} ownership "
                        "rule through its current owners.",
                        weight=1.0,
                    )
                )

        for e in self.edges(subject, "ownership", "in"):
            owner = e["source"]
            if not self.is_flagged(owner):
                if e.get("nominee_suspected") and self.current(e):
                    add(
                        GraphFinding(
                            kind="nominee_ownership",
                            subject=subject,
                            path=[owner, subject],
                            explanation=f"{n(owner)} holds {e['share']:.0%} of {n(subject)} and is "
                            "described as a corporate-services provider (possible nominee).",
                            weight=0.3,
                            source_docs=[e["source_doc"]],
                        )
                    )
                continue
            if self.current(e):
                add(
                    GraphFinding(
                        kind="owned_by_listed",
                        subject=subject,
                        path=[owner, subject],
                        explanation=f"{n(owner)} (sanctioned) currently owns {e['share']:.0%}.",
                        weight=0.7,
                        source_docs=[e["source_doc"]],
                    )
                )
            else:
                add(
                    GraphFinding(
                        kind="former_owner_listed",
                        subject=subject,
                        path=[owner, subject],
                        explanation=f"{n(owner)} ({self.flag_reason(owner)}) owned "
                        f"{e['share']:.0%} until {e.get('end')}.",
                        weight=0.3,
                        historical=True,
                        source_docs=[e["source_doc"]],
                    )
                )

        out.extend(self._supply_findings(subject))
        out.extend(self._people_findings(subject, family))
        out.extend(self._address_findings(subject, family))
        out.extend(self._structure_findings(subject))
        for e in self.edges(subject, "joint_venture", "out") + self.edges(
            subject, "joint_venture", "in"
        ):
            other = e["target"] if e["source"] == subject else e["source"]
            if self.is_flagged(other):
                add(
                    GraphFinding(
                        kind="joint_venture_link",
                        subject=subject,
                        path=[subject, other],
                        explanation=f"{n(subject)} has a joint venture with sanctioned {n(other)}.",
                        weight=0.2,
                        source_docs=[e["source_doc"]],
                    )
                )
        return self._dedupe(out)

    def _supply_findings(self, subject: str) -> list[GraphFinding]:
        found: list[GraphFinding] = []
        n = self.name
        for e1 in self.edges(subject, "supply", "in"):
            s1 = e1["source"]
            if self.is_flagged(s1):
                found.append(
                    GraphFinding(
                        kind="upstream_supplier_listed",
                        subject=subject,
                        path=[s1, subject],
                        explanation=f"{n(s1)} (sanctioned) supplied {e1.get('material')} to {n(subject)} "
                        f"between {e1.get('start')} and {e1.get('end') or 'now'}.",
                        weight=0.6,
                        historical=not self.current(e1),
                        source_docs=[e1["source_doc"]],
                    )
                )
            for e2 in self.edges(s1, "supply", "in"):
                s2 = e2["source"]
                if self.is_flagged(s2):
                    found.append(
                        GraphFinding(
                            kind="upstream_supplier_listed",
                            subject=subject,
                            path=[s2, s1, subject],
                            explanation=f"Two steps upstream: {n(s2)} (sanctioned) supplied "
                            f"{e2.get('material')} to {n(s1)}, which supplies "
                            f"{e1.get('material')} to {n(subject)}.",
                            weight=0.5,
                            historical=not self.current(e2),
                            source_docs=[e2["source_doc"], e1["source_doc"]],
                        )
                    )
                elif any(f.weight >= 0.5 for f in self._supply_findings(s1)):
                    found.append(
                        GraphFinding(
                            kind="downstream_of_flagged",
                            subject=subject,
                            path=[s2, s1, subject],
                            explanation=f"{n(subject)} buys from {n(s1)}, whose own supplier {n(s2)} "
                            "has sanctioned inputs.",
                            weight=0.3,
                            source_docs=[e1["source_doc"]],
                        )
                    )
        return found

    def _people_findings(self, subject: str, family: set[str]) -> list[GraphFinding]:
        found: list[GraphFinding] = []
        n = self.name
        people = [e for e in self.edges(subject, "directorship", "in") if self.current(e)]
        people += [
            e
            for e in self.edges(subject, "ownership", "in")
            if self.g.nodes[e["source"]].get("schema") == "Person"
        ]
        for e in people:
            person = e["source"]
            plisting = self.listings.get(person)
            if plisting:
                found.append(
                    GraphFinding(
                        kind="officer_link",
                        subject=subject,
                        path=[person, subject],
                        explanation=f"{n(person)} ({e.get('role') or 'owner'}"
                        f"{', until ' + e['end'] if e.get('end') else ''}) is listed by "
                        f"{', '.join(sorted(plisting.authorities()))}.",
                        weight=0.4 if plisting.western else 0.25,
                        historical=not self.current(e),
                        source_docs=[e["source_doc"]],
                    )
                )
            subsidiaries = {
                o["target"] for o in self.edges(subject, "ownership") if self.current(o)
            }
            for link in self.g.out_edges(person, data=True):
                other, data = link[1], link[2]
                if other == subject or other in subsidiaries:
                    continue
                if data["type"] not in ("employment", "directorship", "ownership"):
                    continue
                if other in family or self.is_flagged(other):
                    found.append(
                        GraphFinding(
                            kind="officer_link",
                            subject=subject,
                            path=[other, person, subject],
                            explanation=f"{n(person)} ({e.get('role') or 'owner'} of {n(subject)}"
                            f"{', until ' + e['end'] if e.get('end') else ''}) was "
                            f"{data.get('role') or data['type']} at {n(other)} "
                            f"({self.flag_reason(other) if self.is_flagged(other) else 'part of a sanctioned group'}), "
                            f"{data.get('start')} to {data.get('end') or 'now'}.",
                            weight=0.3,
                            historical=not self.current(data),
                            source_docs=[data["source_doc"], e["source_doc"]],
                        )
                    )
        return found

    def _address_findings(self, subject: str, family: set[str]) -> list[GraphFinding]:
        found: list[GraphFinding] = []
        n = self.name
        for e in self.edges(subject, "address", "out"):
            address = e["target"]
            reg = int(self.g.nodes[address].get("registered_entities", 1))
            if reg >= MASS_REGISTRATION:
                found.append(
                    GraphFinding(
                        kind="mass_registration_address",
                        subject=subject,
                        path=[subject, address],
                        explanation=f"Registered address is shared with about {reg} entities.",
                        weight=0.1,
                        source_docs=[e["source_doc"]],
                    )
                )
            for other_edge in self.edges(address, "address", "in"):
                other = other_edge["source"]
                if other != subject and other in family:
                    found.append(
                        GraphFinding(
                            kind="shared_address",
                            subject=subject,
                            path=[subject, address, other],
                            explanation=f"{n(subject)} shares its registered address with {n(other)}, "
                            "formerly part of a sanctioned group.",
                            weight=0.2,
                            source_docs=[e["source_doc"], other_edge["source_doc"]],
                        )
                    )
        return found

    def _structure_findings(self, subject: str) -> list[GraphFinding]:
        found: list[GraphFinding] = []
        data = self.g.nodes[subject]
        owners = [e for e in self.edges(subject, "ownership", "in") if self.current(e)]
        nominee_above = any(
            oe.get("nominee_suspected") and self.current(oe)
            for e in owners
            for oe in self.edges(e["source"], "ownership", "in")
        )
        if data.get("schema") == "Company" and nominee_above:
            found.append(
                GraphFinding(
                    kind="opaque_ownership",
                    subject=subject,
                    path=[*(e["source"] for e in owners), subject],
                    explanation="Beneficial ownership is not disclosed: the parent is held by a "
                    "suspected nominee.",
                    weight=0.2,
                    source_docs=[e["source_doc"] for e in owners],
                )
            )
        incorporated = _d(data.get("incorporated"))
        if incorporated and (self.as_of - incorporated).days < RECENT_YEARS * 365:
            found.append(
                GraphFinding(
                    kind="recent_incorporation",
                    subject=subject,
                    path=[subject],
                    explanation=f"Incorporated on {incorporated.isoformat()}, less than "
                    f"{RECENT_YEARS} years ago.",
                    weight=0.1,
                )
            )
        return found

    @staticmethod
    def _dedupe(findings: list[GraphFinding]) -> list[GraphFinding]:
        seen: set[tuple[str, tuple[str, ...]]] = set()
        unique: list[GraphFinding] = []
        for f in findings:
            key = (f.kind, tuple(f.path))
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return sorted(unique, key=lambda f: -f.weight)

    # ---- for the UI -----------------------------------------------------------
    def neighborhood(self, subject: str, depth: int = 2) -> dict[str, Any]:
        if subject not in self.g:
            return {"nodes": [], "edges": []}
        undirected = self.g.to_undirected(as_view=True)
        nodes = nx.single_source_shortest_path_length(undirected, subject, cutoff=depth)
        sub = self.g.subgraph(nodes)
        return {
            "nodes": [
                {
                    "id": node,
                    "name": self.name(node),
                    "schema": d.get("schema"),
                    "country": d.get("country"),
                    "flagged": self.is_flagged(node),
                    "distance": nodes[node],
                }
                for node, d in sub.nodes(data=True)
            ],
            "edges": [
                {
                    "id": d["id"],
                    "source": s,
                    "target": t,
                    "type": d["type"],
                    "share": d.get("share"),
                    "current": self.current(d),
                }
                for s, t, d in sub.edges(data=True)
            ],
        }

    def resolve(self, name: str) -> str | None:
        """Find the registry id for a company/person name (exact id, then fuzzy name).

        Ties are real: "Ferrum Group" is both an alias of the UK parent and the name of
        the Luxembourg holding. A match on an entity's own registered name beats a match
        on someone else's alias, so ranking uses (score, exact registered name, primary name).
        """
        if name in self.g:
            return name
        best: tuple[float, bool, bool] = (0.0, False, False)
        best_id: str | None = None
        wanted = normalize(name)
        for node, d in self.g.nodes(data=True):
            if d.get("schema") == "Address":
                continue
            primary = score_names(name, [d["name"]]).score
            alias = score_names(name, d.get("aliases", [])).score if d.get("aliases") else 0.0
            key = (max(primary, alias), normalize(d["name"]) == wanted, primary >= alias)
            if key > best:
                best, best_id = key, node
        return best_id if best[0] >= 0.9 else None
