"""Domain models shared by ingestion, retrieval, agents, API and MCP.

Pydantic everywhere a value crosses a boundary (JSON in, JSON out, LLM output),
so validation errors surface at the edge instead of deep inside the pipeline.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Trust = Literal["official", "third_party", "supplier", "upload"]


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    PROHIBITED = "PROHIBITED"

    @property
    def rank(self) -> int:
        return ["LOW", "MEDIUM", "HIGH", "PROHIBITED"].index(self.value)


class Chunk(BaseModel):
    """One retrievable passage. `id` is stable: `<doc_id>#<n>`."""

    id: str
    doc_id: str
    title: str
    section: str
    text: str
    kind: str
    date: str
    jurisdiction: str
    entities: list[str] = Field(default_factory=list)
    trust: Trust
    source: str
    injection_flags: list[str] = Field(default_factory=list)

    def header(self) -> str:
        return f"{self.title} - {self.section}"


class Evidence(BaseModel):
    """A chunk returned by retrieval, with the scores that ranked it."""

    chunk: Chunk
    score: float
    rank: int
    why: str = ""

    @property
    def id(self) -> str:
        return self.chunk.id


class ScreeningHit(BaseModel):
    query: str
    target_id: str
    target_name: str
    matched_name: str
    score: float
    country: str
    programs: list[str]
    features: dict[str, float] = Field(default_factory=dict)
    source: Literal["local", "opensanctions"] = "local"


class GraphFinding(BaseModel):
    """A path in the ownership/people graph from the subject to a sanctioned node."""

    kind: Literal[
        "listed",
        "blocked_by_ownership",
        "owned_by_listed",
        "former_owner_listed",
        "upstream_supplier_listed",
        "officer_link",
        "shared_address",
        "nominee_ownership",
        "mass_registration_address",
        "opaque_ownership",
        "recent_incorporation",
        "joint_venture_link",
        "downstream_of_flagged",
    ]
    subject: str
    path: list[str]
    explanation: str
    weight: float
    historical: bool = False
    source_docs: list[str] = Field(default_factory=list)


class TradeSignal(BaseModel):
    kind: Literal[
        "non_producer_origin",
        "diversion",
        "russian_input_share",
        "cargo_fingerprint",
    ]
    explanation: str
    weight: float
    numbers: dict[str, float] = Field(default_factory=dict)
    source: str


class Finding(BaseModel):
    """One claim in the dossier. Every finding must cite at least one source id."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="One factual sentence, no speculation about intent.")
    severity: Literal["info", "warning", "critical"]
    citations: list[str] = Field(
        min_length=1,
        description="Evidence chunk ids (doc#n), graph finding ids (g:...) or trade ids (t:...).",
    )


class Dossier(BaseModel):
    """Structured output of an investigation. The human decision is NOT part of it."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    subject_id: str | None
    risk_level: RiskLevel
    summary: str = Field(description="Three sentences maximum, neutral wording.")
    findings: list[Finding]
    gaps: list[str] = Field(
        description="What could not be verified and which document would close it."
    )
    recommended_action: Literal[
        "proceed", "request_documents", "escalate_to_compliance", "do_not_trade"
    ]
    insufficient_evidence: bool = False


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    investigation_id: str
    decision: Literal["approve_supplier", "request_documents", "reject_supplier"]
    reviewer: str
    note: str = ""
