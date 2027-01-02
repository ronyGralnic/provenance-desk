"""Sanctions screening: a local list (offline, demo) and the OpenSanctions API.

Core tier of OpenSanctions: `POST /match/{dataset}` with an entity described by
schema + properties, returning scored candidates. Edge tier: we do not take its
`match` flag blindly - we pass `algorithm` and `threshold` explicitly and keep
the per-feature explanation, so a reviewer can see *why* something matched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from provdesk.models import ScreeningHit
from provdesk.screening.names import exact_match, score_names


class LocalSanctionsList:
    def __init__(self, targets: list[dict[str, Any]]) -> None:
        self.targets = targets
        self.by_id = {t["id"]: t for t in targets}

    @classmethod
    def load(cls, path: Path) -> LocalSanctionsList:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["targets"])

    @staticmethod
    def programs(target: dict[str, Any]) -> list[str]:
        return [f"{p['authority']}:{p['program']}" for p in target.get("programs", [])]

    def screen(
        self,
        name: str,
        country: str | None = None,
        schema: str | None = None,
        threshold: float = 0.90,
        limit: int = 5,
    ) -> list[ScreeningHit]:
        hits: list[ScreeningHit] = []
        for target in self.targets:
            if schema and target["schema"] != schema:
                continue
            result = score_names(
                name, [target["name"], *target.get("aliases", [])], country, target.get("country")
            )
            if result.score >= threshold:
                hits.append(
                    ScreeningHit(
                        query=name,
                        target_id=target["id"],
                        target_name=target["name"],
                        matched_name=result.matched_name,
                        score=result.score,
                        country=target.get("country", ""),
                        programs=self.programs(target),
                        features=result.features,
                    )
                )
        return sorted(hits, key=lambda h: -h.score)[:limit]

    def screen_exact(self, name: str) -> list[str]:
        """Baseline: ids whose normalised name or alias equals the query."""
        return [
            t["id"] for t in self.targets if exact_match(name, [t["name"], *t.get("aliases", [])])
        ]


class OpenSanctionsClient:
    """Thin client for https://api.opensanctions.org (needs an API key)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.opensanctions.org",
        client: httpx.Client | None = None,
        dataset: str = "default",
    ) -> None:
        if not api_key:
            raise ValueError("OPENSANCTIONS_API_KEY is not set")
        self.dataset = dataset
        self._client = client or httpx.Client(
            base_url=base_url, timeout=20.0, headers={"Authorization": f"ApiKey {api_key}"}
        )

    def match(
        self,
        name: str,
        country: str | None = None,
        schema: str = "Company",
        threshold: float = 0.8,
        algorithm: str = "logic-v2",
        limit: int = 5,
    ) -> list[ScreeningHit]:
        properties: dict[str, list[str]] = {"name": [name]}
        if country:
            properties["jurisdiction" if schema == "Company" else "nationality"] = [country.lower()]
        body = {"queries": {"q": {"schema": schema, "properties": properties}}}
        response = self._client.post(
            f"/match/{self.dataset}",
            params={"algorithm": algorithm, "threshold": threshold, "limit": limit},
            json=body,
        )
        response.raise_for_status()
        results = response.json()["responses"]["q"]["results"]
        hits: list[ScreeningHit] = []
        for r in results:
            if not r.get("match") and r.get("score", 0) < threshold:
                continue
            props = r.get("properties", {})
            hits.append(
                ScreeningHit(
                    query=name,
                    target_id=r["id"],
                    target_name=r.get("caption", r["id"]),
                    matched_name=r.get("caption", ""),
                    score=round(float(r["score"]), 4),
                    country=",".join(props.get("country", props.get("jurisdiction", []))),
                    programs=list(props.get("programId", [])) or list(r.get("datasets", [])),
                    features={k: float(v) for k, v in (r.get("features") or {}).items()},
                    source="opensanctions",
                )
            )
        return hits
