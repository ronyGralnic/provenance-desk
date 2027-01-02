import json
from pathlib import Path

import httpx
import pytest

from provdesk.screening.names import core, exact_match, normalize, score_names, transliterate
from provdesk.screening.sanctions import LocalSanctionsList, OpenSanctionsClient


def test_normalize_strips_legal_forms_accents_and_cyrillic() -> None:
    assert normalize("Serra Vanádio S.A.") == "serra vanadio"
    assert normalize("Ural Ferrous Combine PJSC") == "ural ferrous combine"
    assert transliterate("Ванадий-Ока") == "vanadiy-oka"
    assert core("Ferrum Group SA") == "ferrum"


@pytest.mark.parametrize(
    ("query", "candidates", "qc", "cc", "low", "high"),
    [
        ("Ванадий-Ока", ["Vanadiy-Oka"], None, "RU", 0.99, 1.0),
        ("Sergey Lomov", ["Сергей Ломов"], None, None, 0.99, 1.0),
        ("Uralsky Ferrous Combine", ["Ural Ferrous Combine PJSC"], "RU", "RU", 0.9, 1.0),
        (
            "Oka Valley Foods LLC",
            ["Oka Vanadium Refinery LLC", "Vanadiy-Oka"],
            "US",
            "RU",
            0.0,
            0.6,
        ),
        ("Bohemia Ferroalloys a.s.", ["Bohemian Ferro Trade LLC"], "CZ", "RU", 0.0, 0.8),
        ("Ferrum Partners LLP", ["Ferrum Holdings Plc", "Ferrum Plc"], "GB", "GB", 0.0, 0.85),
    ],
)
def test_score_names_hard_cases(
    query: str, candidates: list[str], qc: str | None, cc: str | None, low: float, high: float
) -> None:
    score = score_names(query, candidates, qc, cc).score
    assert low <= score <= high, score


def test_exact_match_baseline_misses_transliteration() -> None:
    assert exact_match("ural ferrous combine", ["Ural Ferrous Combine PJSC"])
    assert not exact_match("Uralsky Ferrous Combine", ["Ural Ferrous Combine PJSC"])


def test_local_list_screen(data_dir: Path) -> None:
    lst = LocalSanctionsList.load(data_dir / "sanctions" / "targets.json")
    hits = lst.screen("Vanadiy Oka", "RU")
    assert hits[0].target_id == "sx-ofac-0002"
    assert hits[0].programs == ["US-OFAC:RUSSIA-EO14024"]
    assert lst.screen("Donau Legierungen GmbH", "AT") == []
    assert lst.screen("Arkady Voronin", schema="Company") == []
    assert lst.screen_exact("TransRail") == ["sx-ofac-0005"]


def test_opensanctions_client_request_and_mapping() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["path"] = request.url.path
        seen["params"] = dict(request.url.params)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "responses": {
                    "q": {
                        "results": [
                            {
                                "id": "NK-1",
                                "caption": "Oka Vanadium",
                                "score": 0.93,
                                "match": True,
                                "datasets": ["us_ofac_sdn"],
                                "features": {"name_literal_match": 1.0},
                                "properties": {"country": ["ru"], "programId": ["US-RUSSIA"]},
                            },
                            {
                                "id": "NK-2",
                                "caption": "Weak",
                                "score": 0.4,
                                "match": False,
                                "properties": {},
                            },
                        ]
                    }
                }
            },
        )

    client = OpenSanctionsClient(
        "k",
        client=httpx.Client(
            base_url="https://api.test",
            transport=httpx.MockTransport(handler),
            headers={"Authorization": "ApiKey k"},
        ),
    )
    hits = client.match("Oka Vanadium Refinery", "RU")
    assert seen["path"] == "/match/default"
    assert seen["auth"] == "ApiKey k"
    assert seen["params"] == {"algorithm": "logic-v2", "threshold": "0.8", "limit": "5"}
    assert seen["body"] == {
        "queries": {
            "q": {
                "schema": "Company",
                "properties": {"name": ["Oka Vanadium Refinery"], "jurisdiction": ["ru"]},
            }
        }
    }
    assert [h.target_id for h in hits] == ["NK-1"]
    assert hits[0].source == "opensanctions" and hits[0].programs == ["US-RUSSIA"]


def test_opensanctions_requires_key() -> None:
    with pytest.raises(ValueError, match="OPENSANCTIONS_API_KEY"):
        OpenSanctionsClient("")
