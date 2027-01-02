from datetime import date
from pathlib import Path
from typing import Any

import httpx

from provdesk.desk import Desk
from provdesk.graph.ownership import OwnershipGraph
from provdesk.screening.sanctions import LocalSanctionsList
from provdesk.trade.analytics import TradeData, fetch_census_imports


def kinds(desk: Desk, subject: str) -> set[str]:
    return {f.kind for f in desk.graph.findings(subject)}


def test_registry_is_linked_to_list_entries(shared_desk: Desk) -> None:
    links = shared_desk.graph.listings
    assert set(links) == {
        "ru-ural-ferrous",
        "ru-oka-vanadium",
        "gb-ferrum-plc",
        "ru-transrail",
        "p-voronin",
        "p-lomov",
    }
    assert not links["p-lomov"].western  # Ukraine-only listing


def test_ownership_rule_per_authority(shared_desk: Desk) -> None:
    blocked = shared_desk.graph.blocked
    assert "lu-ferrum-sa" in blocked["UK-OFSI"] and "lu-ferrum-sa" in blocked["EU"]
    # historical ownership does not block: the Czech smelter was sold in 2024
    assert all("cz-bohemia-ferro" not in b for b in blocked.values())


def mini_registry(shares: list[float]) -> dict[str, Any]:
    entities = [{"id": "target", "schema": "Company", "name": "Target Co", "country": "CY"}]
    relations = []
    for i, share in enumerate(shares):
        entities.append({"id": f"o{i}", "schema": "Company", "name": f"Owner {i}", "country": "RU"})
        relations.append(
            {
                "id": f"r{i}",
                "type": "ownership",
                "source": f"o{i}",
                "target": "target",
                "share": share,
                "start": "2020-01-01",
                "source_doc": "x",
            }
        )
    return {"entities": entities, "relations": relations}


def mini_list(n: int, authority: str) -> LocalSanctionsList:
    return LocalSanctionsList(
        [
            {
                "id": f"s{i}",
                "schema": "Company",
                "name": f"Owner {i}",
                "aliases": [],
                "country": "RU",
                "programs": [{"authority": authority, "program": "P"}],
            }
            for i in range(n)
        ]
    )


def test_ofac_aggregates_50_percent_eu_needs_more_than_half() -> None:
    g = OwnershipGraph(mini_registry([0.25, 0.25]), mini_list(2, "US-OFAC"), date(2026, 1, 1))
    assert "target" in g.blocked["US-OFAC"]
    g = OwnershipGraph(mini_registry([0.25, 0.25]), mini_list(2, "EU"), date(2026, 1, 1))
    assert "target" not in g.blocked["EU"]
    g = OwnershipGraph(mini_registry([0.30, 0.25]), mini_list(2, "EU"), date(2026, 1, 1))
    assert "target" in g.blocked["EU"]
    g = OwnershipGraph(mini_registry([0.30, 0.15]), mini_list(2, "US-OFAC"), date(2026, 1, 1))
    assert "target" not in g.blocked["US-OFAC"]


def test_findings_for_the_chain(shared_desk: Desk) -> None:
    assert kinds(shared_desk, "ch-alpine-vantage") == {
        "upstream_supplier_listed",
        "officer_link",
        "shared_address",
    }
    assert kinds(shared_desk, "cz-bohemia-ferro") == {
        "upstream_supplier_listed",
        "former_owner_listed",
        "officer_link",
        "opaque_ownership",
    }
    assert "nominee_ownership" in kinds(shared_desk, "ae-corvid-holding")
    assert "mass_registration_address" in kinds(shared_desk, "ae-corvid-holding")
    assert kinds(shared_desk, "us-gulfcoast-alloy") == {"downstream_of_flagged"}
    assert kinds(shared_desk, "at-donau-legierungen") == set()
    assert kinds(shared_desk, "ru-ural-holding") == {"recent_incorporation"}
    assert shared_desk.graph.findings("nope") == []


def test_finding_wording_names_the_listing(shared_desk: Desk) -> None:
    former = next(
        f
        for f in shared_desk.graph.findings("ae-corvid-holding")
        if f.kind == "former_owner_listed"
    )
    assert "listed by UA-NSDC" in former.explanation and former.historical


def test_neighborhood_and_resolve(shared_desk: Desk) -> None:
    g = shared_desk.graph
    hood = g.neighborhood("cz-bohemia-ferro", 1)
    ids = {n["id"] for n in hood["nodes"]}
    assert {"ae-corvid-holding", "lu-ferrum-sa", "p-hruby"} <= ids
    assert any(e["type"] == "supply" for e in hood["edges"])
    assert g.neighborhood("nope") == {"nodes": [], "edges": []}
    assert g.resolve("Serra Vanadio") == "br-serra-vanadio"
    assert g.resolve("cz-bohemia-ferro") == "cz-bohemia-ferro"
    assert g.resolve("Completely Unknown Trading") is None
    assert "blocked under" in g.flag_reason("lu-ferrum-sa")
    assert g.flag_reason("at-donau-legierungen") == "not flagged"


def test_chain_countries(shared_desk: Desk) -> None:
    assert shared_desk.chain_countries("ch-alpine-vantage") == {"CH", "CZ", "RU"}
    assert shared_desk.chain_countries("br-serra-vanadio") == {"BR"}


def test_trade_signals(data_dir: Path) -> None:
    t = TradeData(data_dir)
    shares = {(r["origin"], r["year"]): r["share"] for r in t.us_imports_by_origin()}
    assert shares[("CZ", 2021)] > 0.3 and shares[("CZ", 2026)] < 0.06
    nl = next(s for s in t.non_producer_origins() if s.source == "t:us-imports-nl-2026")
    assert nl.numbers["share"] > 0.15 and nl.numbers["growth_x"] > 3
    div = t.diversion("CZ")
    assert div is not None and div.numbers["direct_change"] < -0.5
    assert div.numbers["total_change"] > -0.05
    assert t.diversion("AT") is None
    ru = t.russian_input_share()
    assert ru is not None and ru.numbers["share"] > 0.98
    fp = t.cargo_fingerprint("Alpine Vantage Metals AG", include_unknown=True)
    assert fp is not None and "Bohemia" in fp.explanation
    assert t.cargo_fingerprint("Serra Vanádio S.A.", include_unknown=False) is None
    assert t.signals_for("Donau Legierungen GmbH", "AT", {"AT", "ZA"}) == []


def test_fetch_census_imports_parses_header_rows() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["I_COMMODITY"] == "720292"
        assert request.url.params["time"] == "2025-12"
        return httpx.Response(
            200,
            json=[
                [
                    "CTY_CODE",
                    "CTY_NAME",
                    "GEN_VAL_MO",
                    "GEN_QY1_MO",
                    "UNIT_QY1",
                    "I_COMMODITY",
                    "time",
                ],
                ["-", "TOTAL FOR ALL COUNTRIES", "9000", "300", "KG", "720292", "2025-12"],
                ["4210", "NETHERLANDS", "1500", "", "KG", "720292", "2025-12"],
            ],
        )

    rows = fetch_census_imports(
        "720292", "2025-12", "key", httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert rows == [
        {
            "country_code": "4210",
            "country": "NETHERLANDS",
            "value_usd": 1500,
            "qty": None,
            "unit": "KG",
            "month": "2025-12",
        }
    ]


def test_resolve_prefers_primary_name_over_alias(shared_desk: Desk) -> None:
    # "Ferrum Group" is an alias of the UK parent AND the name of the Luxembourg holding.
    assert shared_desk.graph.resolve("Ferrum Group SA") == "lu-ferrum-sa"
    assert shared_desk.graph.resolve("Ferrum Plc") == "gb-ferrum-plc"
