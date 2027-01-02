"""Trade-flow signals with DuckDB, plus a live fetcher for the US Census API.

The four signals mirror what an analyst does by hand:

* non_producer_origin - the US imports FeV "from" a country with no FeV smelter
  (Netherlands, Germany): the declared origin is a transit point.
* diversion - direct Czech exports to the US collapse while total Czech exports
  hold steady: the product went somewhere else, then on to the US.
* russian_input_share - almost all Czech V2O5 imports are Russian.
* cargo_fingerprint - "unknown exporter" cargoes look exactly like old direct
  cargoes from one smelter (packaging, grade, lump size, weight band).

DuckDB because the data is columnar CSV, the questions are GROUP BYs, and it
runs in-process with zero setup. All numbers in the demo files are synthetic.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import httpx

from provdesk.models import TradeSignal

CENSUS_URL = "https://api.census.gov/data/timeseries/intltrade/imports/hs"
FINGERPRINT = ("packaging", "v_content_pct", "lump_size_mm", "port_of_lading")


class TradeData:
    def __init__(self, data_dir: Path) -> None:
        self.con = duckdb.connect(":memory:")
        flows = (data_dir / "trade" / "flows.csv").as_posix()
        producers = (data_dir / "trade" / "producers.csv").as_posix()
        shipments = (data_dir / "shipments" / "shipments.csv").as_posix()
        self.con.execute(
            "CREATE TABLE flows AS SELECT * FROM read_csv(?, header=true, "
            "types={'hs6': 'VARCHAR', 'period': 'VARCHAR'})",
            [flows],
        )
        self.con.execute(
            "CREATE TABLE producers AS SELECT * FROM read_csv(?, header=true)", [producers]
        )
        self.con.execute(
            "CREATE TABLE shipments AS SELECT * FROM read_csv(?, header=true, "
            "types={'date': 'VARCHAR'})",
            [shipments],
        )

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        cursor = self.con.execute(sql, list(params))
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    # ---- building blocks ---------------------------------------------------
    def us_imports_by_origin(self, hs6: str = "720292") -> list[dict[str, Any]]:
        """Annual US imports per origin, with share of the year's total (Jan-Sep for 2026)."""
        return self.query(
            """
            WITH y AS (
              SELECT partner AS origin, CAST(substr(period, 1, 4) AS INTEGER) AS year,
                     sum(qty_kg) AS kg, sum(value_usd) AS usd
              FROM flows
              WHERE reporter = 'US' AND flow = 'import' AND hs6 = ?
                AND CAST(substr(period, 6, 2) AS INTEGER) <= 9   -- compare like with like
              GROUP BY ALL)
            SELECT origin, year, kg, usd, round(kg / sum(kg) OVER (PARTITION BY year), 4) AS share
            FROM y ORDER BY year, origin
            """,
            [hs6],
        )

    def _series(self, rows: list[dict[str, Any]], origin: str) -> dict[int, float]:
        return {int(r["year"]): float(r["kg"]) for r in rows if r["origin"] == origin}

    # ---- signals -------------------------------------------------------------
    def non_producer_origins(self, year: int = 2026, min_share: float = 0.03) -> list[TradeSignal]:
        rows = self.us_imports_by_origin()
        producers = {r["country"]: r["produces_fev"] for r in self.query("SELECT * FROM producers")}
        signals: list[TradeSignal] = []
        for r in rows:
            if r["year"] != year or producers.get(r["origin"], False) or r["share"] < min_share:
                continue
            prev = self._series(rows, r["origin"]).get(year - 1, 0.0)
            growth = (r["kg"] / prev) if prev else float("inf")
            signals.append(
                TradeSignal(
                    kind="non_producer_origin",
                    explanation=(
                        f"US imports of FeV declared as originating in {r['origin']} reached "
                        f"{r['share']:.0%} of the total in Jan-Sep {year} ({r['kg'] / 1000:,.0f} t), "
                        f"{'up ' + format(growth, '.1f') + 'x' if prev else 'new'} on {year - 1}, "
                        f"but {r['origin']} has no FeV smelter."
                    ),
                    weight=0.3,
                    numbers={
                        "share": r["share"],
                        "tonnes": round(r["kg"] / 1000, 1),
                        "growth_x": round(growth, 2) if prev else -1.0,
                    },
                    source=f"t:us-imports-{str(r['origin']).lower()}-{year}",
                )
            )
        return signals

    def diversion(self, origin: str = "CZ", year: int = 2026) -> TradeSignal | None:
        rows = self.us_imports_by_origin()
        direct = self._series(rows, origin)
        total = {
            int(r["year"]): float(r["kg"])
            for r in self.query(
                "SELECT CAST(substr(period,1,4) AS INTEGER) AS year, sum(qty_kg) AS kg FROM flows "
                "WHERE reporter = ? AND partner = 'WORLD' AND flow = 'export' AND hs6 = '720292' "
                "AND CAST(substr(period, 6, 2) AS INTEGER) <= 9 GROUP BY ALL",
                [origin],
            )
        }
        if year - 1 not in direct or year - 1 not in total:
            return None
        direct_change = direct[year] / direct[year - 1] - 1
        total_change = total[year] / total[year - 1] - 1
        if direct_change > -0.3 or total_change < -0.05:
            return None
        return TradeSignal(
            kind="diversion",
            explanation=(
                f"Direct US imports of FeV from {origin} fell {abs(direct_change):.0%} in Jan-Sep "
                f"{year} while total {origin} FeV exports changed {total_change:+.0%}: the "
                "product is reaching other routes."
            ),
            weight=0.3,
            numbers={
                "direct_change": round(direct_change, 3),
                "total_change": round(total_change, 3),
            },
            source=f"t:diversion-{origin.lower()}-{year}",
        )

    def russian_input_share(self, year: int = 2026) -> TradeSignal | None:
        rows = self.query(
            "SELECT partner, sum(qty_kg) AS kg FROM flows WHERE reporter = 'CZ' AND flow = 'import' "
            "AND hs6 = '282530' AND substr(period,1,4) = ? GROUP BY ALL",
            [str(year)],
        )
        total = sum(float(r["kg"]) for r in rows)
        ru = sum(float(r["kg"]) for r in rows if r["partner"] == "RU")
        if not total:
            return None
        share = ru / total
        return TradeSignal(
            kind="russian_input_share",
            explanation=(
                f"{share:.0%} of Czech vanadium-oxide imports in {year} "
                f"({ru / 1000:,.0f} t) came from Russia."
            ),
            weight=0.3 if share > 0.8 else 0.0,
            numbers={"share": round(share, 4), "tonnes": round(ru / 1000, 1)},
            source=f"t:cz-v2o5-ru-{year}",
        )

    def cargo_fingerprint(self, exporter: str, include_unknown: bool) -> TradeSignal | None:
        """Do 2026 cargoes look like an earlier known exporter's direct cargoes?

        Looks at the exporter's own 2026 cargoes, plus (if the subject sits in the
        suspicious chain) cargoes whose exporter is hidden as UNKNOWN.
        """
        known = self.query("SELECT * FROM shipments WHERE exporter <> 'UNKNOWN' AND date < '2026'")
        sql = "SELECT * FROM shipments WHERE date >= '2026' AND (exporter = ?"
        sql += " OR exporter = 'UNKNOWN')" if include_unknown else ")"
        recent = self.query(sql, [exporter])
        if not known or not recent:
            return None
        best_name, best = "", 0.0
        for name in sorted({k["exporter"] for k in known}):
            profile = [k for k in known if k["exporter"] == name]
            matches = sum(
                1
                for r in recent
                if all(any(str(r[f]) == str(p[f]) for p in profile) for f in FINGERPRINT)
            )
            if matches / len(recent) > best:
                best_name, best = name, matches / len(recent)
        if best < 0.5:
            return None
        who = "unknown exporters" if best_name == exporter else f"{exporter} or unknown exporters"
        if not include_unknown:
            who = exporter
        return TradeSignal(
            kind="cargo_fingerprint",
            explanation=(
                f"{best:.0%} of {len(recent)} cargoes shipped in 2026 by {who} match the "
                f"packaging, grade, lump size and port of earlier direct cargoes from "
                f"{best_name.rstrip('.')}."
            ),
            weight=0.3,
            numbers={"match_share": round(best, 3), "cargoes": float(len(recent))},
            source=f"t:fingerprint-{best_name.split()[0].lower()}",
        )

    def signals_for(
        self, subject_name: str, subject_country: str | None, chain_countries: set[str]
    ) -> list[TradeSignal]:
        """Trade signals relevant to one supplier, given the countries in its supply chain."""
        out: list[TradeSignal] = []
        in_cz_chain = "CZ" in chain_countries
        if in_cz_chain:
            out.extend(self.non_producer_origins())
            div = self.diversion("CZ")
            if div:
                out.append(div)
        if subject_country == "CZ":
            ru = self.russian_input_share()
            if ru:
                out.append(ru)
        fp = self.cargo_fingerprint(subject_name, include_unknown=in_cz_chain)
        if fp:
            out.append(fp)
        return out


def fetch_census_imports(
    hs: str, month: str, api_key: str, client: httpx.Client | None = None
) -> list[dict[str, Any]]:
    """Live: monthly US general imports for one HS code by country (`month` = YYYY-MM).

    The Census API answers a JSON array of arrays: first row is the header.
    Quantities can be suppressed for confidentiality; we keep value then.
    """
    http = client or httpx.Client(timeout=30.0)
    response = http.get(
        CENSUS_URL,
        params={
            "get": "CTY_CODE,CTY_NAME,GEN_VAL_MO,GEN_QY1_MO,UNIT_QY1",
            "I_COMMODITY": hs,
            "time": month,
            "key": api_key,
        },
    )
    response.raise_for_status()
    header, *rows = response.json()
    records = [dict(zip(header, row, strict=False)) for row in rows]
    return [
        {
            "country_code": r["CTY_CODE"],
            "country": r["CTY_NAME"],
            "value_usd": int(r["GEN_VAL_MO"] or 0),
            "qty": int(r["GEN_QY1_MO"]) if r.get("GEN_QY1_MO") not in (None, "", "0") else None,
            "unit": r.get("UNIT_QY1"),
            "month": month,
        }
        for r in records
        if r["CTY_CODE"] not in ("-", "0000")  # totals rows
    ]
