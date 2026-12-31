"""Generate the synthetic trade, shipment and certificate data used by the demo.

The numbers are fictional but follow the shape of public reporting on ferrovanadium
(HS 7202.92) flows: direct Czech exports to the US collapse after sanctions while
exports from countries that do not smelt FeV (Netherlands, Germany) jump. Every
file written here carries a `synthetic` marker so nobody mistakes it for real data.

Run:  uv run python scripts/make_synthetic.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TRADE = ROOT / "data" / "trade"
SHIP = ROOT / "data" / "shipments"
IMAGES = ROOT / "data" / "images"
SEED = 20261212
PRICE_USD_PER_KG = {2021: 33.0, 2022: 48.0, 2023: 36.0, 2024: 29.0, 2025: 31.0, 2026: 34.0}

# Monthly US imports of FeV by origin, tonnes, per year (before noise).
US_FEV_TONNES = {
    "CZ": {2021: 95, 2022: 80, 2023: 55, 2024: 48, 2025: 40, 2026: 10},
    "NL": {2021: 1, 2022: 1, 2023: 2, 2024: 3, 2025: 8, 2026: 48},
    "DE": {2021: 0, 2022: 0, 2023: 0, 2024: 1, 2025: 2, 2026: 9},
    "AT": {2021: 40, 2022: 42, 2023: 44, 2024: 45, 2025: 45, 2026: 43},
    "BR": {2021: 45, 2022: 50, 2023: 55, 2024: 58, 2025: 60, 2026: 62},
    "ZA": {2021: 30, 2022: 32, 2023: 35, 2024: 34, 2025: 33, 2026: 33},
    "CA": {2021: 40, 2022: 40, 2023: 42, 2024: 41, 2025: 40, 2026: 41},
}
# Total Czech FeV exports (all destinations), tonnes/month: slightly up in 2026.
CZ_FEV_ALL = {2021: 260, 2022: 240, 2023: 230, 2024: 225, 2025: 220, 2026: 228}
# Austrian FeV exports (all destinations): slightly down in 2026.
AT_FEV_ALL = {2021: 150, 2022: 150, 2023: 148, 2024: 147, 2025: 146, 2026: 141}
# Czech imports of vanadium oxides (HS 2825.30), tonnes/month, share from Russia.
CZ_V2O5 = {
    2021: (900, 0.97),
    2022: (880, 0.98),
    2023: (950, 0.99),
    2024: (980, 0.99),
    2025: (1000, 0.99),
    2026: (1000, 0.99),
}

PRODUCERS = [
    ("CN", True, True, "largest producer, mostly domestic consumption"),
    ("RU", True, True, "largest exporter of V2O5"),
    ("ZA", True, True, "slag and primary mining"),
    ("BR", True, True, "integrated miner"),
    ("CZ", True, False, "one smelter, imports V2O5"),
    ("AT", True, False, "one smelter, South African V2O5 and catalysts"),
    ("NL", False, False, "no FeV smelting; port and transit hub"),
    ("DE", False, False, "no FeV smelting"),
    ("SI", False, False, "transit for Austrian exports"),
    ("CA", True, False, "smelting from imported oxide"),
    ("US", False, False, "importer"),
]


def months(last_month_2026: int = 9) -> list[tuple[int, int]]:
    out = []
    for year in range(2021, 2027):
        top = last_month_2026 if year == 2026 else 12
        out.extend((year, m) for m in range(1, top + 1))
    return out


def write_flows(rng: random.Random) -> None:
    rows: list[dict[str, object]] = []
    for year, month in months():
        period = f"{year}-{month:02d}"
        price = PRICE_USD_PER_KG[year]
        for origin, series in US_FEV_TONNES.items():
            tonnes = max(0.0, series[year] * rng.uniform(0.8, 1.2))
            kg = round(tonnes * 1000)
            rows.append(
                {
                    "reporter": "US",
                    "partner": origin,
                    "flow": "import",
                    "hs6": "720292",
                    "period": period,
                    "value_usd": round(kg * price * rng.uniform(0.97, 1.03)),
                    "qty_kg": kg,
                    "source": "synthetic:census-shape",
                }
            )
        for reporter, series in (("CZ", CZ_FEV_ALL), ("AT", AT_FEV_ALL)):
            kg = round(series[year] * rng.uniform(0.9, 1.1) * 1000)
            rows.append(
                {
                    "reporter": reporter,
                    "partner": "WORLD",
                    "flow": "export",
                    "hs6": "720292",
                    "period": period,
                    "value_usd": round(kg * price),
                    "qty_kg": kg,
                    "source": "synthetic:comtrade-shape",
                }
            )
        total, ru_share = CZ_V2O5[year]
        total_kg = round(total * rng.uniform(0.9, 1.1) * 1000)
        ru_kg = round(total_kg * ru_share)
        rows.append(
            {
                "reporter": "CZ",
                "partner": "RU",
                "flow": "import",
                "hs6": "282530",
                "period": period,
                "value_usd": round(ru_kg * 9.5),
                "qty_kg": ru_kg,
                "source": "synthetic:czso-shape",
            }
        )
        rows.append(
            {
                "reporter": "CZ",
                "partner": "OTHER",
                "flow": "import",
                "hs6": "282530",
                "period": period,
                "value_usd": round((total_kg - ru_kg) * 9.5),
                "qty_kg": total_kg - ru_kg,
                "source": "synthetic:czso-shape",
            }
        )
    TRADE.mkdir(parents=True, exist_ok=True)
    with (TRADE / "flows.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (TRADE / "producers.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["country", "produces_fev", "produces_v2o5", "note"])
        writer.writerows(PRODUCERS)


def write_shipments(rng: random.Random) -> None:
    rows: list[dict[str, object]] = []
    # 2024: direct cargoes from the Czech smelter (the "fingerprint").
    for i in range(1, 9):
        rows.append(
            {
                "cargo_id": f"S24-{i:03d}",
                "date": f"2024-{i + 2:02d}-15",
                "exporter": "Bohemia Ferroalloys a.s.",
                "declared_origin": "CZ",
                "port_of_lading": "Rotterdam",
                "port_of_discharge": "Houston",
                "consignee": "Gulfcoast Alloy Trading LLC",
                "net_weight_kg": 20000 + 1000 * (i % 3),
                "packaging": "steel drums 250 kg",
                "v_content_pct": 80,
                "lump_size_mm": "10-50",
            }
        )
    # 2026: three cargoes declare Alpine Vantage / Germany; fifteen list the exporter as unknown.
    for i in range(1, 19):
        alpine = i in (2, 7, 13)
        rows.append(
            {
                "cargo_id": f"S26-{i:03d}",
                "date": f"2026-{(i - 1) // 2 + 1:02d}-{5 + i:02d}",
                "exporter": "Alpine Vantage Metals AG" if alpine else "UNKNOWN",
                "declared_origin": "DE" if alpine else "NL",
                "port_of_lading": "Rotterdam" if not alpine else "Hamburg",
                "port_of_discharge": "Houston" if i % 4 else "New Orleans",
                "consignee": "Gulfcoast Alloy Trading LLC" if i % 3 else "UNKNOWN",
                "net_weight_kg": 20000 + 1000 * (i % 3),
                "packaging": "steel drums 250 kg",
                "v_content_pct": 80,
                "lump_size_mm": "10-50",
            }
        )
    # Control: Brazilian cargoes with a different fingerprint.
    for i in range(1, 5):
        rows.append(
            {
                "cargo_id": f"B26-{i:03d}",
                "date": f"2026-{i * 2:02d}-20",
                "exporter": "Serra Vanádio S.A.",
                "declared_origin": "BR",
                "port_of_lading": "Santos",
                "port_of_discharge": "Baltimore",
                "consignee": "Lakeshore Steel Corp",
                "net_weight_kg": 24000,
                "packaging": "big bags 1000 kg",
                "v_content_pct": 78,
                "lump_size_mm": "5-40",
            }
        )
    rng.shuffle(rows)
    rows.sort(key=lambda r: str(r["date"]))
    SHIP.mkdir(parents=True, exist_ok=True)
    with (SHIP / "shipments.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_certificate(path: Path, fields: list[tuple[str, str]], title: str) -> None:
    img = Image.new("RGB", (900, 620), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=18)
    draw.rectangle((20, 20, 880, 600), outline="black", width=3)
    draw.text((40, 40), title, fill="black", font=font)
    draw.text((40, 75), "SYNTHETIC DEMO DOCUMENT - NOT A REAL CERTIFICATE", fill="red", font=small)
    y = 130
    for label, value in fields:
        draw.text((40, y), f"{label}:", fill="black", font=small)
        draw.text((330, y), value, fill="black", font=small)
        y += 42
    IMAGES.mkdir(parents=True, exist_ok=True)
    img.save(path)


def write_certificates() -> None:
    write_certificate(
        IMAGES / "coo-alpine-2026-03.png",
        [
            ("1. Exporter", "Alpine Vantage Metals AG, Zug CH"),
            ("2. Consignee", "Gulfcoast Alloy Trading LLC, Houston"),
            ("3. Country of origin", "GERMANY"),
            ("4. Goods", "Ferrovanadium FeV80, lumps 10-50 mm"),
            ("5. HS code", "7202.92"),
            ("6. Net weight", "21 000 kg in steel drums"),
            ("7. Issued by", "Chamber of Commerce (illegible stamp)"),
            ("8. Date", "2026-03-11"),
        ],
        "CERTIFICATE OF ORIGIN  No. DE-2026-0311",
    )
    write_certificate(
        IMAGES / "coo-donau-2026-02.png",
        [
            ("1. Exporter", "Donau Legierungen GmbH, Linz AT"),
            ("2. Consignee", "Lakeshore Steel Corp, Lorain OH"),
            ("3. Country of origin", "AUSTRIA"),
            ("4. Goods", "Ferrovanadium FeV80, lumps 10-50 mm"),
            ("5. HS code", "7202.92"),
            ("6. Net weight", "22 000 kg in big bags"),
            ("7. Issued by", "Wirtschaftskammer Oberoesterreich"),
            ("8. Date", "2026-02-02"),
        ],
        "CERTIFICATE OF ORIGIN  No. AT-OOE-2026-0202",
    )


def main() -> None:
    rng = random.Random(SEED)
    write_flows(rng)
    write_shipments(rng)
    write_certificates()
    print("synthetic data written to", ROOT / "data")


if __name__ == "__main__":
    main()
