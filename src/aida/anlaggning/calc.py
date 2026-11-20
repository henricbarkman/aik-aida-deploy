"""All arithmetic for anläggningsläget. No model is called here.

Per row, like mark och infra's Excel tool:
    A1-A3 = quantity x value per unit (or the user's own value, e.g. 0 for reuse)
    A4    = quantity x transport weight per unit x km x truck factor
    A5    = quantity x machine factor for the chosen fuel (machine rows only)

Where AIda deliberately differs from the Excel tool (the three corrections,
2026-11-14; DIFFERENCES below is the list the UI and the PR show):
1. The change in percent is divided by the reference total. Excel divides by
   the improved total, so 100 -> 70 tonnes showed as 43 % instead of 30 %.
2. The improved calculation's machines are added to its total. Excel
   subtracts them, so the same machines in both calculations read as a cut.
3. Machines run on diesel unless the user chooses HVO or el for that row, in
   both calculations. Excel's improved sheet silently uses HVO for every
   diesel machine (8.26 instead of 36.94 kg per hour for a digger).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from aida.anlaggning import catalog

DIFFERENCES = [
    {
        "id": "procent_mot_referens",
        "titel": "Procenten räknas mot referensen",
        "excel": "Excel delar skillnaden med den klimatförbättrade kalkylen. En minskning från 100 till 70 ton visas som 43 procent.",
        "aida": "AIda delar med referenskalkylen: 100 till 70 ton är 30 procent.",
    },
    {
        "id": "maskiner_laggs_till",
        "titel": "Maskinerna i den förbättrade kalkylen läggs till",
        "excel": "Excel drar av arbetsmaskinerna i den förbättrade kalkylen i stället för att lägga till dem, så samma maskiner i båda kalkylerna ser ut som en minskning.",
        "aida": "AIda lägger till maskinerna i båda kalkylerna.",
    },
    {
        "id": "diesel_om_inget_annat_valts",
        "titel": "Maskinerna går på diesel om du inte väljer något annat",
        "excel": "Excels förbättrade kalkyl räknar tyst med HVO för grävmaskin, dumper och asfaltsutläggare, utan att det står någonstans.",
        "aida": "AIda räknar diesel i båda kalkylerna tills du väljer HVO eller el på raden. Valet syns i resultatet.",
    },
]

DEFAULT_FUEL = "diesel"
MAX_QUANTITY = 1e9


class CalcError(ValueError):
    """A row the calculator cannot count. The message is for the user."""


@dataclass
class Line:
    item_id: str
    quantity: float
    transport_km: float | None = None  # own distance, replaces the default
    own_a1a3: float | None = None  # own value per unit, e.g. 0 for reused material
    fuel: str | None = None  # machine rows: diesel, hvo or el
    note: str = ""
    source: str = ""  # where the quantity came from (user, or a quote the model cited)

    @classmethod
    def from_dict(cls, d: dict) -> Line:
        if not isinstance(d, dict):
            raise CalcError("En rad saknar innehåll.")

        def opt(key):
            v = d.get(key)
            return None if v in (None, "") else v

        return cls(
            item_id=str(d.get("item_id") or d.get("id") or ""),
            quantity=d.get("quantity", d.get("mängd", 0)),
            transport_km=opt("transport_km"),
            own_a1a3=opt("own_a1a3"),
            fuel=opt("fuel"),
            note=str(d.get("note") or "")[:300],
            source=str(d.get("source") or "")[:500],
        )


def _number(value, what: str, *, allow_negative: bool = False) -> float:
    if isinstance(value, bool):
        raise CalcError(f"{what} måste vara ett tal.")
    if isinstance(value, str):
        value = value.strip().replace(" ", "").replace(",", ".")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise CalcError(f"{what} måste vara ett tal.") from None
    if not math.isfinite(x):
        raise CalcError(f"{what} måste vara ett tal.")
    if x < 0 and not allow_negative:
        raise CalcError(f"{what} kan inte vara negativ.")
    if abs(x) > MAX_QUANTITY:
        raise CalcError(f"{what} är orimligt stor.")
    return x


def row_result(line: Line) -> dict:
    entry = catalog.index().get(line.item_id)
    if entry is None:
        raise CalcError(f"Okänd post: {line.item_id!r}.")
    name = entry["namn"]
    qty = _number(line.quantity, f"Mängden för {name}")
    a1a3 = a4 = a5 = 0.0
    fuel = None
    a1a3_per_unit = None
    km = None
    if entry["slag"] == "maskin":
        fuel = line.fuel or DEFAULT_FUEL
        factors = entry["drivmedel"]
        if not isinstance(fuel, str) or fuel not in factors:
            raise CalcError(f"{name} kan inte räknas med drivmedlet {fuel!r}.")
        a5 = qty * factors[fuel]
    else:
        if line.own_a1a3 is not None:
            a1a3_per_unit = _number(line.own_a1a3, f"Egen klimatpåverkan för {name}",
                                    allow_negative=entry["slag"] == "kolsänka")
        else:
            a1a3_per_unit = entry["a1a3_kg_per_enhet"]
        km = entry["transport_km"] if line.transport_km is None else _number(
            line.transport_km, f"Transportavståndet för {name}")
        truck = catalog.load_factors()["transport"]["lastbil_diesel_kg_per_kgkm"]
        a1a3 = qty * a1a3_per_unit
        a4 = qty * entry["transportvikt_kg_per_enhet"] * km * truck
    return {
        "item_id": entry["id"], "slag": entry["slag"], "kategori": entry.get("kategori", ""),
        "namn": name, "enhet": entry["enhet"], "mängd": qty,
        "a1a3_per_enhet": a1a3_per_unit, "transport_km": km, "drivmedel": fuel,
        "egen_a1a3": line.own_a1a3 is not None, "eget_avstånd": line.transport_km is not None,
        "a1a3_kg": a1a3, "a4_kg": a4, "a5_kg": a5, "total_kg": a1a3 + a4 + a5,
        "källor": entry.get("källor", []), "osäker": entry.get("osäker", ""),
        "notering": line.note, "underlag": line.source,
    }


def scenario(lines: list[Line]) -> dict:
    """One calculation (reference or improved). Sinks are counted apart, as in
    Excel: biokol is reported next to the result, never netted into it."""
    rows = [row_result(line) for line in lines]
    counted = [r for r in rows if r["slag"] != "kolsänka"]
    sinks = [r for r in rows if r["slag"] == "kolsänka"]
    by_cat: dict[str, float] = {}
    for r in counted:
        by_cat[r["kategori"]] = by_cat.get(r["kategori"], 0.0) + r["total_kg"]
    a1a3 = sum(r["a1a3_kg"] for r in counted)
    a4 = sum(r["a4_kg"] for r in counted)
    a5 = sum(r["a5_kg"] for r in counted)
    return {
        "rader": rows,
        "a1a3_kg": a1a3, "a4_kg": a4, "a5_kg": a5, "total_kg": a1a3 + a4 + a5,
        "per_kategori": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])),
        "kolsänkor_kg": sum(r["total_kg"] for r in sinks),
    }


def compare(reference: list[Line], improved: list[Line]) -> dict:
    ref, imp = scenario(reference), scenario(improved)
    diff = imp["total_kg"] - ref["total_kg"]
    pct = (diff / ref["total_kg"] * 100.0) if ref["total_kg"] > 0 else None
    per_capita = catalog.load_factors()["jämförelse"]["svensk_per_capita_ton_per_år"]
    return {
        "referens": ref,
        "förbättrad": imp,
        "skillnad_kg": diff,
        "skillnad_procent": pct,
        "motsvarar_svenskars_årsutsläpp": (-diff / 1000.0) / per_capita,
        "per_capita_ton": per_capita,
        "skillnader_mot_excel": DIFFERENCES,
    }


def lines_from(payload) -> list[Line]:
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise CalcError("Raderna måste vara en lista.")
    if len(payload) > 500:
        raise CalcError("För många rader.")
    return [Line.from_dict(d) for d in payload]
