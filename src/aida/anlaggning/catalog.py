"""The infrastructure catalogue: material rows, machines, sinks and measures.

Two data files, both committed:
- data/anlaggning/faktorer.json, written by scripts/bygg_anlaggning_faktorer.py
  from mark och infra's Excel tool. Every row carries its sources and years.
- data/anlaggning/atgarder.json, the measures the model may propose, written by
  hand from the Excel tool's hidden case studies and its catalogue pairs.

Loaded once per process. load_* validate the shape so that a hand edit that
breaks a file fails loudly at the first request, not as a wrong number.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "anlaggning"
FACTORS_FILE = DATA_DIR / "faktorer.json"
MEASURES_FILE = DATA_DIR / "atgarder.json"

FUELS = ("diesel", "hvo", "el")
MEASURE_KINDS = ("byt_post", "drivmedel", "fallstudie")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@lru_cache(maxsize=1)
def load_factors() -> dict:
    data = json.loads(FACTORS_FILE.read_text(encoding="utf-8"))
    ids: set[str] = set()
    for p in data["poster"] + data["kolsänkor"]:
        assert p["id"] not in ids, f"dubbelt id {p['id']}"
        ids.add(p["id"])
        assert _finite(p["a1a3_kg_per_enhet"]), p["id"]
        assert _finite(p["transportvikt_kg_per_enhet"]) and p["transportvikt_kg_per_enhet"] >= 0, p["id"]
        assert _finite(p["transport_km"]) and p["transport_km"] >= 0, p["id"]
        assert p["källor"], f"{p['id']} saknar källa"
    for m in data["maskiner"]:
        assert m["id"] not in ids, f"dubbelt id {m['id']}"
        ids.add(m["id"])
        assert "diesel" in m["drivmedel"], m["id"]
        for fuel, v in m["drivmedel"].items():
            assert fuel in FUELS and _finite(v) and v >= 0, (m["id"], fuel)
    assert _finite(data["transport"]["lastbil_diesel_kg_per_kgkm"])
    return data


@lru_cache(maxsize=1)
def index() -> dict[str, dict]:
    """id -> entry, with 'slag' set to 'post', 'maskin' or 'kolsänka'."""
    data = load_factors()
    out: dict[str, dict] = {}
    for p in data["poster"]:
        out[p["id"]] = {**p, "slag": "post"}
    for m in data["maskiner"]:
        out[m["id"]] = {**m, "slag": "maskin", "kategori": "Fordon/arbetsmaskiner"}
    for s in data["kolsänkor"]:
        out[s["id"]] = {**s, "slag": "kolsänka"}
    return out


@lru_cache(maxsize=1)
def load_measures() -> list[dict]:
    measures = json.loads(MEASURES_FILE.read_text(encoding="utf-8"))["åtgärder"]
    idx = index()
    seen: set[str] = set()
    for m in measures:
        assert m["id"] not in seen, f"dubbelt åtgärds-id {m['id']}"
        seen.add(m["id"])
        assert m["typ"] in MEASURE_KINDS, m["id"]
        assert m.get("titel") and m.get("källa"), m["id"]
        if m["typ"] == "byt_post":
            for pair in m["byten"]:
                a, b = idx.get(pair["från"]), idx.get(pair["till"])
                assert a and b, (m["id"], pair)
                assert a["slag"] == b["slag"] == "post", (m["id"], pair)
                assert a["enhet"] == b["enhet"], (m["id"], pair, a["enhet"], b["enhet"])
        elif m["typ"] == "drivmedel":
            mach = idx.get(m["maskin"])
            assert mach and mach["slag"] == "maskin", m["id"]
            assert m["drivmedel"] in mach["drivmedel"], m["id"]
    return measures


def measures_by_id() -> dict[str, dict]:
    return {m["id"]: m for m in load_measures()}


def public_catalog() -> dict:
    """What the browser needs to show and edit rows: no derivation internals."""
    data = load_factors()
    rows = []
    for e in index().values():
        rows.append({
            "id": e["id"], "slag": e["slag"], "kategori": e.get("kategori", ""),
            "namn": e["namn"], "enhet": e["enhet"],
            "i_referens": e.get("i_referens", e["slag"] == "maskin"),
            "a1a3_kg_per_enhet": e.get("a1a3_kg_per_enhet"),
            "transport_km": e.get("transport_km"),
            "drivmedel": sorted(e.get("drivmedel", {})) if e["slag"] == "maskin" else [],
            "källor": e.get("källor", []),
            "osäker": e.get("osäker", ""),
        })
    return {
        "källa": data["meta"]["källa"],
        "poster": rows,
        "åtgärder": load_measures(),
        "jämförelse": data["jämförelse"],
    }
