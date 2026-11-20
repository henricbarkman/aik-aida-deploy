"""The model reads a project description and proposes rows and measures.

It proposes, it never calculates: the answer is a list of catalogue rows with
quantities, each with the words in the description the quantity rests on (or
an explicit assumption), plus the ids of measures worth trying and questions
for the user. validate() then keeps only what the catalogue knows, and
calc.py counts. Same split as PAC and CAIA.
"""

from __future__ import annotations

import logging
import math

from aida.anlaggning import catalog
from aida.anlaggning.calc import MAX_QUANTITY, Line
from aida.anlaggning.measures import applicable
from aida.api_client import DEFAULT_MODEL, EFFORT_MEDIUM, REASONING_MAX_TOKENS, call_model, extract_text, get_client
from aida.llm_json import extract_json_object

logger = logging.getLogger(__name__)

MAX_DESCRIPTION = 30_000

SYSTEM = """Du är AIda i anläggningsläget. Du hjälper projektledare och miljösamordnare på mark- och infrastrukturprojekt i Karlstads kommun att göra en klimatkalkyl för ett anläggningsprojekt: gata, gång- och cykelväg, VA, park, lekplats.

Din uppgift är att läsa projektbeskrivningen (och en mängdförteckning om den finns) och föreslå rader till REFERENSKALKYLEN: hur projektet byggs om inga särskilda klimatåtgärder görs. Du räknar ALDRIG klimatpåverkan. Det gör koden. Du föreslår bara vilka poster ur katalogen som ingår och hur stora mängderna är.

Regler:
- Använd bara post-id ur katalogen nedan. Saknas något i katalogen: lägg det under "saknas" i stället för att välja en post som inte stämmer.
- Referenskalkylen ska bestå av vanliga, konventionella poster (märkta "ref" i katalogen). Klimatförbättrade produkter, återbruk och kravnivåer hör till åtgärderna.
- Mängden ska vara i postens enhet. Räkna om själv när beskrivningen anger något annat (t.ex. meter gata gånger bredd blir kvadratmeter), och skriv hur i "underlag".
- "underlag" är antingen ett ordagrant citat ur beskrivningen som mängden bygger på, eller börjar med "Antagande:" och säger vad du antog. Hitta aldrig på ett citat.
- Maskiner (grävmaskin, dumper/lastbil i timmar, asfaltsutläggare i kvadratmeter) tas med bara om beskrivningen ger något att uppskatta dem från. Räkna dem som diesel.
- Föreslå åtgärder ur åtgärdslistan som passar projektet, med en mening om varför. Fallstudier föreslår du bara när projektet har den sortens arbete (ledningar som kan relinas, schakt för ledning, tjäle, avlopp till flera fastigheter).
- Ställ högst tre frågor, bara sådana vars svar skulle ändra en mängd eller ett val mycket.

Svara bara med JSON i den här formen:
{
  "projekt": {"namn": "kort namn", "typ": "t.ex. GC-väg, gata, VA-ledning, park"},
  "rader": [{"post": "<id>", "mängd": <tal>, "underlag": "<citat eller Antagande: ...>"}],
  "åtgärder": [{"id": "<åtgärds-id>", "varför": "<en mening>"}],
  "frågor": ["<fråga>"],
  "saknas": ["<sådant i beskrivningen som katalogen inte har>"]
}"""


def catalog_prompt() -> str:
    lines = ["KATALOG (id | kategori | namn | enhet | ref = vanlig post för referenskalkylen):"]
    for e in catalog.index().values():
        if e["slag"] == "kolsänka":
            continue
        ref = "ref" if e.get("i_referens", e["slag"] == "maskin") else ""
        lines.append(f"{e['id']} | {e.get('kategori', '')} | {e['namn']} | {e['enhet']} | {ref}")
    lines.append("")
    lines.append("ÅTGÄRDER (id | typ | titel):")
    for m in catalog.load_measures():
        lines.append(f"{m['id']} | {m['typ']} | {m['titel']}")
    return "\n".join(lines)


def _quantity(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        v = v.strip().replace(" ", "").replace(",", ".")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x < 0 or x > MAX_QUANTITY:
        return None
    return x


def _list(v) -> list:
    return v if isinstance(v, list) else []


def validate(raw: dict) -> dict:
    """Keep what the catalogue knows; say what was dropped and why."""
    if not isinstance(raw, dict):
        raw = {}
    idx = catalog.index()
    measures = catalog.measures_by_id()
    rows, dropped = [], []
    seen: dict[str, int] = {}
    for r in _list(raw.get("rader")):
        if not isinstance(r, dict):
            continue
        pid = str(r.get("post") or "")
        entry = idx.get(pid)
        qty = _quantity(r.get("mängd"))
        if entry is None or entry["slag"] == "kolsänka":
            dropped.append({"post": pid, "skäl": "finns inte i katalogen"})
            continue
        if qty is None or qty == 0:
            dropped.append({"post": pid, "skäl": "mängden är inte ett positivt tal"})
            continue
        source = str(r.get("underlag") or "").strip()[:500] or "Antagande: inget underlag angivet"
        if pid in seen:  # the same row twice: add the quantities, keep both sources
            prev = rows[seen[pid]]
            prev["quantity"] = min(prev["quantity"] + qty, MAX_QUANTITY)
            prev["source"] = f"{prev['source']} + {source}"[:500]
            continue
        seen[pid] = len(rows)
        rows.append({"item_id": pid, "quantity": qty, "source": source})
    ref_lines = [Line(r["item_id"], r["quantity"]) for r in rows]
    proposed, dropped_measures = [], []
    for m in _list(raw.get("åtgärder")):
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id") or "")
        if mid not in measures:
            dropped_measures.append({"id": mid, "skäl": "finns inte i åtgärdslistan"})
            continue
        if not applicable(ref_lines, measures[mid]):
            dropped_measures.append({"id": mid, "skäl": "ingen rad i referenskalkylen som åtgärden gäller"})
            continue
        if any(p["id"] == mid for p in proposed):
            continue
        proposed.append({"id": mid, "varför": str(m.get("varför") or "")[:300]})
    project = raw.get("projekt") if isinstance(raw.get("projekt"), dict) else {}
    return {
        "projekt": {"namn": str(project.get("namn") or "")[:120], "typ": str(project.get("typ") or "")[:80]},
        "rader": rows,
        "åtgärder": proposed,
        "frågor": [str(q)[:300] for q in _list(raw.get("frågor"))[:3] if q],
        "saknas": [str(s)[:200] for s in _list(raw.get("saknas"))[:20] if s],
        "bortsorterat": {"rader": dropped, "åtgärder": dropped_measures},
    }


def propose(description: str, client=None) -> dict:
    description = (description or "").strip()[:MAX_DESCRIPTION]
    response = call_model(
        client or get_client(),
        model=DEFAULT_MODEL,
        max_tokens=REASONING_MAX_TOKENS,
        effort=EFFORT_MEDIUM,
        system=[{"type": "text", "text": SYSTEM}, {"type": "text", "text": catalog_prompt()}],
        messages=[{"role": "user", "content": f"Projektbeskrivning:\n\n{description}"}],
    )
    raw = extract_json_object(extract_text(response), what="förslaget till anläggningskalkyl")
    return validate(raw)
