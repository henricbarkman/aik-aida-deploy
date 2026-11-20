"""Apply measures to a reference calculation, in code.

A measure of type byt_post swaps rows for others with the same unit and keeps
the quantity; drivmedel sets a machine's fuel; fallstudie is information only
and changes no row. The model may propose measures but never applies them:
this module does, so the improved calculation is reproducible from the
reference rows and the list of chosen measure ids.
"""

from __future__ import annotations

from dataclasses import replace

from aida.anlaggning import catalog
from aida.anlaggning.calc import CalcError, Line


def applicable(reference: list[Line], measure: dict) -> bool:
    ids = {line.item_id for line in reference}
    if measure["typ"] == "byt_post":
        return any(pair["från"] in ids for pair in measure["byten"])
    if measure["typ"] == "drivmedel":
        return measure["maskin"] in ids
    return True


def apply(reference: list[Line], measure_ids: list[str]) -> dict:
    """The improved rows: the reference with the chosen measures laid on, in
    the order given. A later swap of the same row wins over an earlier one."""
    by_id = catalog.measures_by_id()
    unknown = [m for m in measure_ids if m not in by_id]
    if unknown:
        raise CalcError(f"Okänd åtgärd: {', '.join(unknown)}.")
    rows = [replace(line, source=line.source or "referenskalkylen") for line in reference]
    applied, not_applicable, information = [], [], []
    for mid in measure_ids:
        m = by_id[mid]
        if m["typ"] == "fallstudie":
            information.append(mid)
            continue
        changed = False
        new_rows = []
        for line in rows:
            if m["typ"] == "byt_post":
                swap = next((p["till"] for p in m["byten"] if p["från"] == line.item_id), None)
                if swap:
                    # A swap changes the product, so a value of one's own for the
                    # old product does not carry over; an own distance does.
                    line = replace(line, item_id=swap, own_a1a3=None,
                                   note=f"{m['titel']}", source=line.source)
                    changed = True
            elif m["typ"] == "drivmedel" and line.item_id == m["maskin"]:
                line = replace(line, fuel=m["drivmedel"], note=m["titel"])
                changed = True
            new_rows.append(line)
        rows = new_rows
        (applied if changed else not_applicable).append(mid)
    return {"rader": rows, "tillämpade": applied, "ej_tillämpliga": not_applicable,
            "fallstudier": information}
