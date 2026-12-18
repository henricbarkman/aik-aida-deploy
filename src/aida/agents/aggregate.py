"""Aggregate agent: computes totals from user selections."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict

from aida.models import AggregateResult, Project, Selections


def _number(value) -> float | None:
    """A figure as a float, or None when there is no usable figure.

    bool is excluded on purpose: True is an int to Python and would sum as 1.
    NaN and ±inf are no figure either; inf made round() raise in the chat state.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def article_price(alt: dict | None) -> float:
    """The per-article asking price of a Palats row, or 0 for any other row.

    Such a row ("725 kr/st *") prices one listed article for a component counted
    in m2, lm or kg, so it is not the component's cost and must never be summed
    as one. Rows built since 2026-09-30 carry it in `article_price_sek` with
    cost_sek 0. Analyses saved before that hold it in cost_sek, and the only
    trace of what it is is the trailing " *" on a Palats row: read those the same
    way, so an old analysis stops reporting a 29 000 kr saving on a floor.
    """
    if not isinstance(alt, dict):
        return 0.0
    price = _number(alt.get("article_price_sek"))
    if price is not None and price > 0:
        return price
    legacy = (
        "article_price_sek" not in alt
        and str(alt.get("name") or "").rstrip().endswith("*")
        and str(alt.get("source") or "").startswith("[Palats]")
    )
    cost = _number(alt.get("cost_sek"))
    return cost if legacy and cost is not None and cost > 0 else 0.0


# NollCO2 is the method the baseline follows, not where its figures come from.
# Until 2026-12-01 every baseline choice carried "NollCO2" as its source, the
# report's Källa column printed it, and the report model went on to write that
# Boverket and Environdec "had not been used", for figures that came from
# exactly those two. These are the placeholders a baseline row may still carry
# (saved analyses, and the "N/A" of an accessory's "Inga alternativ jämförs"
# row); the real source is read off the analysis' baseline instead.
BASELINE_METHOD = "NollCO2"
_PLACEHOLDER_SOURCES = {"", BASELINE_METHOD, "N/A"}
BASELINE_SOURCE_UNKNOWN = "Baslinjens referensvärde (källan sparades inte med analysen)"
BASELINE_SOURCE_MANUAL = "Manuellt angivet värde"


def is_baseline_choice(alt: dict | None) -> bool:
    """True when the chosen figure is the component's own baseline figure,
    also for selections saved before the type travelled with them."""
    if not isinstance(alt, dict):
        return False
    return (alt.get("alternative_type") == "baseline" or alt.get("name") == "Baslinje"
            or str(alt.get("source") or "") == BASELINE_METHOD)


def is_preserve_choice(alt: dict | None) -> bool:
    """True when the part is kept or repaired instead of replaced, whether the
    user clicked the row or said so. The source is read too, for selections saved
    before the type travelled with them."""
    if not isinstance(alt, dict):
        return False
    from aida.data.bevara import SOURCE_PREFIX

    return (alt.get("alternative_type") == "preserve"
            or str(alt.get("source") or "").startswith(SOURCE_PREFIX))


def whole(value: float) -> int:
    """Half up, like the browser's Math.round, so the two never differ by one."""
    return math.floor(value + 0.5)


def saving_split(total: float, baseline: float, preserved: float) -> tuple[int, int, int]:
    """(saving, preserved, better material) in whole kilos that add up on the page.

    The saving is the difference between the two totals as they are printed, and
    the kilo that rounding leaves over goes to the larger part. The browser's
    savingSplit is the twin.
    """
    saving = whole(baseline) - whole(total)
    kept, material = whole(preserved), whole(baseline - total - preserved)
    left = saving - kept - material
    if abs(kept) >= abs(material):
        kept += left
    else:
        material += left
    return saving, kept, material


def _real_source(value) -> str:
    text = str(value or "").strip()
    return "" if text in _PLACEHOLDER_SOURCES else text


def baseline_source(alt: dict | None, baseline_row: dict | None = None) -> str:
    """Where a baseline choice's climate figure comes from, in words.

    A manual override first: the figure is then nobody's database value. Then
    the analysis' baseline row, which is current even when the selection was
    made before a rerun, then what the selection itself carries, and last a
    sentence that says the source was not kept rather than naming the method.
    """
    alt = alt if isinstance(alt, dict) else {}
    if alt.get("co2e_override"):
        return BASELINE_SOURCE_MANUAL
    return (_real_source((baseline_row or {}).get("source"))
            or _real_source(alt.get("source")) or BASELINE_SOURCE_UNKNOWN)


def baseline_rows(baseline: dict | None) -> dict:
    """The analysis' baseline rows by component id."""
    out = {}
    for b in (baseline or {}).get("components") or []:
        if isinstance(b, dict) and b.get("component_id"):
            out[b["component_id"]] = b
    return out


def kept_row(pc, baseline_row: dict | None, shown: dict | None = None) -> dict | None:
    """The keep row a part the user said stays stands on until something else is
    chosen (DECISIONS 29), or None.

    The same rule as the browser's keptRow, for the places that do not have the
    sheet's rows: the report's fallback, and Uppföljning, where the plan counted
    a kept washbasin as a new one (Daniel's shower room, 2026-12-17). `shown` is
    the component as the alternatives step left it; its row wins, so the plan is
    the one on screen. Otherwise the row is worked out again, which needs no
    model call.
    """
    from aida.data import bevara

    if not bevara.is_kept(getattr(pc, "existing_condition", "")):
        return None
    row = next((a for a in (shown or {}).get("alternatives") or []
                if isinstance(a, dict) and a.get("alternative_type") == "preserve"
                and _number(a.get("co2e_kg")) is not None), None)
    if row is None:
        from aida.agents.alternatives import preserve_row

        made = preserve_row(pc, baseline_row or {})
        if made is None:
            return None
        row = asdict(made)
    return {"name": row.get("name", ""), "co2e_kg": row.get("co2e_kg"),
            "cost_sek": _number(row.get("cost_sek")) or 0, "source": row.get("source", ""),
            "price_basis": row.get("price_basis") or "",
            "alternative_type": "preserve", "kept_by_user": True}


def fill_default_selections(payload: dict | None, project: Project,
                            baseline: dict | None) -> dict:
    """The selections payload with the baseline standing in for every project
    component that has no choice, marked `by_default`.

    Testgruppen 2026-10-12: the report needed a choice on every component, and
    a component without one counted as nothing at all. Now it counts as the
    conventional material, and the report says which components stand there by
    default. The browser fills the components it has alternatives for
    (selectionsWithDefaults); this fills the rest from the baseline, such as a
    component whose alternatives step failed. Before the overrides are laid on,
    so a manual baseline figure reaches a default the same way it reaches a
    chosen "Baslinje". A component without a baseline figure stays unchosen.
    """
    comps = [c for c in (payload or {}).get("components") or [] if isinstance(c, dict)]
    chosen = {c.get("id") for c in comps}
    figures = baseline_rows(baseline)
    for pc in project.components:
        b = figures.get(pc.id)
        if pc.id in chosen or b is None or _number(b.get("co2e_kg")) is None:
            continue
        cost = _number(b.get("cost_sek")) or 0
        chosen = kept_row(pc, b) or {
            "name": "Baslinje", "co2e_kg": b["co2e_kg"], "cost_sek": cost,
            "source": baseline_source(None, b), "alternative_type": "baseline",
            "by_default": True,
        }
        comps.append({
            "id": pc.id,
            "name": pc.name,
            "selected_alternative": chosen,
            "baseline_co2e_kg": b["co2e_kg"],
            "baseline_cost_sek": cost,
        })
    return {**(payload or {}), "components": comps}


def compute_aggregate(project: Project, selections: Selections,
                      baseline: dict | None = None) -> AggregateResult:
    """Compute aggregate totals from component selections.

    `baseline` is the analysis' baseline, read only to name the source of a
    baseline choice (baseline_source). Without it a baseline row still gets a
    source, from the selection or the sentence that says it was not kept."""
    total_co2e = 0.0
    total_cost = 0.0
    baseline_co2e = 0.0
    baseline_cost = 0.0
    component_details = []
    # A selected alternative with no price contributes nothing to total_cost.
    # Until 2026-08-20 that was indistinguishable from contributing zero kronor,
    # so a basket where one of two components was unpriced reported a large
    # saving against a full baseline. Track which ones, so every presentation
    # site can say what the total leaves out, and keep a second pair of totals
    # over the subset priced on both sides so a percentage compares like with
    # like. The baseline side got the same rule on 2026-09-30.
    unpriced: list[str] = []
    baseline_unpriced: list[str] = []
    comparable_cost = 0.0
    comparable_baseline_cost = 0.0
    preserved_co2e = 0.0

    by_id = {c.id: c for c in project.components}
    bl_rows = baseline_rows(baseline)
    project_ids = [c.id for c in project.components]
    known_ids = set(project_ids)
    # Components the totals will not cover. Filled in below with every project
    # component that has no selection, or one without a usable climate figure.
    # A stderr line was all this used to produce, and on Vercel nobody reads it.
    counted: set[str] = set()

    for sel in selections.components:
        # Skip selections for components no longer in the project (e.g. a
        # component removed after it was selected). Summing these orphans would
        # silently inflate the totals with phantom components.
        if sel.id not in known_ids:
            print(f"Varning: hoppar över urval för okänd komponent: {sel.id}", file=sys.stderr)
            continue
        alt =sel.selected_alternative if isinstance(sel.selected_alternative, dict) else {}
        alt_co2e = _number(alt.get("co2e_kg"))
        bl_co2e = _number(sel.baseline_co2e_kg)
        if alt_co2e is None or bl_co2e is None:
            # A missing figure is not zero emissions: counted as 0 it became a
            # saving of the whole baseline, and None raised a TypeError that
            # took /api/report down with a 500. Named as "utan val" instead.
            print(f"Varning: urval utan CO2e-värde för {sel.id}, räknas inte", file=sys.stderr)
            continue
        counted.add(sel.id)
        # A per-article reuse price is not the component's cost (see
        # article_price), whichever shape the row was saved in.
        per_article = article_price(alt)
        alt_cost = 0.0 if per_article else max(_number(alt.get("cost_sek")) or 0.0, 0.0)
        bl_cost = max(_number(sel.baseline_cost_sek) or 0.0, 0.0)
        # Keeping a layer costs nothing, and that is known: "Pris saknas" would say
        # the opposite and keep it out of the cost comparison.
        # A recipe's accessories are in the part's installed price, so they have no
        # price of their own to miss, on either side.
        in_part = bool(getattr(by_id.get(sel.id), "recipe_bundle", ""))
        has_price = alt_cost > 0 or alt.get("price_basis") == "none_needed" or in_part
        baseline_has_price = bl_cost > 0 or in_part

        total_co2e += alt_co2e
        total_cost += alt_cost
        baseline_co2e += bl_co2e
        baseline_cost += bl_cost
        preserved = is_preserve_choice(alt)
        if preserved:
            preserved_co2e += bl_co2e - alt_co2e
        if has_price and baseline_has_price:
            comparable_cost += alt_cost
            comparable_baseline_cost += bl_cost
        if not has_price:
            unpriced.append(sel.name)
        if not baseline_has_price:
            baseline_unpriced.append(sel.name)

        component_details.append({
            "id": sel.id,
            "name": sel.name,
            "valt_alternativ": alt.get("name", ""),
            "co2e_kg": alt_co2e,
            "kostnad_sek": alt_cost,
            "baslinje_co2e_kg": bl_co2e,
            "baslinje_kostnad_sek": bl_cost,
            "co2e_besparing_kg": round(bl_co2e - alt_co2e, 1),
            # Explicit, so the report table can print "Pris saknas" instead of
            # formatting a zero that reads as free.
            "pris_saknas": not has_price,
            "baslinje_pris_saknas": not baseline_has_price,
            "pris_i_byggdelen": in_part,
            # The one listed article's price for a per-article reuse pick, so
            # the report can name it next to "Pris saknas" without it ever
            # entering a sum. 0 for every other pick.
            "artikelpris_sek": per_article,
            # A baseline choice names where its figure comes from, never the
            # method (baseline_source).
            "källa": (baseline_source(alt, bl_rows.get(sel.id)) if is_baseline_choice(alt)
                      else alt.get("source", "")),
            # Carried through so the report can state where a reuse figure
            # assumes more stock than Palats holds. None for non-reuse picks
            # and for analyses saved before 2026-08-15.
            "tillgangligt_antal": alt.get("available_quantity"),
            # The listing's amount in the need's own unit when it states an
            # area or length (listing_amount), None otherwise.
            "tillganglig_mangd": alt.get("available_amount"),
            "behov_antal": next(
                (c.quantity for c in project.components if c.id == sel.id), None
            ),
            # The need's unit. Palats counts listed articles, so "1 av 20" is
            # only a comparison when the need is counted in st too (Matilda,
            # 2026-10-12: one listing against 20 m² of floor).
            "behov_enhet": next(
                (c.unit for c in project.components if c.id == sel.id), ""
            ),
            "prisunderlag": alt.get("price_basis", ""),
            # "ghg" when the figure rests on GWP-GHG instead of GWP-fossil, so
            # the report can say so in words rather than leaving "(GWP-GHG)"
            # sitting in the source column as jargon.
            "gwp_underlag": alt.get("gwp_basis", ""),
            # True when the component stands on its baseline because nothing
            # was chosen (fill_default_selections, the browser's
            # selectionsWithDefaults), so the report can name those.
            "standardval": bool(alt.get("by_default")),
            # True when the component stands on its keep row because the user
            # said it stays (DECISIONS 29), not because a row was clicked.
            "behalls_enligt_anvandaren": bool(alt.get("kept_by_user")),
            # Kept or repaired, however it was chosen: its saving is the
            # preserved part of the split (DECISIONS 32).
            "bevarad": preserved,
        })

    # Project order, so the report lists the gaps the way the table shows them.
    missing = [cid for cid in project_ids if cid not in counted]
    if missing:
        print(f"Varning: Komponenter saknar val: {missing}", file=sys.stderr)

    return AggregateResult(
        total_co2e_kg=round(total_co2e, 1),
        total_cost_sek=round(total_cost),
        baseline_total_co2e_kg=round(baseline_co2e, 1),
        baseline_total_cost_sek=round(baseline_cost),
        co2e_savings_kg=round(baseline_co2e - total_co2e, 1),
        cost_difference_sek=round(total_cost - baseline_cost),
        components=component_details,
        unpriced_components=unpriced,
        comparable_cost_sek=round(comparable_cost),
        comparable_baseline_cost_sek=round(comparable_baseline_cost),
        baseline_unpriced_components=baseline_unpriced,
        missing_selection_ids=missing,
        co2e_preserved_kg=round(preserved_co2e, 1),
        exact_kg=(total_co2e, baseline_co2e, preserved_co2e),
    )


def main():
    """CLI entry point for aggregate."""
    if len(sys.argv) < 5 or sys.argv[1] != "--project" or sys.argv[3] != "--selections":
        print("Usage: python -m aida.agents.aggregate --project <project.json> --selections <selections.json>", file=sys.stderr)
        sys.exit(1)

    project_path = sys.argv[2]
    selections_path = sys.argv[4]

    try:
        project = Project.from_json_file(project_path)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Fel: Kunde inte läsa projektfilen: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        selections = Selections.from_json_file(selections_path)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Fel: Kunde inte läsa urvalsfilen: {e}", file=sys.stderr)
        sys.exit(1)

    # Validate that selections reference valid component IDs
    project_ids = {c.id for c in project.components}
    selection_ids = {c.id for c in selections.components}
    invalid_ids = selection_ids - project_ids
    if invalid_ids and not (selection_ids & project_ids):
        print(f"Fel: Komponent-ID i urval matchar inte projektet: {invalid_ids}", file=sys.stderr)
        sys.exit(1)

    result = compute_aggregate(project, selections)
    print(result.to_json())


if __name__ == "__main__":
    main()
