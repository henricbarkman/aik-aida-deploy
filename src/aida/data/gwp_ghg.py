"""GWP-GHG A1-A3 for a catalog row, the indicator Boverket's database uses.

Boverket's climate database is GWP-GHG (DECISIONS.md 3, correction of
2026-11-02), declared to EN 15804+A1 with IPCC AR4 factors. The catalog's
`gwp_a1a3` is GWP-fossil. The typvärde stands in for a Boverket value where
Boverket has none, so it is computed on GWP-GHG (DECISIONS.md 26). EN 15804+A2
declarations under the International EPD System report GWP-GHG for exactly that
continuity: "the same GWP indicator as in A1 (almost, the difference is that
CFs are from IPCC 2013 instead of IPCC 2007)" (EPD International, "Differences
between new and old versions of EN 15804", 2020). GWP-GHG counts every
greenhouse gas except biogenic CO2: GWP-total with the characterisation factor
of biogenic CO2 set to zero.

Per row, in order:

1. `declared`: the declaration's own GWP-GHG A1-A3 (Environdec "GWP-GHG", EPD
   Norge "GWP-IOBC/GHG"), or the row's value when the catalog already took it
   on GWP-GHG (`gwp_basis == "ghg"`).
   A declared figure under _GHG_FLOOR of fossil + luluc is not that indicator
   and counts as none (DECISIONS.md 28).
2. `fossil+luluc`: when it declares none, GWP-fossil + GWP-luluc, the same
   indicator less biogenic methane, which is negligible in A1-A3 for building
   products (scripts/enrich_gwp_ghg.py --report measures the gap on the rows
   that declare both).
3. None, when neither is there (the hand-entered rows from PDFs). The typvärde
   then uses `gwp_a1a3`, and its payload counts how many products that was.

The registries declare per reference flow and the catalog row may be per kg of
it, so the figure is carried over as a ratio: GHG / fossil in the declaration,
times the row's own `gwp_a1a3`.
"""

from __future__ import annotations

# A declaration whose GHG row is far from its fossil row is not reporting the
# same quantity on the two rows (a misfiled value, the fault
# build_epd_alternatives.luluc_misfiled catches for luluc). Such a row keeps its
# fossil figure. GWP-GHG adds land use and biogenic methane to GWP-fossil, so it
# is seldom much below it: under half are the declarations that put ~0 or a
# negative fossil figure on one of the rows (carpet tiles with GHG 4e-7, timber
# whose "fossil" row is the total with stored carbon). Since 2026-12-05 the
# floor below (_GHG_FLOOR) catches a low GHG row first, while the declaration
# has a positive fossil + luluc to fall back on; the lower bound is left for a
# negative or near-zero fossil row. Above, the catalog's
# declarations (measured 2026-12-01) run without a break up to 2.2, wool carpets
# and felt screens, where sheep methane counts in GHG, then jump to 4.5 and 6.2,
# brass fittings and a veneered chair, which have no animal fibre. The upper
# bound sits in that gap.
_PLAUSIBLE_RATIO = (0.5, 3.0)

# GWP-GHG is GWP-fossil plus GWP-luluc plus biogenic methane, so a declared GHG
# figure well below fossil + luluc is not that indicator (DECISIONS.md 28). The
# declarations get there two ways: some put GWP-total in the GHG row, biogenic
# uptake included (OPUS doors: GHG 56.8 = total, fossil 89.2), others a figure
# below even the total (Stora Enso's LVL, EPD-IES-0009942: fossil 120.5,
# luluc 1.4, GHG 76.3; weberfloor, Rockfon, Dyo paints). Such a row is read as
# declaring no GHG and falls to fossil + luluc. The margin is not zero because
# the two indicators use different characterisation factors for the gases
# other than CO2 (DECISIONS.md 26), so an honest declaration can sit a few per
# cent under. Among the catalog's 2 530 declarations with GHG and a positive
# fossil + luluc (measured 2026-12-05) the count per hundredth of the ratio
# falls from 23 in 0.95-0.96 to 7 in 0.94-0.95, and stays at 6-16 below; the
# floor sits at that knee.
_GHG_FLOOR = 0.95


def ghg_for(row: dict, detail: dict | None) -> tuple[float | None, str]:
    """(GWP-GHG A1-A3 in the row's own unit, how it was got) or (None, why).

    `detail` has the declaration's A1-A3 figures under "fossil", "ghg" and
    "luluc" (None where it declares none), or "error" when it could not be read.
    """
    if row.get("gwp_basis") == "ghg":
        return row["gwp_a1a3"], "declared"
    if not detail or "error" in detail:
        return None, "none"
    basis = detail.get("fossil")
    if basis is None or abs(basis) < 1e-9:
        return None, "none"
    declared = detail.get("ghg")
    floor = basis + (detail.get("luluc") or 0.0)
    below_floor = declared is not None and floor > 0 and declared < _GHG_FLOOR * floor
    if declared is not None and not below_floor:
        ghg, how = declared, "declared"
    elif detail.get("luluc") is not None:
        ghg, how = basis + detail["luluc"], "fossil+luluc"
    else:
        return None, "implausible" if below_floor else "none"
    ratio = ghg / basis
    if not _PLAUSIBLE_RATIO[0] <= ratio <= _PLAUSIBLE_RATIO[1]:
        return None, "implausible"
    return round(row["gwp_a1a3"] * ratio, 6), how
