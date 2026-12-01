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
# whose "fossil" row is the total with stored carbon). Above, the catalog's
# declarations (measured 2026-12-01) run without a break up to 2.2, wool carpets
# and felt screens, where sheep methane counts in GHG, then jump to 4.5 and 6.2,
# brass fittings and a veneered chair, which have no animal fibre. The upper
# bound sits in that gap.
_PLAUSIBLE_RATIO = (0.5, 3.0)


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
    if detail.get("ghg") is not None:
        ghg, how = detail["ghg"], "declared"
    elif detail.get("luluc") is not None:
        ghg, how = basis + detail["luluc"], "fossil+luluc"
    else:
        return None, "none"
    ratio = ghg / basis
    if not _PLAUSIBLE_RATIO[0] <= ratio <= _PLAUSIBLE_RATIO[1]:
        return None, "implausible"
    return round(row["gwp_a1a3"] * ratio, 6), how
