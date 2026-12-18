"""Report agent: generates exportable summary report."""

from __future__ import annotations

import json
import logging
import sys
from datetime import date

from aida import overrides as overrides_mod
from aida.agents.aggregate import compute_aggregate, saving_split, whole
from aida.api_client import (
    DEFAULT_MODEL,
    EFFORT_HIGH,
    REASONING_MAX_TOKENS,
    call_model,
    extract_text,
    get_client,
)
from aida.models import Project, Selections


def cell(text) -> str:
    """A markdown table cell that cannot break its own row.

    Every appendix here is deterministic precisely so a marking cannot go
    missing, and an unescaped "|" would undo that: it splits the row into more
    cells than the table has columns, and the docx exporter drops a row it
    cannot fit. The line saying a figure is not Aida's would vanish from the one
    artifact that leaves the tool, with no error anywhere.

    Component names come from the project and override notes are typed by hand,
    so a pipe is not exotic ("Ramavtal 2024 | pos 14"). GFM and `marked` both
    render the escaped form as a plain pipe.
    """
    return str(text).replace("|", "\\|").replace("\n", " ")


REPORT_SYSTEM_PROMPT = """Du är Aidas rapportgenerator — en byggnadsexpert som skapar strukturerade beslutsunderlag för ombyggnadsprojekt.

Aidas uppdrag är att hjälpa förvaltare och byggledare att hitta renoveringslösningar som kraftigt minskar klimatpåverkan utan att ge avkall på praktiska behov.

Varje rapport ska följa denna rubrikstruktur exakt:

# Klimatanalys: [Projektnamn]

## Sammanfattning
Kort projektbeskrivning, total klimatbesparing (kg CO2e och %), kostnadsjämförelse. Max 4-5 meningar.

## Projektförutsättningar
Byggnadstyp, area, byggår, antal komponenter. Kort och sakligt. Byggåret står i prompten; skriv aldrig att det är okänt när det anges där.

## Baslinjeberäkning
Vad baslinjen representerar (konventionella material, beräknad enligt NollCO2-metoden). Totalt baslinjevärde. NollCO2 är metoden, inte en datakälla: klimatvärdena kommer från de källor som står i komponenttabellens Källa-kolumn.

## Valda alternativ
Komponenttabellen (använd den som ges i prompten). Kort kommentar per komponent om varför alternativet valdes, klimatvinst och eventuella praktiska fördelar.

## Klimatbesparing
Sammanställning av total besparing. Jämförelse mot baslinjen i absoluta tal och procent. Säg hur mycket som kommer av att delar bevaras och hur mycket som kommer av bättre materialval, med promptens siffror.

## Kostnadsbedömning
Totalkostnad jämfört med baslinjen, men bara om prompten anger en totalkostnad. Saknar någon komponent pris redovisas i stället delsumman för de prissatta komponenterna, och vilka som saknar pris. Notera att priser avser uppskattat installerat pris (material + arbete) exkl. moms. Kommentera om det finns Palats-alternativ med styckpris som inte är direkt jämförbara.

## Osäkerheter och begränsningar
Datakällor som använts: de som står i komponenttabellens Källa-kolumn och i listan över datakällor i prompten, varken fler eller färre. Skriv aldrig att en källa som står där inte har använts. Vad som är verifierat vs uppskattat. Att detta är beslutsstöd, inte certifierade beräkningar.

## Rekommendation
Kort rekommendation baserat på analysen.

REGLER:
- Formell svenska, lämplig för tjänsteskrivelser
- Alla siffror med enheter (kg CO2e, SEK)
- Inga anglicismer, inga AI-typiska fraser, inga em-dashes
- Markdown-format"""


def generate_report_markdown(
    project: Project, selections: Selections, overrides: dict | None = None,
    baseline: dict | None = None, alternatives: dict | None = None,
) -> str:
    """Generate a markdown report from project and selections.

    ``alternatives`` (the alternatives step's result as the client holds it)
    lets the guideline section say which alternatives were left out and why.

    Reuse figures cover the full component quantity even when Palats holds
    fewer units. Henric settled that on 2026-08-15: Aida plans early and stock
    turns over long before anything is procured, so capping to today's stock
    would be its own distortion. The report is what leaves the tool, though, so
    the assumption is appended deterministically rather than left to whether
    the model happens to mention it.
    """
    aggregate = compute_aggregate(project, selections, baseline)

    # Build context for LLM
    component_table = ""
    for comp in aggregate.components:
        saving_pct = (comp["co2e_besparing_kg"] / comp["baslinje_co2e_kg"] * 100) if comp["baslinje_co2e_kg"] > 0 else 0
        cost_cell = _cost_cell(comp)
        component_table += (
            f"| {comp['name']} | {comp['valt_alternativ']} | "
            f"{comp['co2e_kg']:.0f} | {comp['baslinje_co2e_kg']:.0f} | "
            f"{comp['co2e_besparing_kg']:.0f} ({saving_pct:.0f}%) | "
            f"{cost_cell} | {comp['källa']} |\n"
        )

    stock_caveats = build_stock_caveats(aggregate.components)
    gwp_caveats = build_gwp_basis_caveats(aggregate.components)
    no_choice = build_missing_selection_caveat(project, aggregate)
    price_gap = build_missing_price_caveat(aggregate)
    estimated_prices = build_estimated_price_caveats(aggregate.components)
    override_rows = overrides_mod.listing(project.to_dict(), overrides)
    defaults = build_default_choices(aggregate, baseline)

    saving_pct_total = (
        aggregate.co2e_savings_kg / aggregate.baseline_total_co2e_kg * 100
    ) if aggregate.baseline_total_co2e_kg > 0 else 0
    printed_total, printed_baseline = _printed_totals(aggregate)
    saving, preserved, material = split_of(aggregate)

    client = get_client()

    response = call_model(
        client,
        model=DEFAULT_MODEL,
        max_tokens=REASONING_MAX_TOKENS,
        effort=EFFORT_HIGH,
        system=REPORT_SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"""Generera en rapport för detta ombyggnadsprojekt:

Projektnamn: {report_title(project)}
Projekttyp: {project.building_type}
Area: {project.area_bta} m² BTA
{_construction_year_line(project)}
Datum: {date.today().isoformat()}

Sammanställning:
- Total klimatpåverkan (valt): {printed_total} kg CO2e
- Baslinje (konventionellt): {printed_baseline} kg CO2e
- Klimatbesparing: {saving} kg CO2e ({saving_pct_total:.0f}%)
- Varav bevarat (delar som behålls eller lagas): {preserved} kg CO2e
- Varav bättre materialval (återbruk inräknat): {material} kg CO2e
{_coverage_prompt_line(no_choice, len(aggregate.components))}{_cost_prompt_lines(aggregate)}
Komponenttabell:
| Komponent | Valt alternativ | CO2e (kg) | Baslinje (kg) | Besparing | Kostnad (SEK) | Källa |
|-----------|----------------|-----------|---------------|-----------|---------------|-------|
{component_table}
{_data_sources_prompt_block(aggregate)}{_kept_prompt_block(aggregate)}{_default_choice_prompt_block(defaults)}{_missing_selection_prompt_block(no_choice)}{_caveat_prompt_block(stock_caveats)}{_price_gap_prompt_block(price_gap)}{_estimated_price_prompt_block(estimated_prices)}{_override_prompt_block(override_rows)}
Skriv en komplett rapport i markdown. Inkludera disclaimer om att detta är uppskattningar för beslutsstöd."""
        }],
    )

    markdown = with_title(extract_text(response), project)
    markdown = insert_after_title(markdown, "\n\n".join(
        s for s in (render_saving_split(aggregate), render_heavy_summary(project, aggregate)) if s))
    if defaults:
        markdown = markdown.rstrip() + "\n\n" + render_default_choices(
            defaults, len(project.components) or len(aggregate.components))
    if no_choice:
        markdown = markdown.rstrip() + "\n\n" + render_missing_selection_caveat(
            no_choice, len(aggregate.components))
    if stock_caveats:
        markdown = markdown.rstrip() + "\n\n" + render_stock_caveats(stock_caveats)
    if gwp_caveats:
        markdown = markdown.rstrip() + "\n\n" + render_gwp_basis_caveats(gwp_caveats)
    if price_gap:
        markdown = markdown.rstrip() + "\n\n" + render_missing_price_caveat(price_gap)
    if estimated_prices:
        markdown = markdown.rstrip() + "\n\n" + render_estimated_price_caveats(estimated_prices)
    if override_rows:
        markdown = markdown.rstrip() + "\n\n" + render_override_caveats(override_rows)
    try:
        markdown = markdown.rstrip() + "\n\n" + render_riktlinjer(project, selections, alternatives)
    except Exception:  # noqa: BLE001
        # A report without the guideline section, said so, rather than no report.
        logging.getLogger(__name__).exception("Guideline section failed")
        markdown = markdown.rstrip() + ("\n\n## Karlstads byggriktlinjer\n\nAvsnittet kunde inte "
                                        "tas fram den här gången. Generera rapporten igen.\n")
    return markdown


# Components without a choice count as their baseline (testgruppen
# 2026-10-12). `baseline` is the analysis' baseline as the browser holds it,
# read only for the material each default stands for.
# Which part of the building each category belongs to, for the summary. A reader
# planning work thinks in surfaces, envelope and installations, not in categories.
_BUILDING_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Stomme", ("stomme", "betongvägg")),
    ("Klimatskal", ("yttervägg", "fasadskikt", "tak", "fönster", "dörr", "isolering")),
    ("Invändiga ytskikt och väggar", ("golv", "kakel", "innervägg", "undertak", "farg",
                                      "tätskikt")),
    ("Installationer", ("ventilation", "vvs", "el", "radiator", "belysning", "hiss",
                        "kylanläggning", "sanitet")),
    ("Inredning och utrustning", ("fast_inredning", "los_inredning", "vitvaror",
                                  "storköksutrustning")),
)
_HEAVY_SHARE = 0.8


def _number_sv(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def _building_group(component) -> str:
    from aida.data.climate_data import canonical_category, normalize_component_name

    category = (canonical_category(component.category)
                or normalize_component_name(component.name))
    for label, categories in _BUILDING_GROUPS:
        if category in categories:
            return label
    return "Övrigt"


def _cost_cell(comp: dict) -> str:
    """The cost column in the table the model writes from."""
    # A missing price is not zero kronor. Printing "0" in this column let
    # the model write about a cost saving that came out of a data gap.
    cell = "Pris saknas" if comp.get("pris_saknas") else f"{comp['kostnad_sek']:,.0f}"
    if comp.get("pris_i_byggdelen") and not comp.get("kostnad_sek"):
        cell = "Ingår i byggdelens pris"
    if comp.get("pris_saknas") and comp.get("artikelpris_sek"):
        # Named, so the model can do what the system prompt asks about
        # Palats per-article prices, but never as the component's cost.
        cell += f" (annonspris {comp['artikelpris_sek']:,.0f} per artikel, täckning okänd)"
    return cell


def build_heavy_summary(project: Project, aggregate) -> dict | None:
    """The chosen figures with the heaviest first, and per m² BTA (DECISIONS 22).

    Deterministic, not the model's: this is where a reader decides what to look at
    first, and a table the model wrote could leave out the row that matters.
    """
    rows = [c for c in aggregate.components if (c.get("co2e_kg") or 0) > 0]
    total = sum(c["co2e_kg"] for c in rows)
    if not rows or total <= 0:
        return None
    rows = sorted(rows, key=lambda c: c["co2e_kg"], reverse=True)
    heavy, running = [], 0.0
    for c in rows:
        heavy.append(c)
        running += c["co2e_kg"]
        if running >= _HEAVY_SHARE * total:
            break
    by_id = {c.id: c for c in project.components}
    groups: dict[str, float] = {}
    for c in rows:
        comp = by_id.get(c.get("id"))
        label = _building_group(comp) if comp else "Övrigt"
        groups[label] = groups.get(label, 0.0) + c["co2e_kg"]
    area = project.area_bta if isinstance(project.area_bta, (int, float)) else 0
    # All of them: a part kept at no figure is still one of the project's parts.
    return {"total": total, "count": len(aggregate.components), "heavy": heavy,
            "heavy_share": running / total,
            "groups": sorted(groups.items(), key=lambda kv: kv[1], reverse=True),
            "area": area if area and area > 0 else None,
            "baseline": aggregate.baseline_total_co2e_kg}


def render_heavy_summary(project: Project, aggregate) -> str:
    summary = build_heavy_summary(project, aggregate)
    if summary is None:
        return ""
    total, area = summary["total"], summary["area"]
    per_area = (f"{_number_sv(total / area, 1)} kg CO2e per m² BTA "
                f"(räknat på hela projektets {_number_sv(area)} m² BTA, också om bara en "
                f"del av huset berörs)") if area else "BTA saknas, så siffran per m² går inte att räkna"
    baseline = ""
    if area and summary["baseline"]:
        baseline = (f" Baslinjen är {_number_sv(_printed_totals(aggregate)[1])} kg CO2e, "
                    f"{_number_sv(summary['baseline'] / area, 1)} kg CO2e per m² BTA.")
    n, count = len(summary["heavy"]), summary["count"]
    lines = [
        "## Tyngst i klimatkalkylen",
        "",
        f"Valda alternativ ger {_number_sv(_printed_totals(aggregate)[0])} kg CO2e i tillverkning, {per_area}.{baseline}",
        "",
        f"{n} av {count} byggdelar står för {_number_sv(summary['heavy_share'] * 100)} % "
        f"av siffran. Börja där.",
        "",
        "| Byggdel | Valt | kg CO2e | Andel |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {cell(c.get('name'))} | {cell(c.get('valt_alternativ'))} | "
        f"{_number_sv(c['co2e_kg'])} | {_number_sv(c['co2e_kg'] / total * 100)} % |"
        for c in summary["heavy"]
    ]
    if len(summary["groups"]) > 1:
        lines += ["", "Fördelning per del av byggnaden:", "",
                  "| Del | kg CO2e | Andel |", "|---|---|---|"]
        lines += [f"| {cell(label)} | {_number_sv(value)} | {_number_sv(value / total * 100)} % |"
                  for label, value in summary["groups"]]
    return "\n".join(lines)


def split_of(aggregate) -> tuple[int, int, int]:
    """The saving and its two parts, in the whole kilos the report prints."""
    return saving_split(*_exact(aggregate))


def _exact(aggregate) -> tuple[float, float, float]:
    return aggregate.exact_kg or (aggregate.total_co2e_kg, aggregate.baseline_total_co2e_kg,
                                  aggregate.co2e_preserved_kg)


def _printed_totals(aggregate) -> tuple[int, int]:
    """(total, baseline) in the whole kilos the browser shows, so that the one
    minus the other is the saving printed next to them."""
    total, baseline, _ = _exact(aggregate)
    return whole(total), whole(baseline)


def render_saving_split(aggregate) -> str:
    """The saving, split in what is kept and what is a better material (DECISIONS 32).

    Written here and not by the model, like every other figure that leaves the
    tool on its own page. Empty when nothing separates the plan from its baseline.
    """
    saving, preserved, material = split_of(aggregate)
    kept = [c for c in aggregate.components if c.get("bevarad")]
    changed = [c for c in aggregate.components
               if not c.get("bevarad") and round(c.get("co2e_besparing_kg") or 0, 1) != 0]
    if not kept and not changed:
        return ""
    base = _number_sv(_printed_totals(aggregate)[1])
    if saving > 0:
        lead = (f"Planen ger {_number_sv(saving)} kg CO2e mindre än baslinjen, "
                f"som är {base} kg enligt NollCO2-metoden.")
    elif saving < 0:
        lead = (f"Planen ger {_number_sv(-saving)} kg CO2e mer än baslinjen, "
                f"som är {base} kg enligt NollCO2-metoden.")
    else:
        lead = f"Planen ger lika mycket som baslinjen, {base} kg CO2e enligt NollCO2-metoden."

    def names(rows) -> str:
        return cell(", ".join(str(c.get("name") or "") for c in rows)) or "Inga än"

    return "\n".join([
        "## Besparingen: bevarat och bättre materialval",
        "",
        lead,
        "",
        "| Varifrån | kg CO2e | Byggdelar |",
        "|---|---|---|",
        f"| Bevarat | {_number_sv(preserved)} | {names(kept)} |",
        f"| Bättre materialval | {_number_sv(material)} | {names(changed)} |",
        "",
        "Bevarat är delar som behålls eller lagas: baslinjen för en ny del, minus det material "
        "lagningen kräver. Bättre materialval är delar som byts mot något med lägre "
        "klimatpåverkan än baslinjen, återbruk inräknat. Bara delar som står i projektet är "
        "med. Det som får sitta kvar utan att vara listat syns alltså inte här.",
    ])


def insert_after_title(markdown: str, section: str) -> str:
    """A section right under the report's first heading, ahead of the model's text."""
    if not section:
        return markdown
    lines = (markdown or "").split("\n")
    if lines and lines[0].startswith("# "):
        rest = "\n".join(lines[1:]).lstrip("\n")
        return f"{lines[0]}\n\n{section}\n\n{rest}"
    return f"{section}\n\n{markdown or ''}"


def life_cycle_markdown(project: Project, selections: Selections, baseline: dict | None) -> str:
    """The optional section on transport, site and demolition (DECISIONS 19)."""
    from aida.data import livscykel

    aggregate = compute_aggregate(project, selections, baseline)
    return livscykel.render_markdown(livscykel.compute(project, aggregate, selections, baseline))


def _baseline_by_id(baseline: dict | None) -> dict:
    out = {}
    for b in (baseline or {}).get("components") or []:
        if isinstance(b, dict) and b.get("component_id"):
            out[b["component_id"]] = b
    return out


def _assumed_material(b: dict | None) -> str:
    """What the conventional baseline stands for, in words."""
    if not b:
        return "Vanligt standardmaterial för komponenten"
    return (b.get("assumed_material") or b.get("boverket_product")
            or "Vanligt standardmaterial för komponenten")


def _unit(unit: str) -> str:
    return {"m2": "m²", "m3": "m³"}.get(unit or "", unit or "")


def build_default_choices(aggregate, baseline: dict | None) -> list[dict]:
    """Components standing on the baseline because nothing was chosen."""
    by_id = _baseline_by_id(baseline)
    return [{"komponent": c.get("name", ""), "material": _assumed_material(by_id.get(c.get("id")))}
            for c in aggregate.components if c.get("standardval")]


def _kept_prompt_block(aggregate) -> str:
    """Parts the user said stay, counted on their keep row (DECISIONS 29)."""
    names = [c.get("name", "") for c in aggregate.components
             if c.get("behalls_enligt_anvandaren")]
    if not names:
        return ""
    return (
        "\nBehålls enligt användaren (sagt i projektbeskrivningen, inte valt i tabellen):\n"
        + "\n".join(f"- {n}" for n in names)
        + "\nSkriv att de behålls som användaren bestämt. Besparingen är baslinjen för "
        "en ny del, eftersom inget nytt köps. Nytt småmaterial vid återmonteringen och "
        "arbetet ingår inte, och priset för det är okänt.\n"
    )


def _default_choice_prompt_block(rows: list[dict]) -> str:
    if not rows:
        return ""
    return (
        "\nKomponenter utan aktivt val (viktigt, nämn i sammanfattningen):\n"
        + "\n".join(f"- {r['komponent']} (konventionellt: {r['material']})" for r in rows)
        + "\nDe ingår i summorna som konventionellt material, alltså baslinjen, "
        "utan besparing. Skriv inte att ett alternativ valdes för dem.\n"
    )


def render_default_choices(rows: list[dict], total: int) -> str:
    lines = "\n".join(f"| {cell(r['komponent'])} | {cell(r['material'])} |" for r in rows)
    return (
        "## Komponenter som räknas som konventionella\n\n"
        f"För {len(rows)} av {total} komponenter valdes inget alternativ. De ingår i "
        "summorna som konventionellt material, alltså med baslinjens klimatpåverkan "
        "och kostnad, och ger därför ingen besparing.\n\n"
        "| Komponent | Konventionellt material i baslinjen |\n|---|---|\n"
        f"{lines}\n"
    )


def _construction_year_line(project: Project) -> str:
    """The building year for the prompt. Sara's "byggår 1974." became "byggåret
    är okänt" in October 2026 because this line did not exist."""
    if project.construction_year:
        return f"Byggår: {project.construction_year}"
    return "Byggår: anges inte i projektbeskrivningen"


def report_title(project: Project) -> str:
    """What the report is called: the project's name, the building type only
    when there is none. Matilda's "Renovering fikarum" came out as "Klimatanalys:
    Kontor" (2026-10-07), because the heading was asked for by building type."""
    name = (project.name or "").strip()
    if name:
        return name
    kind = (project.building_type or "").strip()
    return kind[:1].upper() + kind[1:] if kind else "Ombyggnad"


def with_title(markdown: str, project: Project) -> str:
    """The report's first heading set in code, so it never depends on the model
    picking the right field."""
    title = f"# Klimatanalys: {report_title(project)}"
    lines = (markdown or "").lstrip().split("\n")
    if lines and lines[0].startswith("# "):
        lines[0] = title
        return "\n".join(lines)
    return title + "\n\n" + (markdown or "").lstrip()


def build_stock_caveats(components: list[dict]) -> list[dict]:
    """Selected reuse alternatives whose figures assume more units than Palats
    currently lists.

    Returns one entry per affected component: name, chosen alternative, units
    in stock, units needed. Palats counts listed articles, so the two are only
    compared when the need is counted in st, or in m² and löpmeter when the
    listing stated its area or length (`tillganglig_mangd`). Otherwise the
    entry says the coverage is unknown instead (`jamforbar` False): "1 av 20"
    for one listing against 20 m² of floor was Matilda's reading on
    2026-10-12, and it compared articles with square metres.
    """
    caveats = []
    for comp in components:
        available = comp.get("tillgangligt_antal")
        needed = comp.get("behov_antal")
        unit = str(comp.get("behov_enhet") or "st").strip().lower()
        comparable = unit in _COUNT_UNITS
        # A listing that states its area or length has a known amount in the
        # need's own unit, the one the table's "Täckning" shows.
        amount = comp.get("tillganglig_mangd")
        from_amount = (not comparable and isinstance(amount, (int, float))
                       and not isinstance(amount, bool) and amount > 0)
        if from_amount:
            available, comparable = amount, True
        if available is None or needed is None:
            continue
        try:
            available = float(available) if from_amount else int(available)
            needed = float(needed)
        except (TypeError, ValueError):
            continue
        if needed <= 0 or (comparable and available >= needed):
            continue
        # Palats reports 0 when the listing states no quantity. That is no fact
        # at all, so no row claims "0 artiklar" or "0 av 5", the same as the
        # table's stock note.
        if available <= 0:
            continue
        caveats.append({
            "komponent": comp.get("name", ""),
            "alternativ": comp.get("valt_alternativ", ""),
            "tillgangligt": available,
            "behov": needed,
            "enhet": unit,
            "jamforbar": comparable,
        })
    return caveats


_COUNT_UNITS = ("st", "styck", "stk", "pcs")


def _stock_cells(c: dict) -> tuple[str, str]:
    """(in stock, need) as table cells, in their own units."""
    unit = c.get("enhet", "st")
    need = f"{_fmt(c['behov'], 2)} {_unit(unit)}".strip()
    if not c.get("jamforbar", True):
        word = "artikel" if c["tillgangligt"] == 1 else "artiklar"
        return f"{c['tillgangligt']} {word}, täckning okänd", need
    if unit in _COUNT_UNITS:
        return str(c["tillgangligt"]), f"{c['behov']:.0f}"
    return f"{_fmt(c['tillgangligt'], 1)} {_unit(unit)}", need


def build_missing_selection_caveat(project: Project, aggregate) -> list[str]:
    """Names of the project components the totals do not cover.

    A component whose alternatives step failed never reaches the selections,
    and the browser only asks for a choice per component that HAS alternatives.
    Until 2026-09-30 the report then summed the rest and called it "Total
    klimatpåverkan" with nothing to say a component was missing.
    """
    names = {c.id: c.name for c in project.components}
    return [names.get(cid) or cid for cid in aggregate.missing_selection_ids]


def data_sources(aggregate) -> list[str]:
    """The sources the table's figures come from, in table order, each once."""
    seen: list[str] = []
    for comp in aggregate.components:
        src = str(comp.get("källa") or "").strip()
        if src and src not in seen:
            seen.append(src)
    return seen


def _data_sources_prompt_block(aggregate) -> str:
    """The sources in words, so the section on uncertainties names the ones the
    table rests on. On 2026-12-01 a report whose baseline came from Boverket and
    EPD typvärden said both "had not been used", because the table's only
    source was the method's name."""
    sources = data_sources(aggregate)
    if not sources:
        return ""
    # Boverket publishes a typical and a conservative (+25 %) figure, and Aida
    # uses the typical one (boverket_client). The first stage report after the
    # source fix called them "generiska och konservativa värden".
    typical = ("Från Boverkets klimatdatabas används typiska värden, inte de "
               "konservativa (+25 %). Kalla dem inte konservativa.\n"
               if any("Boverket" in s for s in sources) else "")
    return (
        "\nDatakällor för klimatvärdena i tabellen: " + "; ".join(sources) + ".\n"
        "Baslinjen är beräknad enligt NollCO2-metoden, men NollCO2 är metoden, "
        "inte en datakälla.\n" + typical
    )


def _coverage_prompt_line(no_choice: list[str], counted: int) -> str:
    if not no_choice:
        return ""
    return (
        f"- Summorna ovan gäller {counted} av {counted + len(no_choice)} "
        f"komponenter. Utan valt alternativ: {', '.join(no_choice)}.\n"
    )


def _missing_selection_prompt_block(no_choice: list[str]) -> str:
    if not no_choice:
        return ""
    return (
        "\nKomponenter utan valt alternativ (viktigt, nämn i sammanfattningen "
        "och under osäkerheter):\n"
        + "\n".join(f"- {name}" for name in no_choice)
        + "\nDe ingår varken i klimat- eller kostnadssummorna. Kalla inte "
        "summorna projektets totala klimatpåverkan.\n"
    )


def render_missing_selection_caveat(no_choice: list[str], counted: int) -> str:
    """The appendix that always lands, regardless of what the model wrote."""
    total = counted + len(no_choice)
    rows = "\n".join(f"| {cell(name)} |" for name in no_choice)
    return (
        "## Komponenter utan valt alternativ\n\n"
        f"{len(no_choice)} av {total} komponenter i projektet saknar ett valt "
        "alternativ med klimatvärde och ingår inte i rapportens summor. "
        "Klimatpåverkan, besparing och kostnad gäller alltså "
        f"{counted} av {total} komponenter, inte hela projektet.\n\n"
        "| Komponent utan val |\n|---|\n"
        f"{rows}\n"
    )


def build_missing_price_caveat(aggregate) -> dict | None:
    """Facts about the part of the basket that has no price.

    Returns None when every selected alternative and every baseline figure is
    priced. Otherwise which side lacks a price, per component, plus the two
    totals that ARE comparable, computed over the components priced on both
    sides only. A baseline without a price is the same gap as an alternative
    without one: until 2026-09-30 its zero entered the comparison and a floor
    read as a 40 000 kr overrun against a baseline nobody had priced.
    """
    unpriced = list(aggregate.unpriced_components)
    baseline_unpriced = list(aggregate.baseline_unpriced_components)
    if not unpriced and not baseline_unpriced:
        return None
    rows = []
    comparable = 0
    for c in aggregate.components:
        alt_gap, bl_gap = bool(c.get("pris_saknas")), bool(c.get("baslinje_pris_saknas"))
        if alt_gap and bl_gap:
            rows.append({"komponent": c.get("name", ""), "saknas": "Valt alternativ och baslinje"})
        elif alt_gap:
            rows.append({"komponent": c.get("name", ""), "saknas": "Valt alternativ"})
        elif bl_gap:
            rows.append({"komponent": c.get("name", ""), "saknas": "Baslinje"})
        else:
            comparable += 1
    return {
        "utan_pris": unpriced,
        "antal_utan_pris": len(unpriced),
        "baslinje_utan_pris": baseline_unpriced,
        "rader": rows,
        "antal_prissatta": comparable,
        "antal_totalt": len(aggregate.components),
        "jamforbar_kostnad": aggregate.comparable_cost_sek,
        "jamforbar_baslinje": aggregate.comparable_baseline_cost_sek,
    }


def _comparable_scope(n: int) -> str:
    """Singular and plural: "de 1 komponenter" reads as generated text."""
    if n == 1:
        return "den komponent som har pris både i valt alternativ och i baslinjen"
    return f"de {n} komponenter som har pris både i valt alternativ och i baslinjen"


def _cost_prompt_lines(aggregate) -> str:
    """The cost block of the prompt.

    When part of the basket is unpriced, a bare "Total kostnad" against a full
    baseline is not a comparison, it is a subtraction with a hole in it. In that
    case the model gets the priced subset instead, and is told not to present a
    total or a percentage.
    """
    gap = build_missing_price_caveat(aggregate)
    if not gap:
        return (
            f"- Total kostnad (valt): {aggregate.total_cost_sek:,.0f} SEK\n"
            f"- Baslinje kostnad: {aggregate.baseline_total_cost_sek:,.0f} SEK\n"
            f"- Kostnadsskillnad: {aggregate.cost_difference_sek:+,.0f} SEK\n"
        )
    lines = []
    if gap["utan_pris"]:
        lines.append(
            f"- Kostnad går INTE att totalsummera: {gap['antal_utan_pris']} av "
            f"{gap['antal_totalt']} komponenter saknar pris "
            f"({', '.join(gap['utan_pris'])}).\n"
        )
    if gap["baslinje_utan_pris"]:
        lines.append(
            f"- Kostnad går INTE att jämföra mot baslinjen för "
            f"{len(gap['baslinje_utan_pris'])} av {gap['antal_totalt']} "
            f"komponenter, eftersom baslinjen saknar pris "
            f"({', '.join(gap['baslinje_utan_pris'])}).\n"
        )
    if gap["antal_prissatta"]:
        diff = gap["jamforbar_kostnad"] - gap["jamforbar_baslinje"]
        lines.append(
            f"- För {_comparable_scope(gap['antal_prissatta'])}: "
            f"{gap['jamforbar_kostnad']:,.0f} SEK mot baslinjens "
            f"{gap['jamforbar_baslinje']:,.0f} SEK, alltså {diff:+,.0f} SEK.\n"
        )
    else:
        lines.append(
            "- Ingen komponent har pris både i valt alternativ och i baslinjen, "
            "så ingen kostnadsjämförelse går att göra.\n"
        )
    lines.append(
        "- Ange ALDRIG en totalkostnad eller en procentuell kostnadsförändring "
        "för hela projektet. Redovisa bara delsumman ovan och säg vilka "
        "komponenter som saknar pris.\n"
    )
    return "".join(lines)


def _price_gap_prompt_block(gap: dict | None) -> str:
    if not gap:
        return ""
    return (
        "\nKomponenter utan pris (viktigt, ta upp under kostnadsbedömning och "
        "osäkerheter):\n"
        + "\n".join(f"- {r['komponent']} (saknas: {r['saknas'].lower()})" for r in gap["rader"])
        + "\nEtt saknat pris betyder att ingen prisuppgift hittades, inte att "
        "posten är gratis. Skriv detta rakt ut.\n"
    )


def render_missing_price_caveat(gap: dict) -> str:
    """The appendix that always lands, regardless of what the model wrote."""
    rows = "\n".join(f"| {cell(r['komponent'])} | {r['saknas']} |" for r in gap["rader"])
    said = []
    if gap["utan_pris"]:
        said.append(f"{gap['antal_utan_pris']} av {gap['antal_totalt']} valda "
                    "alternativ saknar prisuppgift.")
    if gap["baslinje_utan_pris"]:
        said.append(f"Baslinjen saknar prisuppgift för {len(gap['baslinje_utan_pris'])} "
                    f"av {gap['antal_totalt']} komponenter.")
    if gap["antal_prissatta"]:
        diff = gap["jamforbar_kostnad"] - gap["jamforbar_baslinje"]
        comparison = (
            "och den kostnadsjämförelse som redovisas gäller bara "
            f"{_comparable_scope(gap['antal_prissatta'])}: "
            f"{gap['jamforbar_kostnad']:,.0f} SEK mot baslinjens "
            f"{gap['jamforbar_baslinje']:,.0f} SEK, alltså {diff:+,.0f} SEK."
        )
    else:
        comparison = ("och ingen komponent har pris både i valt alternativ och "
                      "i baslinjen, så någon kostnadsjämförelse går inte att göra.")
    return (
        "## Komponenter utan prisuppgift\n\n"
        + " ".join(said)
        + " Det betyder att ingen prisuppgift gick att hitta, inte att posten "
        "är kostnadsfri. Någon totalkostnad för projektet går därför inte att "
        f"ange, {comparison}\n\n"
        "| Komponent | Pris saknas för |\n|---|---|\n"
        f"{rows}\n"
    )


def build_estimated_price_caveats(components: list[dict]) -> list[dict]:
    """Selected components whose cost is the model's own estimate.

    Web search found no source, so the number is a plausible Swedish installed
    price rather than a quoted one. It belongs in the report because a reader
    cannot otherwise tell it apart from a searched market price, and the two
    deserve different amounts of trust.
    """
    return [
        {"komponent": c.get("name", ""),
         "alternativ": c.get("valt_alternativ", ""),
         "kostnad": c.get("kostnad_sek", 0)}
        for c in components
        if c.get("prisunderlag") == "llm_estimate"
    ]


def _estimated_price_prompt_block(caveats: list[dict]) -> str:
    if not caveats:
        return ""
    lines = "\n".join(
        f"- {c['komponent']}: \"{c['alternativ']}\", {c['kostnad']:,.0f} SEK"
        for c in caveats
    )
    return (
        "\nPriser utan källa (viktigt, ta upp under kostnadsbedömning och "
        "osäkerheter):\n"
        f"{lines}\n"
        "För dessa hittade webbsökningen ingen priskälla, så beloppet är "
        "språkmodellens egen uppskattning av ett typiskt installerat pris. "
        "Skriv detta rakt ut och blanda inte ihop dem med sökta marknadspriser.\n"
    )


def render_estimated_price_caveats(caveats: list[dict]) -> str:
    """The appendix that always lands, regardless of what the model wrote."""
    rows = "\n".join(
        f"| {cell(c['komponent'])} | {cell(c['alternativ'])} | {c['kostnad']:,.0f} |"
        for c in caveats
    )
    return (
        "## Priser utan källa\n\n"
        "Kostnaderna nedan är språkmodellens egen uppskattning av ett typiskt "
        "installerat pris på den svenska byggmarknaden. Webbsökningen hittade "
        "ingen priskälla för dem. De redovisas hellre än utelämnas, eftersom en "
        "tom kostnadskolumn gör alternativen omöjliga att väga mot varandra, "
        "men de är svagare underlag än de sökta marknadspriserna och behöver "
        "kontrolleras mot offert innan de används i upphandling.\n\n"
        "| Komponent | Valt alternativ | Uppskattad kostnad (SEK) |\n"
        "|---|---|---|\n"
        f"{rows}\n"
    )


def _epd_on_fossil(c: dict) -> bool:
    """Whether a chosen EPD alternative's figure is GWP-fossil.

    Since 2026-12-01 an alternative is GWP-GHG, the baseline's indicator, where
    its declaration gives it, and says "fossil" where it does not (on_ghg,
    DECISIONS.md 3). An EPD alternative saved before then carries no basis and
    was computed on GWP-fossil, so it counts as one; one marked "ghg" was the
    old fallback for a declaration that did not add up, and is GWP-GHG.
    """
    basis = c.get("gwp_underlag") or ""
    if basis:
        return basis == "fossil"
    return str(c.get("källa") or "").startswith("[EPD]")


def build_gwp_basis_caveats(components: list[dict]) -> list[dict]:
    """Selected components whose climate figure rests on GWP-fossil.

    The rest of the document is GWP-GHG, the baseline's indicator. A
    declaration that gives no GWP-GHG keeps its GWP-fossil figure: close in
    magnitude but not the same indicator, so it gets named rather than folded
    in silently. Until 2026-12-01 this section listed the opposite, the few
    GWP-GHG figures among fossil ones.
    """
    return [
        {"komponent": c.get("name", ""), "alternativ": c.get("valt_alternativ", "")}
        for c in components
        if _epd_on_fossil(c)
    ]


def render_gwp_basis_caveats(caveats: list[dict]) -> str:
    rows = "\n".join(
        f"| {cell(c['komponent'])} | {cell(c['alternativ'])} |" for c in caveats
    )
    return (
        "## Avvikande klimatunderlag\n\n"
        "Klimatsiffrorna bygger på GWP-GHG för skedena A1-A3, samma mått som "
        "Boverkets klimatdatabas, alltså totala växthusgasutsläpp exklusive "
        "biogent kol. För posterna nedan anger produktens miljödeklaration inte "
        "GWP-GHG, eller så räknades analysen före 1 december 2026, då "
        "alternativen räknades på fossila utsläpp. Där används GWP-fossil. Det "
        "ligger oftast nära i storleksordning men är inte samma mått, och "
        "skillnaden bör nämnas om siffran förs vidare.\n\n"
        "| Komponent | Valt alternativ |\n|---|---|\n"
        f"{rows}\n"
    )


def render_override_caveats(rows: list[dict]) -> str:
    """The figures in this report that are the user's, not Aida's.

    Deterministic and appended after the model's text, like every other caveat
    here, for the reason PR #550 set out: the marking is the condition, not a
    nicety, so it must not depend on whether the model chose to repeat it. This
    one matters more than the others, because an overridden figure is the only
    number in the document that no calculation of ours stands behind.
    """
    body = "\n".join(
        f"| {cell(r['komponent'])} | {cell(r['fält'])} | {r['värde']:,.0f} "
        f"| {cell(r['anteckning'])} |"
        for r in rows
    )
    return (
        "## Manuellt angivna värden\n\n"
        "Posterna nedan har skrivits över av den som gjort analysen, och siffran "
        "kommer alltså inte från Aidas beräkning utan från underlaget i "
        "anteckningen. Aidas eget värde finns kvar i verktyget och visas igen om "
        "överskrivningen tas bort. Övriga siffror i rapporten är beräknade enligt "
        "metoden ovan.\n\n"
        "| Komponent | Fält | Angivet värde | Anteckning |\n|---|---|---|---|\n"
        f"{body}\n"
    )


_UTFALL_TEXT = {"uppfyller": "Uppfyller", "oklart": "Oklart", "bryter": "Bryter"}


def render_riktlinjer(project: Project, selections: Selections,
                      alternatives: dict | None = None) -> str:
    """Karlstads byggriktlinjer in the report (DECISIONS 30): what each chosen
    alternative's own data says, what was left out and against which
    requirement, what has to be checked in the procurement, and the
    requirements for the whole project. Every requirement is quoted word for
    word with document, edition and section.

    Deterministic, like the caveats: a requirement the document attributes
    to the guidelines must be one that is there, so the model does not write
    this part. The left-out rows come from the alternatives step
    (``alternatives``); a client that does not send it gets the rest.
    """
    from aida import riktlinjekrav as rk

    plan = rk.planering(project)
    by_comp_alt = {}
    for comp in (alternatives or {}).get("components", []) or []:
        if isinstance(comp, dict) and isinstance(comp.get("riktlinjer"), dict):
            by_comp_alt[comp.get("component_id")] = comp

    lines = [
        "## Karlstads byggriktlinjer",
        "",
        f"Förslagen är lästa mot Karlstads byggriktlinjer, utgåva {rk.UTGAVA} (Aidas "
        f"regeluppsättning {rk.VERSION}, {rk.VERSION_DATUM}). Baslinjen räknas utan "
        "riktlinjerna. Ett alternativ som enligt sina egna uppgifter bryter mot ett krav "
        "visas inte; ett där uppgifterna inte räcker är märkt oklart. Citaten är ordagranna.",
    ]

    comps_by_id = {getattr(c, "id", None): c for c in (getattr(project, "components", None) or [])}
    rows = []
    for sel in selections.components:
        alt = sel.selected_alternative or {}
        utfall = alt.get("riktlinjer")
        fore = False
        if utfall is None and alt.get("name") and alt.get("name") != "Baslinje" \
                and sel.id in comps_by_id:
            # A choice made before the alternatives carried their outcomes
            # (an analysis from before DECISIONS 30) is read here, by name,
            # with the same rules. It was never filtered, so it can break one.
            utfall = rk.bedom_rad(rk.rad_fran_alternativ(alt),
                                  rk.lage_for(comps_by_id[sel.id], project))
            fore = True
        utfall = utfall or []
        status = rk.samlat(utfall)
        if not status:
            continue
        notes = " ".join(dict.fromkeys(u.get("not", "") for u in utfall if u.get("not")))
        if fore:
            notes = ("Valt innan förslagen lästes mot riktlinjerna, bedömt på namnet. " + notes).strip()
        rows.append(f"| {cell(sel.name)} | {cell(alt.get('name', ''))} | "
                    f"{_UTFALL_TEXT.get(status, status)} | {cell(notes)} |")
    if rows:
        lines += ["", "### Valda alternativ mot kraven", "",
                  "| Komponent | Valt alternativ | Utfall | Vad raden säger |",
                  "|---|---|---|---|", *rows]

    left_out = []
    for comp in by_comp_alt.values():
        block = comp["riktlinjer"]
        n = block.get("bortvalda_antal") or len(block.get("bortvalda") or [])
        if not n:
            continue
        per_krav: dict[str, list[str]] = {}
        for post in block.get("bortvalda") or []:
            for kid in post.get("krav", []):
                per_krav.setdefault(kid, []).append(post.get("namn", ""))
        delar = []
        for kid, namn in per_krav.items():
            krav = rk.KRAV_BY_ID.get(kid)
            if krav is None:
                continue
            delar.append(f"{krav.amne} (\u201d{' '.join(krav.citat)}\u201d, {krav.kalla}), "
                         f"bland dem {', '.join(dict.fromkeys(namn))}")
        left_out.append(f"- **{comp.get('component_name', '')}**: {n} alternativ utelämnade. "
                        + " ".join(d + "." for d in delar))
    if left_out:
        lines += ["", "### Utelämnade alternativ", "", *left_out]

    check, project_wide, apply = [], [], []
    for p in plan["krav"]:
        citat = " ".join(p["citat"])
        komp = f" Gäller: {', '.join(p['komponenter'])}." if p["komponenter"] else ""
        oklart = f" Oklart om det gäller: {p['not']}" if p["tillampning"] == rk.OKLART and p["not"] else (
            f" {p['not']}" if p["not"] else "")
        entry = f"- **{p['amne']}**: \u201d{citat}\u201d ({p['kalla']}).{komp}{oklart}"
        if p["sort"] == rk.PROJEKT:
            project_wide.append(entry)
        elif p["kontroll"]:
            check.append(entry + f" Kontroll: {p['kontroll']}")
        else:
            apply.append(entry)
    if apply:
        lines += ["", "### Krav som gäller åtgärderna", "", *apply]
    if check:
        lines += ["", "### Krav att kontrollera i upphandlingen",
                  "", "Katalogens uppgifter räcker inte för att avgöra de här kraven.", "", *check]
    if project_wide:
        lines += ["", "### Krav för hela projektet", "", *project_wide]
    if plan["bryter"]:
        lines += ["", "### Planerade åtgärder som bryter mot ett krav", ""]
        for b in plan["bryter"]:
            lines.append(f"- **{b['komponent']}**: {b['amne']}. {b['not']}")
    return "\n".join(lines) + "\n"


def _override_prompt_block(rows: list[dict]) -> str:
    """Tell the model the same facts, so its own text is not written in ignorance
    of what the appendix will say."""
    if not rows:
        return ""
    lines = "\n".join(
        f"- {r['komponent']}, {r['fält']}: {r['värde']:,.0f} ({r['anteckning']})"
        for r in rows
    )
    return (
        "\nManuellt angivna värden (satta av användaren, inte beräknade av dig):\n"
        f"{lines}\n"
        "Dessa siffror ingår redan i summorna ovan. Nämn i texten att de är "
        "manuellt angivna om du refererar till dem. Hitta inte på egna värden "
        "för dem.\n"
    )


def _caveat_prompt_block(caveats: list[dict]) -> str:
    """Give the model the same facts, so its own limitations section is not
    written in ignorance of what the appendix will say."""
    if not caveats:
        return ""
    lines = "\n".join(
        (f"- {c['komponent']}: valt återbruk \"{c['alternativ']}\" har "
         f"{c['tillgangligt']} artiklar i lager mot ett behov på {c['behov']:.0f}.")
        if c.get("jamforbar", True) and c.get("enhet", "st") in _COUNT_UNITS else
        (f"- {c['komponent']}: valt återbruk \"{c['alternativ']}\" räcker till "
         f"{_stock_cells(c)[0]} av behovet på {_stock_cells(c)[1]}.")
        if c.get("jamforbar", True) else
        (f"- {c['komponent']}: valt återbruk \"{c['alternativ']}\" har "
         f"{c['tillgangligt']} annonserade artiklar, men annonsen anger inte hur "
         f"mycket av behovet ({_stock_cells(c)[1]}) en artikel täcker. Täckningen "
         f"är okänd; jämför inte antalet artiklar med mängden.")
        for c in caveats
    )
    return (
        "\nTillgång på återbruk (viktigt, ta upp under osäkerheter):\n"
        f"{lines}\n"
        "Kostnad och klimatnytta ovan är beräknade på hela behovet, alltså som "
        "om resten går att få tag på begagnat senare. Skriv detta rakt ut.\n"
    )


def render_stock_caveats(caveats: list[dict]) -> str:
    """The appendix that always lands, regardless of what the model wrote."""
    rows = "\n".join(
        f"| {cell(c['komponent'])} | {cell(c['alternativ'])} "
        f"| {cell(_stock_cells(c)[0])} | {cell(_stock_cells(c)[1])} |"
        for c in caveats
    )
    return (
        "## Antaganden om tillgång till återbruk\n\n"
        "Kostnad och klimatnytta för återbruk är beräknade på hela behovet, även "
        "där Palats hade färre artiklar när analysen kördes. Det är avsiktligt: "
        "Aida används i ett tidigt planeringsskede och marknadsplatsens lager "
        "omsätts innan något handlas upp. Siffrorna förutsätter alltså att "
        "resten går att få tag på begagnat, vilket behöver stämmas av innan de "
        "används som underlag för upphandling.\n\n"
        "| Komponent | Valt återbruksalternativ | I lager vid analys | Behov |\n"
        "|---|---|---|---|\n"
        f"{rows}\n"
    )


def _fmt(value, digits=0) -> str:
    """A number as a Swedish reader writes one: hard space for thousands, comma
    for the decimal, and no decimal at all when there is nothing after it.

    "112.0 m2" in a klimatredovisning reads as a foreign document, and worse,
    "1 447.0" mixes a Swedish thousands separator with an English decimal
    point inside one figure. The trailing zero is its own small untruth: it
    claims a tenth of a kilo of precision on a number that came from an
    estimated quantity times a declared average.
    """
    if value is None:
        return "-"
    out = f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")
    if "," in out:
        out = out.rstrip("0").rstrip(",")
    return out


def _signed(value) -> str:
    """A deviation keeps its sign. "+1 200" and "1 200" are different findings,
    and the second one reads as an amount rather than as an overrun."""
    return f"{value or 0:+,.0f}".replace(",", " ")


def render_followup_report(project: dict, result: dict, overrides=None,
                           property_ref: str = "") -> str:
    """The klimatredovisning: what the building actually cost the climate.

    Written without the model, unlike every other report here. Three reasons,
    in order of weight.

    Every figure in this document already exists. `followup.compute` produced
    the rows, the totals and the list of uncertainties; there is no judgement
    left to make, only a document to lay out. A model between the numbers and
    the page can only add wording, and wording is the thing that goes wrong: the
    place a summary rounds off is exactly the sentence saying the totals cover
    three of five components, because that sentence is the awkward one.

    It is also a document of record rather than a piece of advice. Someone puts
    this in a redovisning to a nämnd, and two runs on identical state must
    produce identical text, or the difference between them becomes a question
    nobody can answer.

    And it returns instantly, which matters on Vercel's ten seconds.
    """
    rows = result.get("rows") or []
    totals = result.get("totals") or {}
    uncertain = result.get("uncertainties") or []
    counted = totals.get("rows_counted", 0)
    total_rows = totals.get("rows_total", 0)

    head = f"# Klimatredovisning: {project.get('building_type') or 'ombyggnation'}\n\n"
    if property_ref:
        head += f"Avser {property_ref}. "
    head += f"Upprättad {date.today().isoformat()}.\n\n"

    if not counted:
        # Not an error: a follow-up that has begun but has nothing bound yet is
        # a normal state, and it deserves a document that says which rows are
        # missing rather than a total of zero.
        return (
            head
            + "## Utfall\n\nIngen byggdel har ännu ett utfall som går att räkna. "
            + (f"De {total_rows} byggdelarna saknar installerad mängd, bunden "
               "miljödeklaration, eller båda. " if total_rows else "")
            + "Redovisningen nedan listar vad som saknas.\n\n"
            + _followup_uncertainty_section(uncertain)
            + FOLLOWUP_METHOD
        )

    coverage = (
        f"Summorna gäller {counted} av {total_rows} byggdelar. Utanför står "
        f"{', '.join(totals.get('uncounted_names') or [])}. Baslinje och plan är "
        "räknade över samma rader som utfallet, så jämförelsen gäller, men den "
        "gäller inte hela projektet.\n\n"
    ) if counted != total_rows else (
        "Summorna gäller projektets enda byggdel.\n\n" if total_rows == 1
        else f"Summorna gäller samtliga {total_rows} byggdelar.\n\n"
    )

    body = (
        "## Utfall\n\n"
        f"Klimatpåverkan från det som faktiskt installerades: "
        f"{_fmt(totals.get('outcome_co2e_kg'))} kg CO2e (GWP-GHG, skedena A1-A3). "
        f"Baslinjen för samma byggdelar var {_fmt(totals.get('baseline_co2e_kg'))} kg CO2e, "
        f"alltså {_fmt(totals.get('avoided_vs_baseline_kg'))} kg CO2e undveks. "
        f"Mot den plan som valdes i analysen är avvikelsen "
        f"{_signed(totals.get('deviation_vs_plan_kg'))} kg CO2e.\n\n"
        + coverage
    )

    if totals.get("cost_rows_counted"):
        n = totals["cost_rows_counted"]
        # "de 1 byggdelar" is what a template written only for the plural case
        # produces, and one priced component is a common state early in a
        # follow-up. A document that leaves the tool should not read as generated.
        scope = ("den byggdel som har ett pris" if n == 1
                 else f"de {n} byggdelar som har ett pris")
        body += (
            f"Verklig kostnad för {scope}: "
            f"{_fmt(totals.get('actual_cost_sek'))} SEK mot planerade "
            f"{_fmt(totals.get('planned_cost_sek'))} SEK, alltså "
            f"{_signed(totals.get('cost_difference_sek'))} SEK.\n\n"
        )
    if totals.get("cost_uncounted_names"):
        body += (
            "Har verkligt pris men inget planerat, så kostnaden jämförs inte: "
            f"{', '.join(totals['cost_uncounted_names'])}.\n\n"
        )

    body += (
        "## Per byggdel\n\n"
        "| Byggdel | Installerat | Mängd | Underlag | Utfall (kg CO2e) "
        "| Baslinje (kg) | Planerat (kg) |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    for r in rows:
        quantity = (f"{_fmt(r['installed_quantity'], 1)} {r.get('installed_unit') or ''}".strip()
                    if r.get("installed_quantity") is not None else "-")
        outcome = (_fmt(r["outcome_co2e_kg"], 1) if r.get("outcome_co2e_kg") is not None
                   else "Räknas inte")
        body += (
            f"| {cell(r.get('name', ''))} "
            f"| {cell(r.get('installed_name') or '-')} "
            f"| {cell(quantity)} "
            f"| {cell(_followup_source_label(r))} "
            f"| {cell(outcome)} "
            f"| {_fmt(r.get('baseline_co2e_kg'), 1) if r.get('baseline_co2e_kg') is not None else '-'} "
            f"| {_fmt(r.get('planned_co2e_kg'), 1) if r.get('planned_co2e_kg') is not None else '-'} |\n"
        )
    body += "\n"

    out = head + body + _followup_uncertainty_section(uncertain)

    # Since 2026-12-01 a bound declaration is GWP-GHG where it gives it
    # (resolve_epd); "fossil" is the exception now, as it is for alternatives
    # (DECISIONS.md 3). A row bound before then says "fossil" too, and was.
    fossil = [r for r in rows
              if isinstance(r.get("epd"), dict) and r["epd"].get("gwp_basis") == "fossil"]
    if fossil:
        out += (
            "## Avvikande klimatunderlag\n\n"
            "Utfallet räknas på GWP-GHG, samma mått som baslinjen och planen. För "
            "byggdelarna nedan anger miljödeklarationen inte GWP-GHG, eller så "
            "bands den före 1 december 2026, så där används GWP-fossil. Det "
            "ligger oftast nära i storleksordning men är inte samma mått.\n\n"
            "| Byggdel | Miljödeklaration |\n|---|---|\n"
            + "".join(f"| {cell(r.get('name', ''))} | {cell(r['epd'].get('name') or r['epd'].get('id'))} |\n"
                      for r in fossil)
            + "\n"
        )

    # Same principle as the section above, one step weaker: not a different
    # indicator but a different chain of custody. The figure comes from a real
    # published declaration, named by its registration number in the table, but
    # it was inferred from that document rather than read out of it. A reader who
    # checks the row against the source will find a number that does not match to
    # the decimal, and the honest place to say so is here and not afterwards.
    estimated = [r for r in rows
                 if isinstance(r.get("epd"), dict)
                 and r["epd"].get("gwp_source") == "estimated"]
    if estimated:
        out += (
            "## Uppskattat ur miljödeklaration\n\n"
            "Byggdelarna nedan är bundna till en miljödeklaration som Aida inte "
            "hämtar maskinellt, utan som är inlagd för hand. För just de här "
            "raderna är siffran uppskattad ur deklarationen i stället för avläst "
            "ur den, till exempel för en variant som deklarationen inte redovisar "
            "separat. Deklarationen är riktig och går att slå upp på sitt "
            "registreringsnummer. Talet är en tolkning av den.\n\n"
            "| Byggdel | Miljödeklaration |\n|---|---|\n"
            + "".join(f"| {cell(r.get('name', ''))} | {cell(r['epd'].get('name') or r['epd'].get('id'))} |\n"
                      for r in estimated)
            + "\n"
        )

    override_rows = overrides_mod.listing(project, overrides)
    if override_rows:
        out += render_override_caveats(override_rows) + "\n"

    return out + FOLLOWUP_METHOD


def _followup_source_label(row: dict) -> str:
    """What stands behind this row's figure, in the cell rather than in a footnote.

    A reader comparing two rows needs to know that one is the installed product's
    own declaration and the other is a category average, and a legend at the
    bottom of the page is not where that comparison happens.
    """
    from aida.followup import QUALITY_LABELS

    label = QUALITY_LABELS.get(row.get("match_quality") or "none", "Ingen träff")
    epd = row.get("epd")
    if isinstance(epd, dict) and epd.get("reg_no"):
        return f"{label} ({epd['reg_no']})"
    return label


def _followup_uncertainty_section(uncertain: list[dict]) -> str:
    """Always present, even when empty.

    An absent section reads as an oversight; a section saying every row rests on
    the installed product's own declaration is a claim, and it is one this
    document should have to make explicitly.
    """
    if not uncertain:
        return (
            "## Osäkerheter\n\nVarje redovisad byggdel har en miljödeklaration "
            "bunden till den produkt som faktiskt installerades, och en "
            "installerad mängd i deklarationens egen enhet.\n\n"
        )
    return (
        "## Osäkerheter\n\n"
        "Byggdelarna nedan vilar inte på den installerade produktens egen "
        "deklaration. De redovisas hellre än utelämnas, men de bär inte samma "
        "vikt som raderna ovan.\n\n"
        "| Byggdel | Underlag | Varför |\n|---|---|---|\n"
        + "".join(f"| {cell(u['komponent'])} | {cell(u['underlag'])} | {cell(u['varför'])} |\n"
                  for u in uncertain)
        + "\n"
    )


FOLLOWUP_METHOD = (
    "## Metod och avgränsning\n\n"
    "Utfallet är beräknat som installerad mängd gånger miljödeklarationens "
    "GWP-GHG för skedena A1-A3 (GWP-fossil där deklarationen inte anger "
    "GWP-GHG), per byggdel. En byggdel utan bunden "
    "deklaration, utan registrerad mängd, eller där deklarationen är angiven i "
    "en annan enhet än mängden, räknas inte in i summan. Den räknas alltså inte "
    "som noll, utan står utanför, och namnges ovan.\n\n"
    "Återbruk redovisas som noll i A1-A3, eftersom ingen ny produktion skett. "
    "Transporten av det återbrukade materialet är registrerad men inte omräknad "
    "till utsläpp, eftersom omräkningen kräver en massa per byggdel som inte "
    "finns i underlaget. Utfallet för återbruksrader är därför ett golv.\n\n"
    "Baslinjen följer NollCO2-metoden och beskriver utsläppen om allt hade "
    "byggts nytt utan miljöambitioner. Kolumnen Planerat är det alternativ som "
    "valdes i analysen innan arbetet utfördes.\n\n"
    "Detta är beslutsunderlag, inte en certifierad klimatdeklaration enligt "
    "Boverkets föreskrifter.\n"
)


def generate_report_pdf(project: Project, selections: Selections, output_path: str) -> str:
    """Generate a PDF report. Falls back to markdown if PDF generation fails."""
    markdown = generate_report_markdown(project, selections)

    try:
        import subprocess
        md_path = output_path.replace(".pdf", ".md")
        with open(md_path, "w") as f:
            f.write(markdown)

        result = subprocess.run(
            ["pandoc", md_path, "-o", output_path, "--pdf-engine=xelatex"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            return output_path
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    # Fallback: save as markdown
    md_path = output_path.replace(".pdf", ".md")
    with open(md_path, "w") as f:
        f.write(markdown)
    return md_path


def main():
    """CLI entry point for report."""
    args = sys.argv[1:]

    project_path = None
    selections_path = None
    fmt = "markdown"
    output_path = None

    i = 0
    while i < len(args):
        if args[i] == "--project" and i + 1 < len(args):
            project_path = args[i + 1]
            i += 2
        elif args[i] == "--selections" and i + 1 < len(args):
            selections_path = args[i + 1]
            i += 2
        elif args[i] == "--format" and i + 1 < len(args):
            fmt = args[i + 1]
            i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        else:
            i += 1

    if not project_path or not selections_path:
        print("Usage: python -m aida.agents.report --project <project.json> --selections <selections.json> [--format markdown|pdf] [--output path]", file=sys.stderr)
        sys.exit(1)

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

    if not selections.components:
        print("Fel: Inga komponenter valda. Kan inte generera rapport.", file=sys.stderr)
        sys.exit(1)

    if fmt == "pdf" and output_path:
        path = generate_report_pdf(project, selections, output_path)
        print(f"Rapport sparad: {path}", file=sys.stderr)
        # generate_report_pdf returns the .pdf path on success, or a .md path on
        # pandoc fallback. Only the markdown is safe to read as text — opening a
        # binary PDF in text mode raises UnicodeDecodeError on the success path.
        if path.endswith(".md"):
            with open(path) as f:
                print(f.read())
    else:
        report = generate_report_markdown(project, selections)
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            print(f"Rapport sparad: {output_path}", file=sys.stderr)
        print(report)


if __name__ == "__main__":
    main()
