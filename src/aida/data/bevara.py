"""Keep and repair: an alternative of its own, before reuse and new (DECISIONS 20).

The climate best thing to do with a building part that still works is to leave it
there. Until 2026-11-02 Aida had no way to say so: every component compared new
products and reuse with a new conventional one. The first thing a property owner asks
("does it need replacing at all?") had no row.

A repair has a real figure, and it is counted the same way as everything else: the
material the repair adds times Boverket's value per kg.

    kg per component unit that the repair adds  x  Boverket's A1-A3 per kg

The amounts are typical ones and marked as estimates; a window's new pane has its
own Boverket weight, a coat of paint is the spread rate unit_conversion already
uses for the baseline. A kind of part with no repair we can put material on (a
toilet, a lift, a lamp) has no row: "keep it" with no material would be zero, and
a zero in the table reads as a calculated figure.

The row says what it assumes: that the part is there and can be repaired. Intake
asks about the condition, and a component the user says must be replaced, or that
does not exist yet, gets no row at all.

Boverket 02.07.000, read 2026-11-02. Boverket has no indoor paint and no floor
treatment: "Utomhusfärg, vattenburen akryl" is the proxy for both, and the row names
it. Source for the spread rate of paint: unit_conversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aida.data.massor import BOVERKET_VERSION, DOOR_AREA_M2, WINDOW_AREA_M2

SOURCE_PREFIX = "[Bevara]"
KEPT_LAYER = "lager"  # a recipe's layer that stays as it is (DECISIONS 21)


@dataclass(frozen=True)
class Added:
    """One material the repair adds, per component unit."""

    record: str  # Boverket's name
    a1a3: float
    a4: float
    a5: float
    amount_kg: float
    how: str  # the amount, in words


@dataclass(frozen=True)
class Repair:
    key: str  # goes in the alternative's source, so a saved selection finds it again
    name: str
    unit: tuple[str, ...]  # the component units it applies to
    added: tuple[Added, ...]
    assumes: str

    @property
    def per_unit(self) -> float:
        return sum(a.amount_kg * a.a1a3 for a in self.added)

    @property
    def a4_per_unit(self) -> float:
        return sum(a.amount_kg * a.a4 for a in self.added)

    @property
    def a5_per_unit(self) -> float:
        return sum(a.amount_kg * a.a5 for a in self.added)


# Records from Boverket 02.07.000: (name, A1-A3, A4, A5.1).
_PAINT = ("Utomhusfärg, vattenburen akryl", 2.5, 0.045, 0.127)
_SILICATE = ("Silikatfärg", 1.2, 0.045, 0.0618)
_MORTAR = ("Murbruk A (CS IV)", 0.199, 0.045, 0.0147)
_RENDER = ("Mur- och putsbruk B (CS III)", 0.167, 0.045, 0.0127)
_PANE_2 = ("Isolerruta, dubbelglas (4-16-4)", 1.56, 0.144, 0.0)
_UNDERLAY = ("Underlagspapp", 0.68, 0.045, 0.0448)
_TOPCOAT = ("Ytpapp", 0.56, 0.045, 0.0373)

# Spread rates, kg/m². Two coats outdoors and indoors: unit_conversion's midpoint
# is 0,45 and its range is 0,5-0,7 outdoors and 0,28-0,40 indoors.
_OUTDOOR_PAINT = 0.6
_INDOOR_PAINT = 0.34
_FLOOR_TREATMENT = 0.1  # one coat of oil or lacquer, typical data sheet rates
_PANE_SHARE = 0.8  # the pane's share of a window's area, typical


def _sv(x: float) -> str:
    return f"{round(x, 3):g}".replace(".", ",")


def _added(record: tuple, amount: float, how: str) -> Added:
    name, a1a3, a4, a5 = record
    return Added(name, a1a3, a4, a5, amount, how)


_AREA = ("m2", "m²", "kvm")
_COUNT = ("st", "styck", "stk", "pcs")

_WINDOW_PANE_2 = Repair(
    "fonster-ruta-2", "Behåll bågen, byt till ny isolerruta med två glas", _COUNT,
    (_added(_PANE_2, WINDOW_AREA_M2 * _PANE_SHARE * 20.0,
            f"antagen ruta {_sv(WINDOW_AREA_M2 * _PANE_SHARE)} m² × 20 kg/m² (Boverket)"),),
    "bågar och karmar är friska och tål den nya rutans vikt")
_WINDOW_PAINT = Repair(
    "fonster-mala", "Renovera och måla om befintligt fönster", _COUNT,
    (_added(_PAINT, WINDOW_AREA_M2 * 0.7 * _OUTDOOR_PAINT,
            f"antagen målad yta {_sv(WINDOW_AREA_M2 * 0.7)} m² × {_sv(_OUTDOOR_PAINT)} kg/m²"),),
    "karmar och bågar går att laga och glaset behålls")
_DOOR_PAINT = Repair(
    "dorr-mala", "Renovera och måla om befintlig dörr", _COUNT,
    (_added(_PAINT, DOOR_AREA_M2 * 2 * _INDOOR_PAINT,
            f"två sidor, {_sv(DOOR_AREA_M2)} m² per sida × {_sv(_INDOOR_PAINT)} kg/m²"),),
    "dörren uppfyller kraven på ljud och brand där den sitter")
_FACADE_PAINT = Repair(
    "fasad-mala", "Laga och måla om befintlig träfasad", _AREA,
    (_added(_PAINT, _OUTDOOR_PAINT, f"två strykningar, {_sv(_OUTDOOR_PAINT)} kg/m²"),),
    "panelen är frisk utom enstaka bräder")
_FACADE_RENDER = Repair(
    "fasad-puts", "Laga puts och avfärga befintlig fasad", _AREA,
    (_added(_RENDER, 2.0, "lagning av tio procent av ytan, 2 kg/m² räknat på hela fasaden"),
     _added(_SILICATE, _OUTDOOR_PAINT, f"två strykningar, {_sv(_OUTDOOR_PAINT)} kg/m²")),
    "putsen sitter fast utom på mindre partier")
_BRICK_REPOINT = Repair(
    "fasad-fogar", "Foga om befintlig tegelfasad", _AREA,
    (_added(_MORTAR, 5.0, "fogbruk, 5 kg/m²"),),
    "tegelstenen är hel och det är fogarna som behöver lagas")
_WALL_PAINT = Repair(
    "vagg-mala", "Spackla och måla om befintlig vägg", _AREA,
    (_added(_PAINT, _INDOOR_PAINT, f"två strykningar, {_sv(_INDOOR_PAINT)} kg/m²"),),
    "väggen står kvar och klarar kraven på ljud, brand och fukt")
_FLOOR_SAND = Repair(
    "golv-slipa", "Slipa och behandla befintligt trägolv", _AREA,
    (_added(_PAINT, _FLOOR_TREATMENT, f"olja eller lack, {_sv(_FLOOR_TREATMENT)} kg/m²"),),
    "golvet har kvar slitskikt nog för en slipning")
_FLOOR_CARE = Repair(
    "golv-laga", "Laga och behandla befintligt golv", _AREA,
    (_added(_PAINT, _FLOOR_TREATMENT, f"ytbehandling, {_sv(_FLOOR_TREATMENT)} kg/m²"),),
    "mattan sitter fast och är hel utom mindre skador")
_TILE_REGROUT = Repair(
    "kakel-fogar", "Foga om och laga befintligt kakel eller klinker", _AREA,
    (_added(_MORTAR, 0.5, "fogbruk, 0,5 kg/m²"),),
    "plattorna sitter fast och tätskiktet bakom är friskt")
_ROOF_UNDERLAY = Repair(
    "tak-lagga-om", "Lägg om befintliga takpannor på ny underlagspapp", _AREA,
    (_added(_UNDERLAY, 4.0, "underlagspapp, 4 kg/m² (Boverket)"),),
    "pannorna är hela och går att lägga tillbaka")
_ROOF_TOPCOAT = Repair(
    "tak-papp", "Lägg ny ytpapp på befintligt papptak", _AREA,
    (_added(_TOPCOAT, 5.0, "ytpapp, 5 kg/m² (Boverket)"),),
    "underlaget är torrt och friskt")
_ROOF_PAINT = Repair(
    "tak-mala", "Tvätta och måla om befintligt plåttak", _AREA,
    (_added(_PAINT, _OUTDOOR_PAINT, f"två strykningar, {_sv(_OUTDOOR_PAINT)} kg/m²"),),
    "plåten är tät och utan genomrostning")
_CEILING_PAINT = Repair(
    "undertak-mala", "Behåll befintligt undertak och måla om det", _AREA,
    (_added(_PAINT, _INDOOR_PAINT, f"två strykningar, {_sv(_INDOOR_PAINT)} kg/m²"),),
    "plattorna är hela och klarar kraven på ljud och brand")
_RADIATOR_PAINT = Repair(
    "radiator-mala", "Behåll befintlig radiator, rengör och måla om", _COUNT,
    (_added(_PAINT, 2.0 * _INDOOR_PAINT, f"antagen yta 2 m² × {_sv(_INDOOR_PAINT)} kg/m²"),),
    "radiatorn är tät och passar den värme huset ska ha")
_KITCHEN_PAINT = Repair(
    "inredning-mala", "Behåll inredningen och måla om luckorna", _COUNT,
    (_added(_PAINT, 1.0 * _INDOOR_PAINT, f"antagen yta 1 m² × {_sv(_INDOOR_PAINT)} kg/m²"),),
    "stommen i skåpen är frisk")

_REPAIRS = (_WINDOW_PANE_2, _WINDOW_PAINT, _DOOR_PAINT, _FACADE_PAINT, _FACADE_RENDER,
            _BRICK_REPOINT, _WALL_PAINT, _FLOOR_SAND, _FLOOR_CARE, _TILE_REGROUT,
            _ROOF_UNDERLAY, _ROOF_TOPCOAT, _ROOF_PAINT, _CEILING_PAINT, _RADIATOR_PAINT,
            _KITCHEN_PAINT)
BY_KEY: dict[str, Repair] = {r.key: r for r in _REPAIRS}


def _has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


# A row called this is new whatever the condition says. Not "Nya fönster" or "Nytt
# tak": those replace something that is there, and that is the choice this module is for.
_NEW_WALL = ("ny vägg", "nya vägg", "ny innervägg", "nya innervägg")


def is_new_wall(name: str, condition: str = "") -> bool:
    return ((condition or "").strip().lower() == DOES_NOT_EXIST
            or _has((name or "").lower(), *_NEW_WALL))


def is_wood(text: str) -> bool:
    """"Träpanel" and "lärkträ", not "Fasadputs, sträv"."""
    return re.search(r"(?<!s)trä", text or "") is not None


def repair_for(category: str, name: str, unit: str) -> Repair | None:
    """The repair that fits a component, or None when none fits.

    `name` is the component's name with the baseline's assumed material appended.
    What decides is what the part is. A category that holds several kinds of part
    takes its repair from the name, and no match gives no row: painting a concrete
    wall is not repairing a brick one.
    """
    text = (name or "").lower()
    unit = (unit or "").strip().lower()
    repair: Repair | None = None
    # "Våtrumsmatta, vägg" without a category reads as a floor by its material.
    if category == "golv" and "vägg" in text and "golv" not in text:
        category = "innervägg"
    if category == "fönster":
        repair = _WINDOW_PAINT if _has(text, "renover", "måla") else _WINDOW_PANE_2
    elif category == "dörr":
        repair = None if _has(text, "ytterdörr", "entré", "brand") else _DOOR_PAINT
    elif category == "fasadskikt":
        # The baseline's material is wood whatever the facade is (DECISIONS 24), so
        # what the row itself names goes first: fibre cement is no wooden facade.
        if _has(text, "fibercement", "eternit", "plåt", "skiv"):
            repair = None
        elif _has(text, "puts"):
            repair = _FACADE_RENDER
        elif _has(text, "tegel"):
            repair = _BRICK_REPOINT
        elif _has(text, "panel") or is_wood(text):
            repair = _FACADE_PAINT
    elif category == "yttervägg":
        if _has(text, "tegel"):
            repair = _BRICK_REPOINT
        elif _has(text, "puts"):
            repair = _FACADE_RENDER
    elif category == "innervägg":
        repair = None if is_new_wall(text) or _has(text, "tegel", "betong") else _WALL_PAINT
    elif category == "golv":
        if _has(text, "parkett", "trägolv", "massivgolv", "plank"):
            repair = _FLOOR_SAND
        elif _has(text, "linoleum", "vinyl", "våtrumsmatta", "plastmatta", "plastgolv", "pvc", "gummi"):
            repair = _FLOOR_CARE
        elif _has(text, "klinker"):
            repair = _TILE_REGROUT
    elif category == "kakel":
        repair = _TILE_REGROUT
    elif category == "tak":
        if _has(text, "plåt", "falsat"):
            repair = _ROOF_PAINT
        elif _has(text, "takpann", "panna", "pannor", "tegel"):
            repair = _ROOF_UNDERLAY
        elif _has(text, "papp"):
            repair = _ROOF_TOPCOAT
    elif category == "undertak":
        repair = _CEILING_PAINT
    elif category == "radiator":
        repair = _RADIATOR_PAINT
    elif category == "fast_inredning":
        repair = _KITCHEN_PAINT if _has(text, "kök", "skåp", "lucka", "luckor") else None
    if repair is None or unit not in repair.unit:
        return None
    return repair


# existing_condition on a Component, as intake reads it from the user's words.
CAN_BE_REPAIRED = "går att laga"
# Decided, not just possible: the user says the part stays or goes back up
# ("ska återmonteras", "sitter kvar"). Daniel's four duschrum, 2026-12-14: his
# washbasins and toilets "ska återmonteras" were read as "går att laga", a toilet
# has no repair row, and the report counted them as new until he had said it
# three times. A kept part gets a row even with nothing to repair, and that row
# is what the part stands on until the user chooses otherwise (DECISIONS 29).
KEPT = "behålls"
MUST_BE_REPLACED = "måste bytas"
DOES_NOT_EXIST = "finns inte"
CONDITIONS = (CAN_BE_REPAIRED, KEPT, MUST_BE_REPLACED, DOES_NOT_EXIST)
# The source key of the row for a kept part with no repair to put material on.
REMOUNT = "atermontera"


def is_kept(condition: str) -> bool:
    return (condition or "").strip().lower() == KEPT


def is_remount(source: str) -> bool:
    return (source or "").strip() == f"{SOURCE_PREFIX} {REMOUNT}"


def offered(condition: str) -> bool:
    """Whether the row is shown. Not when there is nothing there. An unstated
    condition is shown with its assumption, so the option is on the table in the
    phase when it can still be taken. A part the user said must go has the row too
    since 2026-12-18 (DECISIONS 33): as a comparison, marked, never a default."""
    return (condition or "").strip().lower() != DOES_NOT_EXIST


def remount_reasoning() -> str:
    """The text of the row for a kept part with nothing to repair."""
    return ("Du har sagt att den befintliga delen behålls, så ingen ny produkt köps och "
            "baslinjens klimatpåverkan undviks. Siffran är noll eftersom inget nytt "
            "material räknas: små delar vid återmonteringen (fästen, packningar, en "
            "spolmekanism) och arbetet ingår inte. Priset för demontering och "
            "återmontering är okänt; skriv det om du vet det.")


# What the user says when a part stays or goes back up. Not "återbrukas" alone:
# that is as often reuse somewhere else, and an unsure match must not mark a part
# kept. Matched in the user's own words only, never in Aida's questions, which
# ask exactly this ("kan de sitta kvar eller återmonteras?").
_KEEP_RE = re.compile(
    r"\b(?:återmonter\w*|behålls|behållas|behålla|behåller|bevaras|"
    r"sitt(?:a|er) kvar|vara kvar|står kvar|stå kvar|lämnas kvar|"
    r"återanvänd\w* på plats|återbruka\w* på plats)\b")
# "nya tvättställ" says new as plainly as "tvättställen byts" (review, 2026-12-17).
_REPLACE_RE = re.compile(
    r"\b(?:byt\w*|ersätt\w*|riv\w*|utdöm\w*|kasser\w*|slängs|tas bort|ny|nya|nytt)\b")
# A keep clause about "everything else" names no part, and reaching back from it
# would keep the very parts the sentence before called new.
_GENERIC_RE = re.compile(r"\b(?:allt annat|resten|övrig\w*|annat|andra delar)\b")
_NEGATION = re.compile(r"\b(?:inte|ej|icke|aldrig|inga|ingen|inget)\b")
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;:])\s+|,?\s+(?:men|medan)\s+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\n\s*[-•*]\s+")
_STOPWORDS = {"befintlig", "befintliga", "befintligt", "ny", "nya", "nytt", "byte",
              "utbyte", "av", "och", "med", "i", "på", "för", "till", "st"}
_INFLECTION = r"(?:en|et|n|t|ar|arna|er|erna|na|or|orna)?"

# Sections of the intake text that are Aida's or the browser's, not the user's.
_NOT_USER_HEADERS = ("Aidas frågor:", "Komponenter som redan identifierats:",
                     "Tidigare diskussion i sessionen:", "Svar på Aidas frågor:",
                     "Projektnamn:")
_USER_HEADERS = ("Korrigering från användaren:", "Projektbeskrivning:")


def user_words(description: str) -> list[str]:
    """The user's own text in an intake description, one string per answer.

    The intake text is the description, then "Svar på Aidas frågor" with Aida's
    question and the user's answer on lines of their own, and on a correction a
    longer context (app.py buildCorrectionContext). The browser scrubs these
    headers out of anything the user typed, so they mark real sections.
    """
    out: list[str] = []
    current: list[str] = []
    mode = "user"

    def flush():
        if current:
            out.append("\n".join(current).strip())
            current.clear()

    for line in (description or "").splitlines():
        stripped = line.strip()
        header = next((h for h in _NOT_USER_HEADERS + _USER_HEADERS
                       if stripped.startswith(h)), None)
        role = re.match(r"(Användaren?|Aida)\u200b?:\s?(.*)", stripped)
        if header:
            flush()
            rest = stripped[len(header):].strip()
            if header in _USER_HEADERS:
                mode = "user"
                if rest:
                    current.append(rest)
            else:
                mode = "other"
            continue
        if role:
            flush()
            mode = "user" if role.group(1).startswith("Användar") else "other"
            if mode == "user" and role.group(2):
                current.append(role.group(2))
            continue
        if mode == "user":
            current.append(line)
    flush()
    return [t for t in out if t]


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^\wåäöÅÄÖ]+", (name or "").lower())
            if len(t) >= 2 and t not in _STOPWORDS and not t.isdigit()]


def _mentions(clause: str, tokens: list[str], need_second: bool) -> tuple[int, int] | None:
    """Where in the clause the component is named, or None."""
    head = re.search(rf"\b{re.escape(tokens[0])}{_INFLECTION}\b(?:-\w+)?", clause)
    if head is None:
        return None
    if need_second and not any(re.search(rf"\b{re.escape(t)}", clause) for t in tokens[1:]):
        return None
    return head.span()


def _gap(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Characters between two spans."""
    return b[0] - a[1] if b[0] >= a[1] else a[0] - b[1]


def _is_open(clause: str) -> bool:
    """A question or an either-or is not a decision: "Ska tvättställen behållas
    eller bytas?" keeps nothing."""
    return clause.rstrip().endswith("?") or re.search(r"\beller\b", clause) is not None


def _keep_spans(clause: str) -> list[tuple[int, int]]:
    if _is_open(clause):
        return []
    spans = []
    for m in _KEEP_RE.finditer(clause):
        before = clause[max(0, m.start() - 25):m.start()]
        after = clause[m.end():m.end() + 8]
        if _NEGATION.search(before) or re.match(r"\s*(?:inte|ej)\b", after):
            continue
        spans.append((m.start(), m.end()))
    return spans


def kept_by_user(components: list[dict], description: str) -> list[str]:
    """Ids of the components the user's own words say stay or go back up.

    A safety net under the model, not a replacement for it: the model reads the
    condition too, and this only ever adds "behålls". Conservative on purpose. A
    clause with a keep verb that names the part marks it, unless a replace verb
    sits nearer the name ("tvättställen byts och WC-stolarna återmonteras"). A
    keep clause that names nothing ("Ska återmonteras alltså.") reaches back in
    the same paragraph to the nearest clause that names parts, and stops there if
    that clause replaces something or calls it new; one about "allt annat" or
    "resten" reaches nowhere. A question or an either-or keeps nothing. A name
    two components share ("Plastmatta
    golv", "Plastmatta vägg") needs a second word of the name in the text too.
    """
    named = [(c, _tokens(str(c.get("name") or ""))) for c in components
             if isinstance(c, dict)]
    named = [(c, t) for c, t in named if t]
    heads = [t[0] for _, t in named]
    kept: list[str] = []

    def mark(clause: str, keep: list[tuple[int, int]], replace: list[tuple[int, int]]) -> None:
        for comp, toks in named:
            pos = _mentions(clause, toks, heads.count(toks[0]) > 1)
            if pos is None:
                continue
            near_keep = min(_gap(pos, k) for k in keep)
            near_replace = min((_gap(pos, r) for r in replace), default=None)
            if near_replace is None or near_keep < near_replace:
                cid = str(comp.get("id") or comp.get("name"))
                if cid not in kept:
                    kept.append(cid)

    for text in user_words(description):
        for paragraph in _PARAGRAPH_SPLIT.split(text):
            clauses = [c for c in _CLAUSE_SPLIT.split(paragraph.lower()) if c.strip()]
            for i, clause in enumerate(clauses):
                keep = _keep_spans(clause)
                if not keep:
                    continue
                replace = [m.span() for m in _REPLACE_RE.finditer(clause)]
                if any(_mentions(clause, t, heads.count(t[0]) > 1) is not None
                       for _, t in named):
                    mark(clause, keep, replace)
                    continue
                if _GENERIC_RE.search(clause):
                    continue
                for earlier in reversed(clauses[:i]):
                    if not any(_mentions(earlier, t, heads.count(t[0]) > 1) is not None
                               for _, t in named):
                        continue
                    if not (_REPLACE_RE.search(earlier) or _KEEP_RE.search(earlier)
                            or _is_open(earlier)):
                        # The parts are named here and kept by the later verb:
                        # measure as if the verb stood right after the clause.
                        mark(earlier, [(len(earlier), len(earlier))], [])
                    break
    return kept


def reasoning(repair: Repair, condition: str, unit: str, told_to_replace: bool = False) -> str:
    """The row's text: what is done, the arithmetic, and what it assumes.

    `told_to_replace` is the user steering hard (DECISIONS 33): the row then says it
    is a comparison before it says anything else."""
    parts = "; ".join(
        f"{a.how} × {_sv(a.a1a3)} kg CO2e/kg ({a.record})" for a in repair.added)
    said = (condition or "").strip().lower()
    told = said in (CAN_BE_REPAIRED, KEPT)
    how = "att delen behålls" if said == KEPT else "att det går att laga"
    assume = (f"Du har sagt {how}. Det förutsätter att {repair.assumes}."
              if told else
              f"Förutsätter att delen finns kvar och att {repair.assumes}. Skicket är "
              f"inte angivet, så kontrollera det innan siffran används.")
    if told_to_replace or said == MUST_BE_REPLACED:
        assume = (f"Du har sagt att den ska bytas, så raden är en jämförelse: den visar vad ett "
                  f"mindre ingrepp hade gett. Det förutsätter att {repair.assumes}.")
    return (f"Befintlig del behålls och lagas. Klimatvärdet är det som tillförs: {parts} "
            f"= {_sv(repair.per_unit)} kg CO2e/{unit} (Boverkets klimatdatabas "
            f"{BOVERKET_VERSION}; åtgången är en uppskattning). Arbetet och rivningen av "
            f"det gamla ingår inte. {assume}")
