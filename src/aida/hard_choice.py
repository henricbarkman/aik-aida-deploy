"""One question back when the user steers hard towards replacing (DECISIONS 33).

"Måste bytas", "all plastmatta ska bytas" and "retrofit är inte aktuellt" used to
take the keep row away, so the option vanished exactly when someone had stopped
looking at it. Now Aida asks once why, says what a smaller intervention would
save, and counts on replacement as the user said. The decision is never hers.

The question is written here and not by a model, in intake and in the chat alike:
it has to come exactly once, name the right parts and carry a figure that is the
table's. A model only helps to hear a hard choice phrased in a way the patterns
below do not know.

What was asked is kept on the component (`hard_choice`), and in the intake text as
the question itself, because a correction builds the component list anew.
"""

from __future__ import annotations

import re

from aida.data import bevara
from aida.data.climate_data import resolve_category

# Component.hard_choice. CHANGED is asked too: the user came round to keeping the
# part, so the mark on its row goes, and the question does not come back.
SAID = "sagt"
ASKED = "frågat"
CHANGED = "ändrat"
VALUES = (SAID, ASKED, CHANGED)

# The browser writes the same sentence when it rebuilds the intake text
# (askedHardChoices in app.py); the pattern reads it back.
QUESTION = "Du har sagt att det här ska bytas: {names}. Varför måste det bytas?"
_QUESTION_RE = re.compile(r"Du har sagt att det här ska bytas: (.+?)\. Varför måste det bytas\?")
_MAX_NAMES = 5

_GO = r"(?:byt\w*|ersätt\w*|riv\w*|släng\w*|kasser\w*)"
_HARD_RE = re.compile(
    rf"\bmåste\s+(?:\w+\s+){{0,3}}?{_GO}\b"
    rf"|\bmåste\s+(?:bort|ut)\b"
    rf"|\bska\s+(?:absolut|definitivt|ovillkorligen|allihop|allihopa|samtliga|alla)\s+(?:{_GO}|bort|ut)\b"
    rf"|\b(?:all|allt|alla|allting|alltihop|samtliga|varenda)\b(?:\s+[\w-]+){{0,6}}?\s+ska\s+(?:\w+\s+){{0,2}}?(?:{_GO}|bort|ut)\b")
# Turning the smaller intervention down, whatever the part is called.
_NO_REPAIR_RE = re.compile(
    r"\b(?:retrofit\w*|renover\w*|lagning\w*|reparation\w*|bevarande\w*)\b[^.!?;:]{0,40}?"
    r"\b(?:inte|ej)\s+(?:\w+\s+)?(?:aktuell\w*|intressant\w*|alternativ)\b"
    r"|\b(?:inte|ej)\s+aktuellt\s+(?:med\s+(?:retrofit|renovering|lagning)"
    r"|att\s+(?:laga|renovera|reparera|bevara|behålla))\b")
_ALL_RE = re.compile(r"\b(?:all|allt|alla|allting|alltihop|samtliga|varenda)\b")
_EVERYTHING_RE = re.compile(r"\b(?:allt|allting|alltihop)\b")
# The user already said why. Asking then is not listening.
_REASON_RE = re.compile(
    r"trasig|sönder|skad|mög[el]|läck|uttjän|utdöm|utslit|slitn|asbest|\bpcb\b|rost|rutt|rött?a\b"
    r"|sprick|spruck|otät|livsläng|eftersom|på grund av|\bpga\b|därför att|för att|\bkrav|enligt"
    r"|farlig|hygien|lukt")
# Another verb between the part and the hard one: "golvet målas och väggen måste bytas".
_OTHER_VERB_RE = re.compile(r"\b(?:ska|skall|kan|får|\w{2,}as)\b")
# What people call a part when they do not use its name in the list.
_CATEGORY_WORDS = {
    "innervägg": ("vägg", "innervägg"), "yttervägg": ("yttervägg",), "golv": ("golv",),
    "belysning": ("belysning", "armatur", "lampa"), "fönster": ("fönster", "fönstr"), "dörr": ("dörr",),
    "kakel": ("kakel", "klinker"), "undertak": ("undertak", "innertak"), "tak": ("tak", "yttertak"),
    "radiator": ("radiator", "element"), "ventilation": ("ventilation",),
    "fasadskikt": ("fasad",), "hiss": ("hiss",),
}
_PLURAL = r"(?:en|et|n|t|ar|arna|er|erna|na|or|orna)?"


def told_to_replace(condition: str, hard_choice: str) -> bool:
    """Whether the keep row is only a comparison: the user wants the part replaced."""
    return ((condition or "").strip().lower() == bevara.MUST_BE_REPLACED
            or (hard_choice or "") in (SAID, ASKED))


def _candidates(components) -> list[dict]:
    """Parts the question can be about. Not a layer that came with another part, and
    not what does not exist yet."""
    return [c for c in components or [] if isinstance(c, dict) and c.get("id")
            and not c.get("recipe_parent") and not c.get("recipe_bundle")
            and (c.get("existing_condition") or "") != bevara.DOES_NOT_EXIST]


def _stem_in(clause: str, head: str) -> tuple[int, int] | None:
    """"Armaturerna" for a Takarmatur: the last part of a compound, inflected."""
    for m in re.finditer(r"[\wåäö]{4,}", clause):
        for stem in {m.group(), re.sub(r"(?:erna|arna|orna|en|et|er|ar|na|n|t)$", "", m.group())}:
            at = head.rfind(stem)
            if len(stem) >= 4 and at > 0 and len(head) - at - len(stem) <= 3:
                return m.span()
    return None


def _named(clause: str, components: list[dict],
           loose: bool = False) -> list[tuple[dict, tuple[int, int]]]:
    """The parts a clause names, by name, by the end of a compound, or by kind.
    `loose`: "plastmattan" counts as every plastmatta in the list."""
    named = [(c, bevara._tokens(str(c.get("name") or ""))) for c in components]
    heads = [t[0] for _, t in named if t]
    everything = loose or _ALL_RE.search(clause) is not None
    out = []
    for comp, toks in named:
        if not toks:
            continue
        # "All plastmatta" is the floor's and the wall's; "plastmattan på golvet" is not.
        pos = bevara._mentions(clause, toks, heads.count(toks[0]) > 1 and not everything)
        if pos is None and heads.count(toks[0]) == 1:
            pos = _stem_in(clause, toks[0])
        if pos is None:
            kind = resolve_category(str(comp.get("name") or ""), str(comp.get("category") or ""))
            for word in _CATEGORY_WORDS.get(kind, ()):
                m = re.search(rf"\b{word}{_PLURAL}\b", clause)
                if m:
                    pos = m.span()
                    break
        if pos is not None:
            out.append((comp, pos))
    return out


def _hit(clause: str) -> re.Match | None:
    """The hard choice in a clause, unless it is a question or an either-or."""
    if bevara._is_open(clause):
        return None
    m = _HARD_RE.search(clause)
    if m is not None and not bevara._NEGATION.search(m.group()):
        return m
    return _NO_REPAIR_RE.search(clause)


def hard_parts(components, texts: list[str]) -> list[str]:
    """Ids of the parts the user's own words say must go, with no reason given.

    Read clause by clause like bevara.kept_by_user, and as conservative: "golvet
    ska bytas" is a plan and not a hard choice, a question decides nothing, and a
    part the same clause keeps is kept.
    """
    parts = _candidates(components)
    found: list[str] = []
    for text in texts:
        # "Retrofit är inte aktuellt för tvättstället, det ska behållas."
        kept = set(bevara.kept_by_user(parts, text or ""))
        for paragraph in bevara._PARAGRAPH_SPLIT.split(text or ""):
            clauses = [c for c in bevara._CLAUSE_SPLIT.split(paragraph.lower()) if c.strip()]
            for i, clause in enumerate(clauses):
                hit = _hit(clause)
                if hit is None:
                    continue
                context = [clause]
                # "... Den är trasig." right after belongs to the same part.
                if i + 1 < len(clauses) and not _named(clauses[i + 1], parts):
                    context.append(clauses[i + 1])
                about = [c for c, pos in _named(clause, parts) if _belongs(clause, pos, hit)]
                if not about and not _named(clause, parts):
                    for earlier in reversed(clauses[:i]):
                        if bevara._keep_spans(earlier):
                            break  # "WC-stolarna behålls. Allt måste bytas."
                        about = [c for c, _ in _named(earlier, parts)]
                        if about:
                            context.append(earlier)
                            break
                    if not about and _EVERYTHING_RE.search(clause):
                        about = parts
                    elif not about and _HARD_RE.search(clause) is None:
                        # "Retrofit är inte aktuellt" on its own: the parts that go.
                        about = [c for c in parts
                                 if c.get("existing_condition") == bevara.MUST_BE_REPLACED]
                if any(_REASON_RE.search(c) for c in context):
                    continue
                found += [c["id"] for c in about if c["id"] not in found and c["id"] not in kept]
    return found


def _belongs(clause: str, pos: tuple[int, int], hit: re.Match) -> bool:
    """Whether the part at `pos` is what the hard verb is about."""
    for keep in bevara._keep_spans(clause):
        if bevara._gap(pos, keep) < bevara._gap(pos, hit.span()):
            return False
    if pos[1] <= hit.start():
        return _OTHER_VERB_RE.search(clause[pos[1]:hit.start()]) is None
    # After the verb only where it takes an object: "vi måste byta golvet", not
    # "golvet måste bytas och väggen målas".
    passive = re.search(r"(?:as|s|bort|ut)$", hit.group()) is not None
    return pos[0] < hit.end() or not passive


def has_smaller_option(component: dict) -> bool:
    """Whether a repair with a figure exists, before any baseline is computed."""
    name, unit = str(component.get("name") or ""), str(component.get("unit") or "")
    category = resolve_category(name, str(component.get("category") or ""))
    return bevara.repair_for(category, name, unit) is not None


def smaller_option(component: dict, baseline_row: dict | None) -> tuple[str, float] | None:
    """(the keep row's name, kilos it saves against the baseline), or None."""
    from aida.agents.alternatives import preserve_row
    from aida.models import Component

    base = (baseline_row or {}).get("co2e_kg")
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        return None
    row = preserve_row(Component.from_dict(component), baseline_row)
    if row is None or base - row.co2e_kg < 0.5:
        return None
    return row.name, base - row.co2e_kg


def _short_names(components: list[dict]) -> list[str]:
    """"Plastmatta golv" for "Plastmatta golv, våtrum": a comma inside a name makes a
    list unreadable. The full name where two would read the same."""
    full = [str(c.get("name") or "") for c in components]
    short = [re.split(r",| \(", n)[0].strip() or n for n in full]
    return [s if short.count(s) == 1 else n for s, n in zip(short, full, strict=True)]


def question(components: list[dict], baseline_rows: dict | None = None) -> str:
    """The question, about every part at once. With a baseline it carries the
    figures; before one exists it says where they will be."""
    ordered = sorted(components, key=lambda c: not has_smaller_option(c))
    names = _short_names(ordered)
    if len(names) > _MAX_NAMES:
        listed = f"{', '.join(names[:_MAX_NAMES])} och {len(names) - _MAX_NAMES} till"
    else:
        listed = " och ".join(p for p in (", ".join(names[:-1]), names[-1]) if p)
    text = QUESTION.format(names=listed) + " Jag räknar med byte, som du sagt."
    if baseline_rows is None:
        if any(has_smaller_option(c) for c in components):
            text += " Bland alternativen visar jag sedan vad ett mindre ingrepp sparar."
        return text
    savings = [(name, got) for name, c in zip(names, ordered, strict=True)
               if (got := smaller_option(c, baseline_rows.get(c.get("id")))) is not None]
    for name, (row, saved) in savings[:3]:
        amount = f"{saved:,.0f}".replace(",", " ")
        text += (f" Som jämförelse: \"{row}\" för {name} sparar ungefär "
                 f"{amount} kg CO2e mot en ny.")
    if not savings:
        text += " Någon siffra för ett mindre ingrepp har jag inte för det här."
    return text


def _asked_text(description: str) -> str:
    return " | ".join(m.group(1) for m in _QUESTION_RE.finditer(description or ""))


def _was_asked(component: dict, components: list[dict], asked: str) -> bool:
    if not asked:
        return False
    toks = bevara._tokens(str(component.get("name") or ""))
    heads = [t[0] for c in components if (t := bevara._tokens(str(c.get("name") or "")))]
    return bool(toks) and bevara._mentions(
        asked.lower(), toks, heads.count(toks[0]) > 1) is not None


_CONDITION_QUESTION = re.compile(r"gott skick|går att laga|att laga|sitta kvar|behållas")


def apply_to_intake(data: dict, description: str) -> None:
    """Mark the hard choices in an intake result and put the one question first.

    The component's own field is the model's reading; the user's words are read
    here too. `would_clarify` shows four questions at most (INTAKE_CLARIFY_MAX in
    the browser), so the question takes the third guess's place rather than push
    the question about the user's own material out.
    """
    components = [c for c in data.get("components") or [] if isinstance(c, dict)]
    by_words = set(hard_parts(components, bevara.user_words(description)))
    asked = _asked_text(description)
    possible = {c["id"] for c in _candidates(components)}
    new = []
    for comp in components:
        said = comp.pop("hard_choice", "")
        heard = said is True or str(said).lower() == "true" or comp.get("id") in by_words
        if comp.get("id") not in possible or bevara.is_kept(comp.get("existing_condition") or ""):
            continue
        if _was_asked(comp, components, asked):
            comp["hard_choice"] = ASKED
        elif heard:
            comp["hard_choice"] = SAID
            new.append(comp)
    # A question that stops the intake comes first and alone; the next round asks this.
    if not new or data.get("clarification_needed"):
        return
    needs = data.setdefault("needs_analysis", {})
    if not isinstance(needs, dict):
        return
    questions = [str(q) for q in needs.get("would_clarify") or [] if str(q or "").strip()]
    # "Är golvet i så gott skick att det går att laga?" is the same question again.
    ids = {c["id"] for c in new}

    def same(q: str) -> bool:
        about = [c["id"] for c, _ in _named(q, components, loose=True)]
        return bool(about) and ids.issuperset(about) and _CONDITION_QUESTION.search(q) is not None

    questions = [q for q in questions if not same(q.lower())]
    if len(questions) > 3:
        questions = questions[:2] + questions[3:]
    needs["would_clarify"] = [question(new), *questions]
    for comp in new:
        comp["hard_choice"] = ASKED


def mark_from_message(components, message: str) -> list[str]:
    """Chat: mark what the message steers hard on. Returns the ids still to ask about."""
    ask = []
    hit = set(hard_parts(components, [message or ""]))
    for comp in components or []:
        if not isinstance(comp, dict) or comp.get("id") not in hit:
            continue
        if comp.get("hard_choice") == CHANGED:
            comp["hard_choice"] = ASKED
        elif comp.get("hard_choice") != ASKED:
            comp["hard_choice"] = SAID
            ask.append(comp["id"])
    return ask


def gives_reason(message: str) -> bool:
    return _REASON_RE.search((message or "").lower()) is not None
