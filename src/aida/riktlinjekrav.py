"""Karlstads byggriktlinjer som regler: vad som gäller en komponent och ett alternativ.

Henric 2026-12-17, efter mötet med Daniel Appelholm: riktlinjerna ska användas i
planeringen och i vilka alternativ som visas, inte bara gå att söka i chatten.
Baslinjen tar inte hänsyn till dem (hans beslut). Varför det blev så här och
vad som valdes bort: docs/DECISIONS.md, beslut 30.

Varje krav nedan är ett citat ur riktlinjerna, ordagrant, med dokument,
utgåva och avsnitt (``knowledge.label``). Testet
``scripts/test_riktlinjekrav.py`` kör varje citat genom
``knowledge.quote_in_source`` och fäller ett citat som inte står i sitt
avsnitt. Ett krav som inte går att citera finns inte här.

Tre utfall per alternativ (Annas punkt i PROGRESS 2026-09-07):

* ``uppfyller``: radens egna uppgifter säger att kravet är uppfyllt.
* ``bryter``: radens egna uppgifter säger att kravet bryts. Alternativet visas
  inte, och komponenten säger vad som lämnades bort och mot vilket krav.
* ``oklart``: raden hör till det kravet gäller men säger inte nog, eller så är
  det oklart om kravet gäller projektet (``galler`` gav OKLART). Visas, märkt.

En rad märks bara när dess egna uppgifter (namn, tillverkare, deklarerat
värde) säger något. Ett krav som ingen rad kan visa (betongens nivå,
Byggvarubedömningen, U-värden) står på komponenten som ett krav att
kontrollera för alla alternativ, och listas i rapporten.

Regeluppsättningen är versionerad: ``VERSION`` följer med i varje analys, så
att en sparad analys går att läsa mot de regler den räknades med. En analys
med en äldre version får den nya planen när den öppnas.

- 1 (2026-12-17): första versionen, utgåva 8.
- 2 (2026-12-17): det en komponent ersätter läses inte som det som planeras
  ("Takarmatur (ersätter lysrörsarmatur)" bröt mot LED-kravet i planen).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from aida import knowledge

VERSION = "2"
VERSION_DATUM = "2026-12-17"
UTGAVA = 8

UPPFYLLER = "uppfyller"
BRYTER = "bryter"
OKLART = "oklart"

JA = "ja"
NEJ = "nej"

MATERIAL = "material"
UTFORANDE = "utforande"
PROJEKT = "projekt"

# Hur många bortsorterade rader en komponent räknar upp med namn. Resten
# räknas, så att det går att se hur många det var.
BORTVALDA_MAX = 12


# ---------------------------------------------------------------------------
# Läget: komponenten och projektet, som text att läsa ord ur
# ---------------------------------------------------------------------------

def _get(obj, key, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _lower(*parts) -> str:
    return " ".join(str(p or "") for p in parts).lower()


@dataclass(frozen=True)
class Lage:
    """En komponent i sitt projekt, som riktlinjerna läser den.

    ``namn`` och ``text`` är komponentens (text = namn, användning och
    befintligt skick), ``byggnad`` är byggnadstyp och projektnamn, ``projekt``
    dessutom beskrivningen. Allt i gemener.
    """
    namn: str = ""
    text: str = ""
    kategori: str = ""
    byggnad: str = ""
    projekt: str = ""
    komponenter: tuple[str, ...] = ()


def lage_for(component, project, kategori: str | None = None) -> Lage:
    """Läget för en komponent (objekt eller dict) i ett projekt (objekt eller dict).

    ``kategori``: den kategori alternativsökningen dirigerade komponenten
    till, när den skiljer sig från komponentens egen ("Väggytskikt" som
    söks bland kakel). Utan den gäller komponentens egen.
    """
    needs = _get(project, "needs_analysis", None) or {}
    from_user = _get(needs, "from_user", "") if needs else ""
    comps = _get(project, "components", []) or []
    byggnad = _lower(_get(project, "building_type"), _get(project, "name"))
    egen = str(_get(component, "category") or "") if component is not None else ""
    return Lage(
        namn=_lower(_get(component, "name")) if component is not None else "",
        text=_lower(_get(component, "name"), _get(component, "usage_context"),
                    _get(component, "existing_condition")) if component is not None else "",
        kategori=kategori or egen,
        byggnad=byggnad,
        projekt=_lower(byggnad, _get(project, "description"), from_user),
        komponenter=tuple(_lower(_get(c, "name")) for c in comps),
    )


def _s(pattern: str, text: str) -> bool:
    return re.search(pattern, text) is not None


# Byggnadens sort. Ur byggnadstyp, projektnamn och beskrivning.
def skola(l: Lage) -> bool:
    """Skola utan förskola: grundskola, gymnasium, skolkök."""
    # "elev" but not "elevation" or "elevator" in an English description.
    return _s(r"(?<!för)skol|gymnasi|\belev(?!at)", l.projekt)


def forskola(l: Lage) -> bool:
    return _s(r"förskol", l.projekt)


def idrott(l: Lage) -> bool:
    return _s(r"idrott|sporthall|gymnastiksal|simhall|badhus|ishall", l.projekt)


def storkok(l: Lage) -> bool:
    return _s(r"storkök|produktionskök|tillagningskök|mottagningskök|skolkök", l.projekt + " " + l.text)


def nybygge(l: Lage) -> bool:
    return _s(r"nybygg|nyproduktion|ny byggnad|nytt hus|nytillverk", l.projekt)


# Våtrum: komponentens egen text, eller en byggnad/ett projektnamn som är
# våtrum (Daniels "Verksamhetslokal (duschrum/RWC)"). Beskrivningen räknas
# inte, så att en skola med ett WC i beskrivningen inte gör varje vägg till
# en våtrumsvägg.
_VAT = r"våtrum|våtutrymme|dusch|badrum|\bbad\b|\brwc\b|\bwc\b|toalett|tvättstuga|omklädning"


def vatrum(l: Lage) -> bool:
    return _s(_VAT, l.text) or _s(_VAT, l.byggnad)


def rwc(l: Lage) -> bool:
    return _s(r"\brwc\b|handikapp[- ]?wc|tillgänglig[a-z]* (wc|toalett)|rullstol", l.text + " " + l.projekt)


# Komponentens sort. Ur namn och kategori.
def golv(l: Lage) -> bool:
    if l.kategori == "golv":
        return True
    return _s(r"golv|matta", l.namn) and not _s(r"vägg|tak|golvbrunn|golvvärme|golvskärm|sockel", l.namn)


def plastgolv_namngivet(l: Lage) -> bool:
    return golv(l) and _s(r"plastmatta|plastgolv|vinyl|pvc|våtrumsmatta|säkerhetsmatta|halkskydd", l.text)


# Något som sitter på en vägg är ingen vägg: en vägglampa eller ett vägguttag
# ska inte få kraven på väggens ytskikt.
_PA_VAGG = (r"vägglamp|väggarmatur|vägguttag|väggfläkt|väggskåp|vägghängd|väggmonter|"
            r"väggfäste|väggur\b|väggkontakt|väggdon|väggbrytare|väggspegel|vägghylla")


def vagg(l: Lage) -> bool:
    if l.kategori in ("innervägg", "farg"):
        return True
    return _s(r"vägg", l.namn) and not _s(_PA_VAGG, l.namn)


def wc(l: Lage) -> bool:
    return _s(r"\bwc\b|wc-stol|toalettstol|klosett|toalett(?!pappers|borste)", l.namn) and not _s(
        r"sits|pappershållare|borste", l.namn)


def dusch(l: Lage) -> bool:
    return _s(r"dusch", l.namn) and not _s(r"duschvägg|duschdraperi|duschstång|duschhylla", l.namn)


def blandare(l: Lage) -> bool:
    return _s(r"blandare|tappventil|\bkran\b|vattenkran", l.namn)


def tvattstall(l: Lage) -> bool:
    return _s(r"tvättställ|handfat|tvättränna|diskbänk|\bho\b", l.namn) and not _s(r"blandare", l.namn)


def belysning(l: Lage) -> bool:
    return l.kategori == "belysning" or _s(r"armatur|belysning|lampa|plafond|downlight|ljuskälla", l.namn) and not blandare(l)


def fonster(l: Lage) -> bool:
    if _s(r"fönsterbänk|fönsterbleck|fönsterglas|glasparti|innerfönster|fönsterfilm|persienn", l.namn):
        return False
    return l.kategori == "fönster" or _s(r"fönster", l.namn)


def innerdorr(l: Lage) -> bool:
    if not (l.kategori == "dörr" or _s(r"dörr", l.namn)):
        return False
    if _s(r"dörr(stängare|handtag|matta|klocka|trycke|beslag|öppnare|automatik|stopp)", l.namn):
        return False
    return not _s(r"ytterdörr|entré|port\b|garage|fasad|stål|brand|glasdörr|dusch|skjutdörr|hiss", l.namn)


def tak(l: Lage) -> bool:
    return l.kategori == "tak" or _s(r"yttertak|takpapp|takplåt|takpann|takbeläggning|takomläggning|tätskikt tak", l.namn)


def innertak(l: Lage) -> bool:
    return l.kategori == "undertak" or _s(r"innertak|undertak|tak i |akustikplatt", l.namn)


def radiator(l: Lage) -> bool:
    # "Element" alone or as värmeelement, not betong- or väggelement.
    return l.kategori == "radiator" or _s(r"radiator|(?<![a-zåäö])element\b|värmeelement", l.namn)


def stal(l: Lage) -> bool:
    return _s(r"stål|\bhea\b|\bheb\b|\bhem\b|\bipe\b|\bupe\b|\bvkr\b|\bkkr\b", l.namn) and not _s(
        r"stålregel|stålreglar|reglar|plåt|rostfri|dörr|diskbänk|bänk", l.namn)


def balk(l: Lage) -> bool:
    return _s(r"balk|\bhea\b|\bheb\b|\bhem\b|\bipe\b|\bupe\b|bärlina", l.namn)


def armering(l: Lage) -> bool:
    return _s(r"armering|armeringsjärn|armeringsnät", l.namn)


def betong(l: Lage) -> bool:
    return _s(r"betong|håldäck|plattbärlag|platsgjut", l.namn) and not _s(r"avjämning|spackel", l.namn)


def tra(l: Lage) -> bool:
    return _s(r"\bträ|massivträ|limträ|kl-trä|\bclt\b|virke|träpanel|träfasad|trästomme|träregel", l.namn)


def stomme(l: Lage) -> bool:
    return l.kategori == "stomme" or _s(r"stomme|bjälklag|bärande", l.namn)


def kokinredning(l: Lage) -> bool:
    if _s(r"spegel|bänkskiva|diskbänk|\bho\b|hylla|garderob", l.namn):
        return False
    return (l.kategori == "fast_inredning" or _s(r"kök", l.namn)) and _s(
        r"kök|lucka|luckor|lådfront|skåp|inredning|snickeri", l.namn)


def vitvara(l: Lage) -> bool:
    return l.kategori == "vitvaror" or _s(
        r"kylskåp|frys|diskmaskin|\bspis\b|spisar|\bugn|\bhäll\b|spishäll|induktionshäll|"
        r"keramikhäll|tvättmaskin|torktumlare|vitvar", l.namn)


def spis(l: Lage) -> bool:
    return _s(r"\bspis|\bhäll\b|spishäll|induktion|keramikhäll", l.namn)


def kok_flakt(l: Lage) -> bool:
    return _s(r"köksfläkt|spisfläkt|spiskåpa|fläktkåpa|köksventilation", l.namn)


def vent_aggregat(l: Lage) -> bool:
    return _s(r"aggregat|\bftx\b|luftbehandling|ventilationsaggregat", l.namn) and not _s(r"kyl", l.namn)


def flakt(l: Lage) -> bool:
    return vent_aggregat(l) or (_s(r"fläkt", l.namn) and not kok_flakt(l))


def luftdon(l: Lage) -> bool:
    return _s(r"luftdon|tilluftsdon|frånluftsdon|\bdon\b|ventilationsdon|frånluftsventil|tilluftsventil", l.namn)


def kyla(l: Lage) -> bool:
    return l.kategori == "kylanläggning" or _s(r"komfortkyla|kylaggregat|kylmaskin|kylanläggning|luftkonditionering", l.namn)


def varmepump(l: Lage) -> bool:
    return _s(r"värmepump", l.namn)


def hiss(l: Lage) -> bool:
    return l.kategori == "hiss" or _s(r"\bhiss", l.namn)


def golvbrunn(l: Lage) -> bool:
    return _s(r"golvbrunn", l.namn)


def stupror(l: Lage) -> bool:
    return _s(r"stuprör|hängränn|takavvattning|takränn", l.namn)


def snorasskydd(l: Lage) -> bool:
    return _s(r"snörasskydd", l.namn)


def golvvarme(l: Lage) -> bool:
    return _s(r"golvvärme", l.namn)


def eluttag(l: Lage) -> bool:
    return _s(r"uttag", l.namn) and (l.kategori == "el" or _s(r"el|vägg", l.namn))


def el(l: Lage) -> bool:
    return l.kategori == "el" or _s(r"\bel\b|elinstallation|kabel|kablage|elcentral", l.namn)


def massagolv(l: Lage) -> bool:
    return _s(r"massagolv|epoxi|polyuretangolv|pu-golv|akrylatgolv", l.namn)


def tappvatten(l: Lage) -> bool:
    return blandare(l) or dusch(l) or tvattstall(l) or _s(r"tappvatten|vattenledning|rör\b|rörinstallation", l.namn)


def har_plastgolv(l: Lage) -> bool:
    """Projektet har (eller planerar) plastmatta på golvet."""
    return any(_s(r"plastmatta|vinyl|plastgolv|våtrumsmatta", n) and not _s(r"vägg", n)
               for n in l.komponenter) or _s(r"plastmatta på golv|plastmatta golv", l.projekt)


# ---------------------------------------------------------------------------
# Raden: ett alternativ, en katalograd eller en annons, som riktlinjerna läser den
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rad:
    namn: str
    agare: str = ""
    # epd: katalograd. reuse: annons på Palats. preserve: behåll och laga.
    # planerad: komponenten själv, som den står i projektet.
    sort: str = "epd"
    gwp: float | None = None
    enhet: str = ""
    kategori: str = ""
    underkategori: str = ""

    @property
    def text(self) -> str:
        return _lower(self.namn, self.underkategori)


def rad_fran_katalog(row: dict) -> Rad:
    try:
        gwp = float(row.get("gwp_a1a3")) if row.get("gwp_a1a3") is not None else None
    except (TypeError, ValueError):
        gwp = None
    return Rad(namn=str(row.get("name") or ""), agare=str(row.get("owner") or ""), sort="epd",
               gwp=gwp, enhet=str(row.get("unit") or ""), kategori=str(row.get("category") or ""),
               underkategori=str(row.get("subcategory") or ""))


def rad_fran_annons(listing) -> Rad:
    return Rad(namn=_lower(_get(listing, "title"), _get(listing, "description"))[:400], sort="reuse")


def rad_fran_alternativ(alt) -> Rad:
    typ = _get(alt, "alternative_type")
    sort = {"preserve": "preserve", "reuse": "reuse"}.get(typ, "epd")
    return Rad(namn=str(_get(alt, "name") or ""), sort=sort,
               underkategori=str(_get(alt, "reasoning") or "")[:300] if sort == "preserve" else "")


# Det som byts ut eller redan finns, i ett komponentnamn. "Takarmatur (ersätter
# lysrörsarmatur)" planerar en takarmatur, inte ett lysrör. Fyra former, i den
# här ordningen:
# - en parentes med ett sådant ord stryks hel;
# - "byte av X till/mot Y": X stryks, Y står kvar. Utan "till/mot" står X kvar,
#   för "Byte av fönster" planerar fönster;
# - passiv form, "X ersätts av Y" och "X byts ut": X stryks, det efter verbet
#   står kvar;
# - "ersätter X", "befintlig X", "gamla X": X stryks fram till nästa
#   skiljetecken eller "och/med/till/mot".
_BYTS_STOPP = r"[,;:()/–]|\s-\s"
_BYTS_FRAMAT = (r"\b(?:ersätter|ersätta|ersättning\s+för|i\s+stället\s+för|istället\s+för"
                r"|byter\s+ut|byta\s+ut|befintlig[at]?|gamla|gammalt?|nuvarande|tidigare|dagens)\b")
_BYTS_PASSIV = r"\b(?:ersätts|byts(?:\s+ut)?)\b"
_BYTS_PARENTES = re.compile(r"\([^()]*(?:" + _BYTS_FRAMAT + "|" + _BYTS_PASSIV
                            + r"|\b(?:ut)?byte\s+av\b)[^()]*\)")
_BYTS_BYTE_AV = re.compile(r"\b(?:ut)?byte\s+av\b(?:(?!" + _BYTS_STOPP + r").)*?(?=\s+(?:till|mot)\s)")
_BYTS_FORE_PASSIV = re.compile(r"(?:^|(?<=[,;:()/–]))(?:(?!" + _BYTS_STOPP + r").)*?" + _BYTS_PASSIV)
_BYTS_EFTER = re.compile(r"(?:\bsom\s+)?" + _BYTS_FRAMAT + r"(?:(?!" + _BYTS_STOPP + r").)*?(?="
                         + _BYTS_STOPP + r"|\s+(?:och|med|till|mot)\s|$)")


def rad_fran_komponent(component) -> Rad:
    # Bara namnet: användningen beskriver ofta det som finns i dag ("befintliga
    # lysrörsarmaturer"), inte åtgärden, och skulle läsas som det som planeras.
    # Av samma skäl stryks det i namnet som säger vad som byts ut.
    # En rad, högst 300 tecken: mönstren läser inte över radbrytningar, och
    # "byte av" upprepat i ett mycket långt namn tar tid.
    namn = " ".join(_lower(_get(component, "name")).split())[:300]
    for monster in (_BYTS_PARENTES, _BYTS_BYTE_AV, _BYTS_FORE_PASSIV, _BYTS_EFTER):
        namn = monster.sub(" ", namn)
    return Rad(namn=namn, sort="planerad")


_SLITSKIKT = r"wear|slit|nöt|layer|skikt"


def _tjocklek_mm(text: str) -> float | None:
    """Mattans tjocklek i mm när raden anger ett enda mått, annars None.

    Ett slitskikt ("2.5 mm with 0.55 mm wear layer") räknas inte, och anger
    raden flera olika mått går tjockleken inte att peka ut: då avgör den
    ingenting, så att en godkänd matta aldrig lämnas bort för ett delmått.
    """
    vals = set()
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*mm\b", text):
        if _s(_SLITSKIKT, text[max(0, m.start() - 20):m.end() + 20]):
            continue
        try:
            vals.add(float(m.group(1).replace(",", ".")))
        except ValueError:
            pass
    return vals.pop() if len(vals) == 1 else None


def _per_ton(rad: Rad) -> float | None:
    if rad.gwp is None:
        return None
    enhet = rad.enhet.strip().lower()
    if enhet == "kg":
        return rad.gwp * 1000
    if enhet in ("t", "ton", "tonne", "tonnes"):
        return rad.gwp
    return None


def _kg_ton(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


# ---------------------------------------------------------------------------
# Radkontrollerna. Var och en svarar (utfall, not) eller None när raden inte
# berörs eller inte säger något.
# ---------------------------------------------------------------------------

_STAL_RAD = r"steel|stål|stahl|acier|acero|beam|hea\b|heb\b|ipe\b|upe\b|hollow section"
_SKROT = r"scrap|skrot|recycl|återvunn|\beaf\b|electric arc|ljusbåge|re-used|reused|post.consumer|circular"


def _rad_stal_balk(rad: Rad, l: Lage):
    if rad.sort != "epd" or not _s(_STAL_RAD, rad.text) or _s(r"rebar|reinforc|armering", rad.text):
        return None
    per_ton = _per_ton(rad)
    if per_ton is None:
        return None
    if per_ton > 900:
        return BRYTER, f"{_kg_ton(per_ton)} kg CO2e/ton (A1-A3) enligt katalogen, över gränsen 900."
    if _s(_SKROT, rad.text):
        return UPPFYLLER, f"{_kg_ton(per_ton)} kg CO2e/ton och skrotbaserat enligt namnet."
    return OKLART, (f"{_kg_ton(per_ton)} kg CO2e/ton, under 900, men att stålet är "
                    "skrotbaserat framgår inte av raden.")


def _rad_armering(rad: Rad, l: Lage):
    if rad.sort != "epd" or not _s(r"rebar|reinforcing bar|reinforcement steel|armering", rad.text):
        return None
    per_ton = _per_ton(rad)
    if per_ton is None:
        return None
    if per_ton > 500:
        return BRYTER, f"{_kg_ton(per_ton)} kg CO2e/ton (A1-A3) enligt katalogen, över gränsen 500."
    return UPPFYLLER, f"{_kg_ton(per_ton)} kg CO2e/ton enligt katalogen."


_TRYCKIMP = (r"tryckimpregn|pressure.treated|pressure impregnated|cu.impregn|\bntr\s*[/-]?\s*ab?\b|"
             r"impregnated (timber|wood)")


def _rad_tryckimp(rad: Rad, l: Lage):
    if not _s(_TRYCKIMP, rad.text) or _s(r"brand|fire", rad.text):
        return None
    # Bryter bara för de ytor riktlinjen räknar upp, och bara på komponentens
    # namn: användningstexten beskriver ofta annat runt omkring.
    if _s(r"räcke|odlingslåd|pallkrag|sittplats", l.namn):
        return BRYTER, "Tryckimpregnerat virke på en yta riktlinjen räknar upp (räcken, odlingslådor, pallkragar, sittplatser)."
    if _s(r"bänk|sandlåd|\blek", l.namn):
        return OKLART, "Tryckimpregnerat virke på en yta barn kan komma i direktkontakt med; kontrollera mot riktlinjen."
    return OKLART, ("Tryckimpregnerat virke ska undvikas i förskolor och skolor; "
                    "det får användas när det behövs, till exempel mot mark.")


_VINYL = (r"vinyl|\bpvc\b|plastmatta|plastgolv|safety flooring|safetred|\blvt\b|\bspc\b|\bwpc\b|"
          r"rigid|resilient|homogen|heterogen|starfloor|somplan|våtrumsmatta")
_SKIKTAD = r"heterogen|\blvt\b|\bspc\b|vspc|\bwpc\b|esp?c\b|rigid|click|klick|hybrid|luxury vinyl|foam.backing"


def _rad_plastmatta(rad: Rad, l: Lage):
    if rad.sort == "preserve" or not _s(_VINYL, rad.text):
        return None
    if _s(r"linoleum|gummi|rubber|textil|carpet|parkett|parquet|trä|wood|laminat(?!ed pvc)", rad.text) \
            and not _s(r"vinyl|pvc", rad.text):
        return None
    if _s(_SKIKTAD, rad.text) and not _s(r"homogen", rad.text):
        return BRYTER, "Skiktad (heterogen) plastmatta enligt namnet; kravet är homogen."
    mm = _tjocklek_mm(rad.text)
    if mm is not None and mm < 2.0:
        return BRYTER, f"{mm:g} mm tjock enligt namnet; kravet är minst 2,0 mm."
    if _s(r"homogen", rad.text):
        return OKLART, ("Homogen enligt namnet. Tjocklek och om den går att torrpolera "
                        "utan vax eller polish framgår inte.")
    if _s(r"woven|vävd|bolon", rad.text):
        return OKLART, "Vävd vinylmatta; om den räknas som homogen plastmatta framgår inte."
    return OKLART, "Om mattan är homogen och minst 2,0 mm tjock framgår inte av raden."


_GLASFIBERVAV = (r"glasfiberväv|glasfibertapet|glasväv|glass ?fib(re|er) (wall|fabric|textile|wallcover)|"
                 r"fib(er|re)glass (wall|fabric|wallcover)|glass tissue|textile glass")


def _rad_glasfibervav(rad: Rad, l: Lage):
    if _s(_GLASFIBERVAV, rad.text):
        return BRYTER, "Glasfiberväv på vägg."
    return None


def _rad_fonster(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve":
        return None
    if not _s(r"window|fönster", text) or _s(r"door|dörr|igu\b|insulating glass|isolerglas|"
                                             r"glass sheet|noise barrier|bullerskärm|sill|bänk|bleck", text):
        return None
    tra_ = _s(r"wood|trä|timber|pine|furu", text)
    alu = _s(r"alu", text)
    if _s(r"\bpvc|plast|vinyl|composite|komposit|fib(er|re) ?glass|glass ?fib(er|re)|glasfiber", text):
        return BRYTER, "Karm av plast eller komposit enligt namnet; kravet är trä med aluminiumklädd utsida."
    if tra_ and alu:
        return UPPFYLLER, "Trä med aluminium enligt namnet."
    if alu and _s(r"aluminium (window|frame|system)|aluminum (window|frame|system)|alumin\w* profile", text):
        return BRYTER, "Aluminiumkarm enligt namnet; kravet är trä med aluminiumklädd utsida."
    if tra_:
        return OKLART, "Trä enligt namnet; om utsidan är aluminiumklädd framgår inte."
    return OKLART, "Karmens material framgår inte av raden."


_HPL = r"high.pressure laminate|\bhpl\b|högtryckslaminat"


def _rad_luckor(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve":
        return None
    if not _s(r"front|door|dörr|lucka|luckor|lådfront|kökslucka", text) or _s(r"mirror|spegel", text):
        return None
    if _s(_HPL, text):
        return UPPFYLLER, "Högtryckslaminat enligt namnet."
    if _s(r"paint|målad|malet|lacquer|lack|veneer|faner|finer|solid wood|solid oak|massiv|melamin|"
          r"foil|folie|pet\b", text):
        return BRYTER, "Fronten är målad, lackad, fanerad, folierad, av massivt trä eller melamin enligt namnet; kravet är högtryckslaminat."
    if _s(r"laminat", text):
        return OKLART, "Laminat enligt namnet; om det är högtryckslaminat framgår inte."
    return OKLART, "Frontens material framgår inte av raden."


def _rad_innerdorr(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve" or not _s(r"door|dörr", text):
        return None
    if _s(r"steel|stål|shower|dusch|glass door|glasdörr|fire|brand|exterior|ytter|garage", text):
        return None
    if _s(r"laminat", text):
        if _s(r"solid|massiv", text):
            return UPPFYLLER, "Laminatbeklädd massivdörr enligt namnet."
        return OKLART, "Laminatbeklädd; om dörren är massiv framgår inte."
    if _s(r"untreated|obehandlad|painted|målad|varnished|lackad|veneer|faner", text):
        return BRYTER, "Dörren är obehandlad, målad, lackad eller fanerad enligt namnet; kravet är laminatbeklädd massivdörr."
    return OKLART, "Ytskiktet framgår inte av raden."


def _rad_wc(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve" or not _s(r"toilet|\bwc\b|klosett|toalett|cistern|water closet", text):
        return None
    if _s(r"concealed|inbyggd|inbyggnad|in-wall|duofix|built-in cistern|dold cistern", text):
        return BRYTER, "Inbyggd cistern enligt namnet; en vägghängd WC ska ha utanpåliggande cistern."
    if not _s(r"wall.hung|wall.mounted|vägghängd|väggmonterad", text):
        return None
    if _s(r"exposed|utanpåliggande|surface.mounted", text):
        return UPPFYLLER, "Vägghängd med utanpåliggande cistern enligt namnet."
    return OKLART, "Vägghängd; om cisternen är utanpåliggande framgår inte."


# Tillverkare med svensk försäljnings- och serviceorganisation som inte bär
# ett nordiskt bolagsnamn i katalogen. Kort med flit: listan är en uppgift om
# bolaget, inte en bedömning av produkten.
_SVENSK_ORGANISATION = ("geberit", "grohe", "hansgrohe", "villeroy", "gustavsberg", "oras",
                        "danfoss", "uponor", "wavin", "purmo", "duravit", "ifö", "ifo sanitär")


def _rad_fabrikat(rad: Rad, l: Lage):
    if rad.sort != "epd" or not rad.agare:
        return None
    from aida.data.nordic_supply import nordic_supplier
    if nordic_supplier({"owner": rad.agare}):
        return None
    if any(k in rad.agare.lower() for k in _SVENSK_ORGANISATION):
        return None
    return OKLART, (f"Tillverkaren ({rad.agare.strip()}) har ingen känd försäljnings- eller "
                    "serviceorganisation i Sverige enligt Aidas lista; kontrollera reservdelar och service.")


def _rad_skoldusch(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve" or not _s(r"shower|dusch|mixer|blandare|thermostat|termostat", text):
        return None
    if _s(r"electronic|elektronisk|sensor|push.button|tryckknapp|self.closing|självstängande|touchless|beröringsfri", text):
        return UPPFYLLER, "Elektroniskt styrd eller tryckknapp enligt namnet."
    if _s(r"thermostat|termostat|mixer|blandare|hand shower|handdusch|shower set|duschset", text):
        return BRYTER, "Blandare eller handdusch med reglage; kravet är elektroniskt styrd dusch med bara tryckknapp eller rörelsevakt och duschhuvud synliga."
    return None


def _rad_innertak(rad: Rad, l: Lage):
    text = _lower(rad.text, rad.underkategori)
    if rad.sort == "preserve":
        return None
    if _s(r"bärverk|grid|suspension|t-profil|t24|t15", text):
        return BRYTER, "Bärverk för nedpendlat undertak; kravet är fast innertak."
    if _s(r"plasterboard|gips", text):
        return UPPFYLLER, "Gipsskiva, går att bygga som fast innertak."
    if _s(r"akustikplatt|ceiling tile|ceiling panel|baffel|baffle|undertak", text):
        return OKLART, "Undertaksplatta; i ett nedpendlat undertak bryter den kravet på fast innertak."
    return None


def _rad_flytande_keramik(rad: Rad, l: Lage):
    if _s(r"ceramic|keramik|klinker|porcelain|tile|kakel|plattor", rad.text) and not _s(r"vinyl|lvt|carpet", rad.text):
        return BRYTER, "Keramiska plattor på flytande golv."
    return None


def _rad_takpapp(rad: Rad, l: Lage):
    if not _s(r"bitumen|papp|roofing felt|membrane", rad.text):
        return None
    if _s(r"self.adhe|självhäft|torch|svets", rad.text):
        return OKLART, "Självhäftande eller svetsad enligt namnet; kravet är mekaniskt fastsatt papp."
    return OKLART, "Om pappen fästs mekaniskt och är anpassad för nordiskt klimat framgår inte."


def _rad_stupror(rad: Rad, l: Lage):
    text = rad.text
    if not _s(r"gutter|downpipe|stuprör|hängränn|ränn", text):
        return None
    if _s(r"\bpvc|plast|plastic|alumin|copper|koppar|zinc|zink|rostfri|stainless", text) and not _s(
            r"galvan|förzink", text):
        return BRYTER, "Annat material än belagd förzinkad plåt enligt namnet."
    if _s(r"galvan|förzink", text) and _s(r"coat|belagd|lack|paint", text):
        return UPPFYLLER, "Belagd förzinkad plåt enligt namnet."
    return OKLART, "Om rännor och stuprör är av belagd förzinkad plåt framgår inte."


def _rad_led(rad: Rad, l: Lage):
    text = rad.text
    if rad.sort == "preserve":
        return None
    if _s(r"\bled", text):
        return UPPFYLLER, "LED enligt namnet."
    if _s(r"lysrör|fluorescent|\bt5\b|\bt8\b|halogen|metal halide|metallhalogen|kompaktlysrör|\bcfl\b|glödlamp", text):
        return BRYTER, "Ljuskällan är inte LED enligt namnet."
    return None


def _rad_dali(rad: Rad, l: Lage):
    if _s(r"\bdali\b|adresserbar|addressable", rad.text):
        return OKLART, "Adresserbar armatur (DALI); ska undvikas om inte en funktion kräver den."
    return None


def _rad_luftdon(rad: Rad, l: Lage):
    text = rad.text
    if not _s(r"diffuser|don\b|grille|valve|ventil|terminal", text):
        return None
    if _s(r"textil|textile|fabric", text):
        return OKLART, "Textildon får användas efter samråd med kommunen."
    if _s(r"plast|plastic|polypropylen|\bpp\b|\babs\b", text):
        return BRYTER, "Don av plast enligt namnet; kravet är metall, fabrikslackerat."
    return None


def _rad_kolfilter(rad: Rad, l: Lage):
    if _s(r"kolfilter|recirkul|recirculat|charcoal|carbon filter", rad.text):
        return OKLART, "Kolfilterfläkt; används bara i undantagsfall och då med allmänventilation."
    return None


def _rad_atervinnare(rad: Rad, l: Lage):
    if _s(r"roterande|rotary|rotor", rad.text):
        return UPPFYLLER, "Roterande återvinnare enligt namnet."
    if _s(r"motström|counter.?flow|plattvärmeväxlare|plate heat|korsström|cross.?flow", rad.text):
        return OKLART, "Plattvärmeväxlare; roterande ska väljas i första hand om inte ozon eller UV finns i systemet."
    return None


def _rad_golvvarme(rad: Rad, l: Lage):
    if _s(r"luftburen|air.based|air heated", rad.text):
        return BRYTER, "Luftburen golvvärme."
    return None


def _rad_vatrumsvagg(rad: Rad, l: Lage):
    """Daniels fråga 2026-12-17: räcker målade väggar och en duschkabin?

    Riktlinjerna kräver inget tätskikt på väggen och nämner inte duschkabiner;
    det enda de säger om tätskikt i våtrum är golvets uppdragning. Därför
    oklart, med det som faktiskt står, och aldrig bryter. Bara för väggar:
    golvets tätskikt är det kravet handlar om, och en lagad golvmatta är
    ingen ny fråga om det."""
    if golv(l) or not vagg(l):
        return None
    if not _s(r"måla|målning|paint|spackl|färg|duschkabin|shower (cabin|enclosure)", rad.text):
        return None
    return OKLART, ("Riktlinjerna kräver bara att golvets tätskikt dras upp minst 100 mm på väggarna. "
                    "De nämner inte tätskikt på vägg eller duschkabin, så om målade väggar räcker "
                    "där det duschas får avgöras med beställaren.")


def _rad_troskel(rad: Rad, l: Lage):
    if _s(r"tröskel|threshold", rad.text) and not _s(r"tröskelfri|threshold.free|utan tröskel", rad.text):
        return OKLART, "Har tröskel; kommunen sätter inga trösklar på handikapp-wc."
    return None


# ---------------------------------------------------------------------------
# Kraven
# ---------------------------------------------------------------------------

Galler = Callable[[Lage], tuple[str, str]]


@dataclass(frozen=True)
class Krav:
    id: str
    sektion: str
    citat: tuple[str, ...]
    amne: str
    sort: str
    galler: Galler
    rad: Callable[[Rad, Lage], tuple[str, str] | None] | None = None
    # Vad som ska kontrolleras när raden inte kan säga det. Tomt för krav som
    # bara gäller utförandet.
    kontroll: str = ""

    @property
    def kalla(self) -> str:
        return knowledge.label(self.sektion)


def _om(villkor: Callable[[Lage], bool], not_: str = "") -> Galler:
    return lambda l: (JA, not_) if villkor(l) else (NEJ, "")


def _alltid(not_: str = "") -> Galler:
    return lambda l: (JA, not_)


def _galler_stal(l: Lage):
    if armering(l) or not stal(l):
        return NEJ, ""
    if balk(l):
        return JA, ""
    return OKLART, "Kravet gäller konstruktionsstål av typen balk; om komponenten räknas dit framgår inte."


def _galler_betong_platsgjuten(l: Lage):
    if not betong(l):
        return NEJ, ""
    if _s(r"prefab|element|håldäck|plattbärlag", l.namn):
        return NEJ, ""
    if _s(r"platsgjut", l.namn) and _s(r"grund|platta|bjälklag|vägg", l.namn):
        return JA, ""
    return OKLART, "Gäller platsgjuten betong i grund, mellanbjälklag och väggar."


def _galler_betong_prefab(l: Lage):
    if not betong(l):
        return NEJ, ""
    if _s(r"prefab|element|håldäck|plattbärlag", l.namn):
        return JA, ""
    if _s(r"platsgjut", l.namn):
        return NEJ, ""
    return OKLART, "Gäller prefabricerade betongelement."


def _galler_tryckimp(l: Lage):
    if not (tra(l) or _s(r"räcke|odlingslåd|pallkrage|sittplats|bänk|sandlåd|lek|staket|altan|trall|plank", l.namn)):
        return NEJ, ""
    if skola(l) or forskola(l):
        return JA, ""
    return NEJ, ""


def _galler_plattan(l: Lage):
    """Platta på mark utan fuktspärr: bara när ett fuktkänsligt golv läggs i
    en befintlig byggnad. Om golvet ligger på platta framgår sällan."""
    if not golv(l) or nybygge(l):
        return NEJ, ""
    if not _s(r"plastmatta|plastgolv|vinyl|linoleum|parkett|trägolv|matta|laminat|kork", l.text):
        return NEJ, ""
    if _s(r"platta på mark|källare|källargolv", l.text + " " + l.projekt):
        return JA, ""
    return OKLART, "Gäller om golvet ligger på en betongplatta på mark utan fuktspärr; det framgår inte av projektet."


def _galler_limmad_matta(l: Lage):
    if not golv(l) or nybygge(l):
        return NEJ, ""
    if not _s(r"plastmatta|plastgolv|vinyl|linoleum|matta|textil", l.text):
        return NEJ, ""
    if _s(r"platta på mark|källare|källargolv", l.text + " " + l.projekt):
        return JA, ""
    return OKLART, "Gäller befintligt källargolv eller platta på mark utan fuktspärr; det framgår inte av projektet."


def _galler_fonster(l: Lage):
    if not fonster(l):
        return NEJ, ""
    if _s(r"storkök|badhus|simhall|produktionskök", l.text + " " + l.projekt):
        return NEJ, ""
    if vatrum(l):
        return OKLART, "Undantaget gäller rum utsatta för fukt, som storkök och badhus."
    return JA, ""


def _galler_lattvagg(l: Lage):
    if not (l.kategori == "innervägg" or vagg(l)):
        return NEJ, ""
    if not _s(r"gips|skiva|lättvägg|regelvägg|mellanvägg", l.namn):
        return NEJ, ""
    if vatrum(l):
        return NEJ, ""
    return JA, ""


def _galler_tatskikt(l: Lage):
    if not vatrum(l):
        return NEJ, ""
    if golv(l) or (vagg(l) and not _s(r"tak", l.namn)) or _s(r"tätskikt|duschkabin|duschvägg", l.namn):
        if vagg(l) and not golv(l):
            return JA, ("Riktlinjerna säger inget om tätskikt på väggar eller om duschkabiner; "
                        "det de kräver är golvets uppdragning.")
        return JA, ""
    return NEJ, ""


def _galler_flytande(l: Lage):
    return (JA, "") if golv(l) and _s(r"flytande", l.text) else (NEJ, "")


def _galler_innertak(l: Lage):
    if not innertak(l):
        return NEJ, ""
    if not (vatrum(l) or _s(r"\bwc\b|\brwc\b|dusch", l.text)):
        return NEJ, ""
    if (skola(l) and not forskola(l)) or idrott(l) or (skola(l) and forskola(l)):
        return JA, ""
    return NEJ, ""


def _galler_glasfiber(l: Lage):
    if vagg(l) or _s(r"väv|tapet|ytskikt vägg|väggytskikt", l.namn):
        return JA, ""
    return NEJ, ""


def _galler_luckor(l: Lage):
    return (JA, "") if kokinredning(l) else (NEJ, "")


def _galler_innerdorr(l: Lage):
    if not innerdorr(l):
        return NEJ, ""
    if storkok(l):
        return OKLART, "Gäller innerdörrar av trä; i storkök kan andra krav gälla."
    return JA, ""


def _galler_fabrikat_vs(l: Lage):
    if l.kategori in ("sanitet", "vvs", "radiator", "kylanläggning") or wc(l) or blandare(l) \
            or tvattstall(l) or dusch(l) or golvbrunn(l) or radiator(l):
        return JA, ""
    return NEJ, ""


def _galler_6_liter(l: Lage):
    if not wc(l) or nybygge(l):
        return NEJ, ""
    if _s(r"stambyte|nya stammar|byte av stammar", l.projekt + " " + l.text):
        return NEJ, ""
    return JA, "Gäller vid befintliga eller äldre avloppsstammar."


def _galler_ej_limmad(l: Lage):
    if not wc(l):
        return NEJ, ""
    if har_plastgolv(l):
        return JA, ""
    return NEJ, ""


def _galler_radiator_vandal(l: Lage):
    if not radiator(l):
        return NEJ, ""
    if skola(l) or idrott(l) or _s(r"trapphus|gruppboende|särskilt boende|särskilda boende", l.projekt + " " + l.text):
        return JA, "Gäller inte lokaler där bara lärare och personal vistas."
    return NEJ, ""


def _galler_skoldusch(l: Lage):
    if not (dusch(l) or (blandare(l) and _s(r"dusch", l.namn))):
        return NEJ, ""
    if skola(l) or idrott(l):
        return JA, ""
    if _s(r"bostad|lägenhet|villa|radhus|bostäder|boende", l.projekt):
        return NEJ, ""
    return OKLART, ("Gäller skolor, idrottshallar och andra utsatta platser; om duscharna här "
                    "räknas dit får avgöras med beställaren.")


def _galler_beroringsfri(l: Lage):
    if not (blandare(l) and _s(r"tvättställ|handfat|\bwc\b|toalett", l.text)) and not tvattstall(l):
        return NEJ, ""
    if skola(l) and not forskola(l):
        return JA, "Gäller elevtoaletter, efter samråd med beställaren."
    return NEJ, ""


def _galler_38(l: Lage):
    if not (blandare(l) or dusch(l)):
        return NEJ, ""
    if forskola(l) or _s(r"\blss\b|demens", l.projekt):
        return JA, ""
    return NEJ, ""


def _galler_koldmedier(l: Lage):
    return (JA, "") if kyla(l) or varmepump(l) else (NEJ, "")


def _galler_komfortkyla(l: Lage):
    return (JA, "") if kyla(l) and not storkok(l) else (NEJ, "")


def _galler_rwc(l: Lage):
    if not rwc(l):
        return NEJ, ""
    if vatrum(l) and (golv(l) or vagg(l) or innerdorr(l) or _s(r"tätskikt|duschkabin|dörr", l.namn)):
        return JA, ""
    return NEJ, ""


def _galler_selektiv(l: Lage):
    return (NEJ, "") if nybygge(l) else (JA, "")


def _galler_skola_kemikalier(l: Lage):
    return (JA, "") if skola(l) or forskola(l) else (NEJ, "")


def _galler_u_varde(l: Lage):
    if fonster(l) or _s(r"ytterdörr|entrédörr|isolering|tilläggsisoler|yttervägg|fasad|yttertak|vindsbjälklag", l.namn) \
            or l.kategori in ("isolering", "yttervägg", "fasadskikt"):
        return JA, ""
    return NEJ, ""


def _galler_snorasskydd_skola(l: Lage):
    return (JA, "") if tak(l) and (skola(l) or forskola(l)) else (NEJ, "")


def _galler_takpapp(l: Lage):
    if not tak(l):
        return NEJ, ""
    if _s(r"papp|bitumen", l.namn):
        return JA, ""
    return OKLART, "Gäller om taket läggs med papp."


def _galler_takomlaggning(l: Lage):
    return (JA, "") if tak(l) and not nybygge(l) else (NEJ, "")


def _galler_el(l: Lage):
    return (JA, "") if belysning(l) or el(l) else (NEJ, "")


def _galler_narvaro(l: Lage):
    if not belysning(l) or _s(r"teknikrum|elrum|fläktrum|undercentral|ställverk", l.text):
        return NEJ, ""
    return JA, ""


def _galler_el_uttag_skola(l: Lage):
    return (JA, "") if eluttag(l) and (skola(l) or forskola(l) or idrott(l)) else (NEJ, "")


def _galler_massagolv(l: Lage):
    return (JA, "") if golv(l) and massagolv(l) else (NEJ, "")


def _galler_vent_fabrikat(l: Lage):
    return (JA, "") if l.kategori == "ventilation" or vent_aggregat(l) or luftdon(l) or flakt(l) else (NEJ, "")


def _galler_hiss(l: Lage):
    return (JA, "") if hiss(l) and not nybygge(l) else (NEJ, "")


KRAV: tuple[Krav, ...] = (
    # --- Energi, miljö och material ---------------------------------------
    Krav("stal-balk", "energi-miljo-och-material/stal",
         ("Konstruktionsstål av typen balk ska vara skrotbaserad. Klimatpåverkan får som mest vara 900 kg CO₂e/ton (A1-A3).",),
         "Stålbalk: skrotbaserad, högst 900 kg CO2e/ton", MATERIAL, _galler_stal, _rad_stal_balk,
         "Att stålet är skrotbaserat står sällan i katalogen; kontrollera leverantörens EPD."),
    Krav("armering", "energi-miljo-och-material/armering",
         ("Klimatpåverkan för armering får som mest vara 500 kg CO₂e /ton (A1-A3).",),
         "Armering: högst 500 kg CO2e/ton", MATERIAL, _om(armering), _rad_armering,
         "Kontrollera leverantörens EPD."),
    Krav("betong-platsgjuten", "energi-miljo-och-material/betong",
         ("Platsgjutna betongkonstruktioner för betonggrund, mellanbjälklag och väggar ska som lägst utföras enligt klimatförbättrad betong nivå 4.",
          "Betongnivåerna ovan är enligt Svensk Betongs Vägledning klimatförbättrad betong (utgåva 2)."),
         "Platsgjuten betong: minst klimatförbättrad nivå 4", MATERIAL, _galler_betong_platsgjuten, None,
         "Katalogen säger inte vilken nivå betongen har; kontrollera leverantörens deklaration."),
    Krav("betong-prefab", "energi-miljo-och-material/betong",
         ("Prefabricerade betongelement ska som lägst utföras enligt klimatförbättrad betong nivå 3.",
          "Betongnivåerna ovan är enligt Svensk Betongs Vägledning klimatförbättrad betong (utgåva 2)."),
         "Prefabricerad betong: minst klimatförbättrad nivå 3", MATERIAL, _galler_betong_prefab, None,
         "Katalogen säger inte vilken nivå betongen har; kontrollera leverantörens deklaration."),
    Krav("tra-bvb", "energi-miljo-och-material/tra",
         ("Träråvaror ska uppfylla nivån ”Rekommenderas” i Byggvarubedömningen.",),
         "Trä: nivån Rekommenderas i Byggvarubedömningen", MATERIAL, _om(tra), None,
         "Kontrollera produkten i Byggvarubedömningen."),
    Krav("tryckimpregnerat", "energi-miljo-och-material/tra",
         ("Tryckimpregnerat lösvirke ska undvikas i förskolor och skolor. Tryckimpregnerat lösvirke får inte förekomma på ytor där barn kommer i direktkontakt med materialet, såsom räcken, odlingslådor, pallkragar eller sittplatser etcetera. Användning får dock ske när det är nödvändigt ur hållbarhets- eller säkerhetsperspektiv, exempelvis i konstruktioner med direkt markkontakt.",),
         "Tryckimpregnerat virke i skola och förskola", MATERIAL, _galler_tryckimp, _rad_tryckimp),
    Krav("u-varden", "energi-miljo-och-material/energianvandning",
         ("Vid ombyggnationer/utbyten av mindre byggnadsdelar/komponenter (exempelvis golv, väggar, dörrar) där energianvändning inte beräknas för byggnaden, ska val av U-värden för utförande och produkter harmonisera med betygsnivå SILVER.",),
         "U-värden enligt Miljöbyggnad SILVER", MATERIAL, _galler_u_varde, None,
         "U-värdet står inte i katalogen; kontrollera produktbladet."),
    Krav("solceller", "energi-miljo-och-material/solel",
         ("Inför omläggning av befintliga tak ska en installation av en eventuell solcellsanläggning utvärderas.",),
         "Solceller utvärderas inför omläggning av tak", UTFORANDE, _galler_takomlaggning),
    Krav("vitvaror", "energi-miljo-och-material/vitvaror",
         ("Vid val av vitvaror ska god energiklass eftersträvas.",),
         "Vitvaror: god energiklass", MATERIAL, _om(vitvara), None,
         "Energiklassen står inte i katalogen."),

    # --- Bygg -------------------------------------------------------------
    Krav("plattan-fuktsparr", "bygg/grundkonstruktioner/platta-pa-mark",
         ("Befintliga byggnader grundlagda med betongplatta på mark som saknar underliggande fuktspärr får inte beläggas med plastmatta eller annan fuktkänslig golvbeläggning utan att särskilda åtgärder vidtas.",),
         "Fuktkänsligt golv på platta på mark utan fuktspärr", UTFORANDE, _galler_plattan),
    Krav("limmad-matta", "bygg/invandiga-ytskikt/ytskikt-pa-golv/limmade-mattor",
         ("Limmad matta direkt mot befintligt källargolv och befintlig platta på mark som saknar fuktspärr eller värmeisolering mot markfukt får inte förekomma.",),
         "Limmad matta på källargolv eller platta utan fuktspärr", UTFORANDE, _galler_limmad_matta),
    Krav("plastmatta", "bygg/invandiga-ytskikt/ytskikt-pa-golv/plastmattor",
         ("Plastmatta ska vara homogen och minst 2,0 mm tjock, och ha ett ytskikt och fyllmedel så att torrpolering utan vax eller polish är möjlig.",),
         "Plastmatta: homogen, minst 2,0 mm, torrpolerbar", MATERIAL, _om(golv), _rad_plastmatta,
         "Torrpolering utan vax eller polish står inte i katalogen; kontrollera produktbladet."),
    Krav("tatskikt-golv", "bygg/inre-rumsbildande-delar/golv/kok-vatrum-wc",
         ("Tätskikt på golv ska dras upp minst 100 mm på anslutande väggar.",),
         "Tätskikt på golv dras upp minst 100 mm på väggarna", UTFORANDE, _galler_tatskikt, _rad_vatrumsvagg),
    Krav("rwc-sakert-vatten", "sakerhet/forsakringskrav/handikapp-wc",
         ("Krav är enligt Säkert vatten. Kommunen följer branschstandard och sätter inga trösklar på handikapp wc.",),
         "Handikapp-wc: Säker Vatten och inga trösklar", UTFORANDE, _galler_rwc, _rad_troskel),
    Krav("duschblandare-yttervagg", "bygg/inre-rumsbildande-delar/vaggar/vaggar-i-vatutrymmen",
         ("Placering av duschblandare i yttervägg får inte förekomma.",),
         "Duschblandare inte i yttervägg", UTFORANDE, _om(lambda l: dusch(l) or (blandare(l) and _s(r"dusch", l.namn)))),
    Krav("flytande-golv", "bygg/inre-rumsbildande-delar/golv/flytande-golv",
         ("Flytande golv får inte beläggas med keramiska plattor.",),
         "Flytande golv: inga keramiska plattor", MATERIAL, _galler_flytande, _rad_flytande_keramik),
    Krav("lattvagg", "bygg/inre-rumsbildande-delar/vaggar/innervaggar-galler-aven-insida-yttervagg",
         ("Material på lättväggar i torra utrymmen ska bestå av 2*13 mm skivor på var sida vägg, varav den yttersta av gips.",),
         "Lättvägg i torrt utrymme: 2×13 mm skivor per sida, yttersta gips", UTFORANDE, _galler_lattvagg),
    Krav("innertak-vatrum", "bygg/inre-rumsbildande-delar/innertak",
         ("I skolor årskurs F-9 samt gymnasium och idrottsanläggningar ska innertak i duschutrymmen, WC och RWC utföras som fasta innertak.",),
         "Fast innertak i dusch, WC och RWC (skola, idrott)", MATERIAL, _galler_innertak, _rad_innertak),
    Krav("glasfibervav", "bygg/invandiga-ytskikt/malning/vav",
         ("Glasfiberväv på väggar ska inte användas.",),
         "Ingen glasfiberväv på väggar", MATERIAL, _galler_glasfiber, _rad_glasfibervav),
    Krav("massagolv", "bygg/invandiga-ytskikt/ytskikt-pa-golv/massagolv",
         ("Massagolv ska vara av tjockfilmstyp, minst 4 mm tjockt.",),
         "Massagolv: tjockfilm, minst 4 mm", MATERIAL, _galler_massagolv, None,
         "Tjockleken står sällan i katalogen."),
    Krav("fonster-material", "bygg/yttervagg/fonster",
         ("Fönster ska bestå av trä med aluminiumklädd utsida, gäller dock ej rum utsatta för fukt, exempelvis storkök och badhus.",),
         "Fönster: trä med aluminiumklädd utsida", MATERIAL, _galler_fonster, _rad_fonster),
    Krav("fonster-oppningsbart", "bygg/yttervagg/fonster",
         ("Minst ett fönster per rum ska vara öppningsbart. Från våning två och uppåt ska det öppningsbara fönstret vara inåtgående.",
          "Alla öppningsbara fönster ska förses med barnsäkra vädringsbeslag."),
         "Fönster: ett öppningsbart per rum, barnsäkra vädringsbeslag", UTFORANDE, _om(fonster)),
    Krav("takpapp", "bygg/yttertak",
         ("Vid takbeläggning med papp ska produkten vara mekaniskt fastsatt och vara anpassad för nordiskt klimat.",),
         "Takpapp: mekaniskt fastsatt, för nordiskt klimat", MATERIAL, _galler_takpapp, _rad_takpapp),
    Krav("sedumtak", "bygg/yttertak",
         ("Möjligheten att använda sedumtak ska utredas tillsammans med beställaren.",),
         "Sedumtak utreds", UTFORANDE, _om(tak)),
    Krav("stupror", "bygg/yttertak/takavvattning",
         ("Stuprör och hängrännor ska utföras i belagd förzinkad plåt.",),
         "Stuprör och hängrännor: belagd förzinkad plåt", MATERIAL, _om(stupror), _rad_stupror),
    Krav("snorasskydd", "bygg/yttertak/snorasskydd",
         ("Snörasskydd ska utföras i varmförzinkat stål och generellt monteras över entréer och gångstråk.",),
         "Snörasskydd: varmförzinkat stål", MATERIAL, _om(snorasskydd)),
    Krav("snorasskydd-skola", "bygg/yttertak/snorasskydd",
         ("I skolor och förskolor ska snörasskydd monteras på alla sidor på samtliga tak.",),
         "Snörasskydd på alla sidor (skola, förskola)", UTFORANDE, _galler_snorasskydd_skola),
    Krav("massivtra", "bygg/stomme/trastomme",
         ("Möjligheten att använda massivträ och träkonstruktion ska utredas tillsammans med beställaren.",),
         "Massivträ och träkonstruktion utreds", UTFORANDE, _om(stomme)),
    Krav("luckor-hpl", "bygg/rumskompletteringar/inredning/fast-inredning",
         ("Luckor och lådfronter ska vara av högtryckslaminat.",),
         "Luckor och lådfronter: högtryckslaminat", MATERIAL, _galler_luckor, _rad_luckor),
    Krav("stankskydd", "bygg/rumskompletteringar/inredning/fast-inredning",
         ("Där ho/tvättställ förekommer ska dessa ha stänkskydd på bakomvarande och eventuella anslutande väggar.",),
         "Stänkskydd bakom ho och tvättställ", UTFORANDE, _om(tvattstall)),
    Krav("innerdorr-bredd", "bygg/rumskompletteringar/innerdorrar",
         ("Innerdörrar ska minst ha bredden M10. Undantag är dörrar till WC där M9 kan godtas.",),
         "Innerdörrar: minst M10 (WC M9)", UTFORANDE, _om(innerdorr)),
    Krav("innerdorr-laminat", "bygg/rumskompletteringar/innerdorrar/innerdorrar-av-tra",
         ("Innerdörrar utförs som laminatbeklädda massivdörrar med massiva kantlister av trä eller av plast.",),
         "Innerdörrar: laminatbeklädda massivdörrar", MATERIAL, _galler_innerdorr, _rad_innerdorr),

    # --- VS och kyla ------------------------------------------------------
    Krav("vs-fabrikat", "vs-och-kyla/allmanna-krav/fabrikatval",
         ("Om inte annat anges ska produkter vara av fabrikat som är vanligt förekommande i Sverige med lätt tillgängliga reservdelar samt service- /försäljningsorganisation i Sverige.",),
         "VS: fabrikat med reservdelar och service i Sverige", MATERIAL, _galler_fabrikat_vs, _rad_fabrikat),
    Krav("vattensnal", "vs-och-kyla/tappvattensystem/systemutformning",
         ("Vattensnål tappvattenutrustning ska användas för exempelvis handfat, duschar och pentryn.",),
         "Vattensnål tappvattenutrustning", MATERIAL, _om(lambda l: blandare(l) or dusch(l) or tvattstall(l)), None,
         "Flödet står sällan i katalogen; kontrollera produktbladet."),
    Krav("blyfritt", "vs-och-kyla/tappvattensystem/systemutformning",
         ("Installationer av tappvattensystem ska vara av blyfritt material.",),
         "Tappvatten: blyfritt material", MATERIAL, _om(tappvatten), None,
         "Kontrollera produktbladet."),
    Krav("golvbrunn-luktstopp", "vs-och-kyla/brunnar-och-rannor",
         ("Golvbrunnar som inte nyttjas veckovis ska utföras med luktstopp.",),
         "Golvbrunn: luktstopp om den inte används varje vecka", MATERIAL, _om(golvbrunn)),
    Krav("golvbrunn-tappstalle", "vs-och-kyla/brunnar-och-rannor",
         ("I rum med golvbrunn ska tappställe finnas.",),
         "Tappställe i rum med golvbrunn", UTFORANDE, _om(golvbrunn)),
    Krav("wc-6-liter", "vs-och-kyla/avluftare-och-smutsavskiljare/klosetter",
         ("Vid befintliga/äldre avloppsstammar ska spolning från WC-stol vara minst 6 liter per spolning.",),
         "WC vid äldre stammar: minst 6 liter per spolning", MATERIAL, _galler_6_liter, None,
         "Spolvolymen står sällan i katalogen."),
    Krav("wc-vattenlas", "vs-och-kyla/avluftare-och-smutsavskiljare/klosetter",
         ("Vattenklosett utförs med dolt vattenlås.",),
         "WC: dolt vattenlås", MATERIAL, _om(wc)),
    Krav("wc-cistern", "vs-och-kyla/avluftare-och-smutsavskiljare/klosetter",
         ("Om vägghängd modell används ska modellen vara av utanpåliggande cistern.",),
         "Vägghängd WC: utanpåliggande cistern", MATERIAL, _om(wc), _rad_wc),
    Krav("wc-ej-limmad", "vs-och-kyla/avluftare-och-smutsavskiljare/klosetter",
         ("Ej limmade klosetter på plastmatta.",),
         "WC limmas inte på plastmatta", UTFORANDE, _galler_ej_limmad),
    Krav("radiator-vandal", "vs-och-kyla/avluftare-och-smutsavskiljare/radiatorer",
         ("I skolor, idrottshallar, trapphus, gruppboenden/särskilda boenden och liknande lokaler ska radiatorer vara försedda med vandalsäker termostat och förstärkt upphängning. Gäller dock inte lokaler där endast lärare och personal vistas.",),
         "Radiatorer: vandalsäker termostat och förstärkt upphängning", MATERIAL, _galler_radiator_vandal),
    Krav("radiator-storkok", "vs-och-kyla/avluftare-och-smutsavskiljare/radiatorer",
         ("Radiatorer i storkök ska vara av hygien typ.",),
         "Radiatorer i storkök: hygientyp", MATERIAL, _om(lambda l: radiator(l) and storkok(l))),
    Krav("beroringsfria-blandare", "vs-och-kyla/avluftare-och-smutsavskiljare/tvattstall-och-tvattrannor",
         ("I elevtoaletter monteras beröringsfria blandare efter samråd med beställare.",),
         "Elevtoaletter: beröringsfria blandare", MATERIAL, _galler_beroringsfri),
    Krav("dusch-elektronisk", "vs-och-kyla/avluftare-och-smutsavskiljare/blandare-och-tappventiler",
         ("I skolor och idrottshallar eller andra utsatta platser ska duscharna vara elektroniskt styrda med förblandat vatten och endast tryckknapp eller rörelsevakt och duschhuvud synliga.",),
         "Duschar i skola, idrott och utsatta platser: elektroniskt styrda", MATERIAL, _galler_skoldusch, _rad_skoldusch),
    Krav("blandare-38", "vs-och-kyla/avluftare-och-smutsavskiljare/injustering",
         ("Tappvattensystem i utrymmen för förskolor, LSS, demensboende etcetera ska blandare temperaturbegränsas till 38°C.",),
         "Blandare i förskola, LSS och demensboende: högst 38 °C", MATERIAL, _galler_38),
    Krav("golvvarme", "vs-och-kyla/varmesystem/golvvarme",
         ("Luftburen golvvärme ska inte användas.",),
         "Ingen luftburen golvvärme", MATERIAL, _om(golvvarme), _rad_golvvarme),
    Krav("koldmedier", "vs-och-kyla/kylsystem/systemutformning/koldmedier",
         ("Köldmedier ska ha lägsta möjliga miljöpåverkan. Om kylmaskiner måste användas ska i första hand naturliga köldmedium användas.",),
         "Köldmedier: i första hand naturliga", MATERIAL, _galler_koldmedier, None,
         "Köldmediet står sällan i katalogen."),

    # --- Ventilation ------------------------------------------------------
    Krav("komfortkyla", "ventilation/systemutformning-luftbehandlingssystem/allmanventilationssystem/kyla",
         ("Normalt ingen komfortkyla i Karlstads kommuns lokaler.", "Behov av eventuell kyla tas i samråd med beställaren."),
         "Normalt ingen komfortkyla", UTFORANDE, _galler_komfortkyla),
    Krav("vent-fabrikat", "ventilation/allmanna-krav/fabrikatval",
         ("Om inte annat anges ska sakvaror, don och apparater vara av fabrikat vanligt förekommande i Sverige med lätt tillgängliga reservdelar samt service och försäljningsorganisation i Sverige.",),
         "Ventilation: fabrikat med reservdelar och service i Sverige", MATERIAL, _galler_vent_fabrikat, _rad_fabrikat),
    Krav("atervinnare", "ventilation/luftbehandlings-aggregat/atervinning",
         ("Roterande återvinnare ska väljas i första hand, då inte ozon eller UV ljus är installerat i systemet.",),
         "Aggregat: roterande återvinnare i första hand", MATERIAL, _om(vent_aggregat), _rad_atervinnare),
    Krav("eurovent", "ventilation/luftbehandlings-aggregat/eurovent-certifierade",
         ("Luftbehandlingsaggregat ska vara Eurovent-certifierade.",),
         "Aggregat: Eurovent-certifierat", MATERIAL, _om(vent_aggregat), None,
         "Kontrollera i Eurovents register."),
    Krav("flaktar", "ventilation/luftbehandlings-aggregat/flaktar",
         ("Fläktar ska vara direktdrivna och varvtalsreglerade med frekvensomformare eller vara utrustade med EC-motorer.",),
         "Fläktar: direktdrivna med frekvensomformare eller EC-motor", MATERIAL, _om(flakt), None,
         "Kontrollera produktbladet."),
    Krav("luftdon", "ventilation/luftbehandlings-aggregat/luftdon",
         ("Till- och frånluftsdon ska vara utförda i metall och vara fabrikslackerade.",),
         "Luftdon: metall, fabrikslackerade", MATERIAL, _om(luftdon), _rad_luftdon),
    Krav("kolfilter", "ventilation/kok/kok-pentry",
         ("Kolfilterfläktar ska endast användas i undantagsfall och då i kombination med allmänventilation.",),
         "Köksfläkt: kolfilter bara i undantagsfall", MATERIAL, _om(kok_flakt), _rad_kolfilter),

    # --- El ---------------------------------------------------------------
    Krav("led", "el/belysning/generellt",
         ("Armaturer ska vara bestyckade med LED-ljuskällor.",),
         "Armaturer: LED", MATERIAL, _om(belysning), _rad_led,
         "Står det inte LED i namnet, kontrollera produktbladet."),
    Krav("led-livslangd", "el/belysning/generellt",
         ("LED-armaturer ska ha en livslängd L80 på minst 70 000 timmar",
          "LED-armaturer ska ha en färgåtergivning Ra på minst 80.",
          "I första hand ska armaturer med utbytbara LED -ljuskällor och drivdon användas."),
         "LED: L80 minst 70 000 h, Ra minst 80, utbytbar ljuskälla och drivdon", MATERIAL, _om(belysning), None,
         "Livslängd, färgåtergivning och utbytbarhet står inte i katalogen; kontrollera produktbladet."),
    Krav("narvarostyrning", "el/belysning/belysningsstyrning",
         ("Styrningar ska i huvudsak utföras med aktiv tändning och närvarostyrt samt vara enkla och användarvänliga både för användare och underhållspersonal.",),
         "Belysning: närvarostyrd", UTFORANDE, _galler_narvaro),
    Krav("dali", "el/belysning/belysningsstyrning",
         ("Adresserade armaturer ska undvikas för att underlätta underhåll och utbyte (undantag om en viss funktion efterfrågas som ej går att lösa på annat sätt).",),
         "Belysning: undvik adresserbara armaturer", MATERIAL, _om(belysning), _rad_dali),
    Krav("el-fabrikat", "el/allmanna-krav/fabrikatval",
         ("Om inte annat anges ska don och apparater vara av fabrikat vanligt förekommande i Sverige med lättillgängliga reservdelar och med service- och försäljningsorganisation i Sverige.",),
         "El: fabrikat med reservdelar och service i Sverige", MATERIAL, _galler_el, _rad_fabrikat),
    Krav("halogenfritt", "el/elmiljo/elmateriel",
         ("Elmateriel i byggnad ska vara i halogenfritt utförande.",),
         "Elmateriel: halogenfritt", MATERIAL, _galler_el, None,
         "Kontrollera produktbladet."),
    Krav("spisvakt", "el/apparater-for-manovrering/kok-och-pentry",
         ("Spisvakt/Värmevakt monteras för uttag till spis/häll.", "Spisvakt/värmevakt ska vara fastanslutna (ej innehålla batterier)."),
         "Spis och häll: fastansluten spisvakt", UTFORANDE, _om(spis)),
    Krav("uttag-skola", "el/eluttag/generellt",
         ("I skolor och idrottsanläggningar ska slimmade vägguttag användas. Uttag med påbyggnadsramar ska undvikas.",),
         "Skola och idrott: slimmade vägguttag", MATERIAL, _galler_el_uttag_skola),

    # --- Hiss -------------------------------------------------------------
    Krav("hiss-anmalan", "hiss/att-tanka-pa",
         ("För åtgärder som inte kräver bygglov, krävs det en anmälan hos Byggnadsnämnden, vid en installation eller väsentlig ändring av en hiss.",
          "Med större ändring av hissen eller utbyte av väsentlig del i hissen menas ändring eller byte av hissens styrsystem, apparatställ eller maskineri samt byte av hisskorgens inredning eller av hela hisskorgen."),
         "Hiss: väsentlig ändring kräver anmälan", UTFORANDE, _galler_hiss),

    # --- Hela projektet ---------------------------------------------------
    Krav("byggvarubedomningen", "energi-miljo-och-material/dokumentation-och-bedomning-av-material-och-byggvaror/produktval-och-dokumentation/del-1",
         ("Varor som uppfyller nivån ”Rekommenderas” eller ”Accepteras” är godkända för användning. Rekommenderad byggvara ska prioriteras före accepterad.",),
         "Byggvarubedömningen: Rekommenderas eller Accepteras", PROJEKT, _alltid(), None,
         "Varje vald produkt kontrolleras i Byggvarubedömningen."),
    Krav("aterbruk", "energi-miljo-och-material/resurseffektivitet/aterbruk-och-cirkularitet",
         ("Vid renovering, ombyggnation och nyproduktion ska möjligheten till återbruk av byggmaterial och komponenter prövas.",),
         "Återbruk prövas", PROJEKT, _alltid()),
    Krav("selektiv-rivning", "bygg/rivning",
         ("Rivning ska utföras som selektiv rivning.",
          "Möjlighet att återbruka inventarier och materiel ska utredas i samråd med beställaren."),
         "Selektiv rivning och återbruk av inventarier", PROJEKT, _galler_selektiv),
    Krav("tra-utvardera", "energi-miljo-och-material/tra",
         ("Trä ska alltid utvärderas som materialval.",),
         "Trä utvärderas som materialval", PROJEKT, _alltid()),
    Krav("bygg-ikapp", "bygg/tillganglighet",
         ("Senaste versionen av ”Bygg ikapp” ska gälla för projektet.",),
         "Tillgänglighet enligt Bygg ikapp", PROJEKT, _alltid()),
    Krav("kemikalier-skola", "energi-miljo-och-material/dokumentation-och-bedomning-av-material-och-byggvaror/produktval-och-dokumentation/del-2",
         ("Teknik- och fastighetsförvaltningens ambition är att byggvaror ska vara fria från såväl utfasningsämnen inkl. hormonstörande ämnen på SIN-listan samt prioriterade riskminskningsämnen och nanomaterial. Ett aktivt arbete med att fasa ut dessa ämnen ska finnas i alla projekt men ska vara extra prioriterat i projekt rörande förskolor och skolor.",),
         "Skola och förskola: utfasningsämnen extra prioriterade", PROJEKT, _galler_skola_kemikalier),
)

KRAV_BY_ID = {k.id: k for k in KRAV}

_SORT_ORDNING = {MATERIAL: 0, UTFORANDE: 1, PROJEKT: 2}


# ---------------------------------------------------------------------------
# Bedömningen
# ---------------------------------------------------------------------------

def kravpost(k: Krav, tillampning: str, not_: str = "") -> dict:
    """Ett krav som det visas: ämne, källa, citat och hur det gäller här."""
    return {
        "id": k.id,
        "amne": k.amne,
        "kalla": k.kalla,
        "citat": list(k.citat),
        "sort": k.sort,
        "tillampning": tillampning,
        "not": not_,
        "radkontroll": k.rad is not None,
        "kontroll": k.kontroll,
    }


def tillampliga(l: Lage) -> list[tuple[Krav, str, str]]:
    """(krav, JA|OKLART, not) för kraven som gäller komponenten, utom projektkraven."""
    out = []
    for k in KRAV:
        if k.sort == PROJEKT:
            continue
        status, not_ = k.galler(l)
        if status != NEJ:
            out.append((k, status, not_))
    return out


def bedom_rad(rad: Rad, l: Lage, galler: list[tuple[Krav, str, str]] | None = None) -> list[dict]:
    """Utfallen för en rad: [{krav, utfall, not}], bara för krav raden säger något om.

    Gäller kravet oklart (``galler`` gav OKLART) blir ett bryter oklart, med
    båda noterna, och ett uppfyller utelämnas: raden kan inte bryta ett krav
    vi inte vet gäller, och att den uppfyller ett sådant säger ingenting.
    """
    galler = tillampliga(l) if galler is None else galler
    res = []
    for k, status, gnot in galler:
        if k.rad is None:
            continue
        r = k.rad(rad, l)
        if r is None:
            continue
        utfall, not_ = r
        if status == OKLART:
            if utfall == UPPFYLLER:
                continue
            if utfall == BRYTER:
                utfall = OKLART
                not_ = f"{not_} {gnot}".strip()
        res.append({"krav": k.id, "utfall": utfall, "not": not_})
    return res


def samlat(utfall: list[dict]) -> str:
    """Radens samlade utfall: bryter före oklart före uppfyller, "" utan utfall."""
    sorter = {u.get("utfall") for u in utfall or ()}
    for s in (BRYTER, OKLART, UPPFYLLER):
        if s in sorter:
            return s
    return ""


def bryter(utfall: list[dict]) -> bool:
    return any(u.get("utfall") == BRYTER for u in utfall or ())


def bortvald_post(namn: str, agare: str, utfall: list[dict], kalla: str = "katalogen") -> dict:
    brott = [u for u in utfall if u.get("utfall") == BRYTER]
    return {
        "namn": namn,
        "agare": agare,
        "kalla": kalla,
        "krav": [u["krav"] for u in brott],
        "not": " ".join(dict.fromkeys(u["not"] for u in brott if u.get("not"))),
    }


def sortera_katalograder(rows: list[dict], l: Lage) -> tuple[list[dict], list[dict]]:
    """(behållna, bortvalda) katalograder. En rad som bryter ett krav som
    gäller komponenten lämnas bort; posten säger vilket krav och varför."""
    galler = [g for g in tillampliga(l) if g[0].rad is not None]
    if not galler:
        return list(rows), []
    kvar, brutna = [], []
    for row in rows:
        utfall = bedom_rad(rad_fran_katalog(row), l, galler)
        if bryter(utfall):
            brutna.append((row, utfall))
        else:
            kvar.append(row)
    # Lägst klimatpåverkan först: det är de raderna som annars hade kunnat
    # föreslås, och de som räknas upp med namn.
    brutna.sort(key=lambda p: _gwp_sort(p[0]))
    bort = [bortvald_post(str(row.get("name") or ""), str(row.get("owner") or ""), utfall)
            for row, utfall in brutna]
    return kvar, bort


def _gwp_sort(row: dict) -> float:
    try:
        return float(row.get("gwp_a1a3"))
    except (TypeError, ValueError):
        return float("inf")


def sortera_annonser(candidates: list[tuple], l: Lage) -> tuple[list[tuple], list[dict], dict]:
    """(behållna, bortvalda, utfall per annons-id) för Palats-kandidater
    ``(listing, täckning)``. Samma regel som för katalograderna."""
    galler = [g for g in tillampliga(l) if g[0].rad is not None]
    kvar, bort, per_id = [], [], {}
    for cand in candidates:
        listing = cand[0]
        utfall = bedom_rad(rad_fran_annons(listing), l, galler) if galler else []
        if bryter(utfall):
            bort.append(bortvald_post(str(_get(listing, "title") or ""), "", utfall, kalla="Palats"))
            continue
        per_id[str(_get(listing, "id"))] = utfall
        kvar.append(cand)
    return kvar, bort, per_id


def komponentens_krav(l: Lage) -> list[dict]:
    """Kraven som gäller komponenten, materialkrav först, i dokumentens ordning."""
    poster = [kravpost(k, status, not_) for k, status, not_ in tillampliga(l)]
    poster.sort(key=lambda p: (_SORT_ORDNING.get(p["sort"], 9), p["tillampning"] != JA))
    return poster


def komponentblock(l: Lage, bortvalda: list[dict]) -> dict:
    """Det som följer med komponentens alternativ: kraven och vad som lämnades bort."""
    synliga = bortvalda[:BORTVALDA_MAX]
    return {
        "version": VERSION,
        "utgava": UTGAVA,
        "krav": komponentens_krav(l),
        "bortvalda": synliga,
        "bortvalda_antal": len(bortvalda),
    }


def promptblock(l: Lage) -> str:
    """Kraven som text i alternativsökningens prompt, ordagrant och med källa."""
    poster = komponentens_krav(l)
    if not poster:
        return ""
    rader = [f"KARLSTADS BYGGRIKTLINJER SOM BERÖR KOMPONENTEN (ordagranna citat, utgåva {UTGAVA}):"]
    for p in poster:
        citat = " ".join(p["citat"])
        rad = f'- {p["amne"]}: "{citat}" ({p["kalla"]})'
        if p["tillampning"] == OKLART and p["not"]:
            rad += f" Oklart om det gäller här: {p['not']}"
        rader.append(rad)
    rader.append(
        "Alternativ som enligt sina egna uppgifter bryter mot ett krav ovan är redan bortsorterade ur listan. "
        "Skriv i reasoning när ett alternativ behöver kontrolleras mot ett av kraven. Hänvisa till riktlinjerna "
        "bara med kraven ovan och påstå aldrig att de kräver något annat.")
    return "\n".join(rader)


def planering(project) -> dict:
    """Kraven som gäller projektet, för planeringen (intaget och projektfliken).

    Ett krav per post, med komponenterna det gäller. ``tillampning`` är ja om
    det gäller minst en komponent säkert, annars oklart. ``bryter`` listar
    planerade åtgärder som redan på namnet bryter ett krav (en komponent som
    heter "Glasfiberväv på väggar").
    """
    comps = list(_get(project, "components", []) or [])
    per_krav: dict[str, dict] = {}
    bryter_lista: list[dict] = []
    for comp in comps:
        if _get(comp, "recipe_bundle"):
            continue
        l = lage_for(comp, project)
        galler = tillampliga(l)
        for k, status, not_ in galler:
            post = per_krav.get(k.id)
            if post is None:
                post = per_krav[k.id] = kravpost(k, status, "")
                post["komponenter"] = []
                post["noter"] = []
            if status == JA:
                post["tillampning"] = JA
            post["komponenter"].append(str(_get(comp, "name") or ""))
            if not_ and (status, not_) not in post["noter"]:
                post["noter"].append((status, not_))
        utfall = bedom_rad(rad_fran_komponent(comp), l, galler)
        for u in utfall:
            if u["utfall"] == BRYTER:
                bryter_lista.append({"komponent": str(_get(comp, "name") or ""), "krav": u["krav"],
                                     "amne": KRAV_BY_ID[u["krav"]].amne, "not": u["not"]})
    pl = lage_for(None, project)
    for k in KRAV:
        if k.sort != PROJEKT:
            continue
        status, not_ = k.galler(pl)
        if status != NEJ:
            post = kravpost(k, status, "")
            post["komponenter"] = []
            post["noter"] = [(status, not_)] if not_ else []
            per_krav[k.id] = post
    ordning = {k.id: i for i, k in enumerate(KRAV)}
    krav = sorted(per_krav.values(), key=lambda p: (
        _SORT_ORDNING.get(p["sort"], 9), p["tillampning"] != JA, ordning[p["id"]]))
    for p in krav:
        # Once a requirement surely applies somewhere, the "depends on" notes
        # from the other components would contradict it: only its own stay.
        noter = p.pop("noter")
        p["not"] = " ".join(n for status, n in noter if p["tillampning"] != JA or status == JA)
    return {"version": VERSION, "datum": VERSION_DATUM, "utgava": UTGAVA,
            "krav": krav, "bryter": bryter_lista}
