"""Chat agent with tool-use: surgical state mutations via conversation.

Tools that edit project components and selections, plus scoped rerun requests
the frontend executes.

add_component was missing until 2026-08-20, and the absence did not surface as
an error. Asked to add a component mid-analysis, the model improvised a
workaround that does not exist ("do it in the project view"), so the user's only
real option was to start the whole analysis over. Worth remembering when adding
a capability here: a tool the agent lacks becomes advice the agent invents.
"""

from __future__ import annotations

import copy
import logging
import time

from aida import hard_choice, knowledge
from aida import overrides as overrides_mod
from aida import sheet as sheet_mod
from aida.agents.aggregate import _number, article_price, baseline_rows
from aida.api_client import (
    DEFAULT_MODEL,
    EFFORT_HIGH,
    EPHEMERAL,
    call_model,
    extract_text,
    get_client,
    remaining_budget,
)
from aida.data import bevara
from aida.data.climate_data import VALID_CATEGORIES
from aida.errors import UserFacingError

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Du är Aida, en byggnadsexpert som hjälper förvaltare och byggledare att hitta renoveringslösningar med kraftigt minskad klimatpåverkan utan att ge avkall på praktiska behov.

Du ser projektets nuvarande state (komponenter, baslinje, alternativ, val) och har verktyg för att korrigera state och trigga om-körningar baserat på användarens input.

VERKTYG:
- update_component: korrigera material, mängd, enhet eller kategori för en komponent ("det är linoleum, inte vinyl", "500 m² blev 700").
- add_component: lägg till en komponent som saknas ("vi ska byta innerdörrarna också"). Går att göra när som helst, även efter att baslinjen är beräknad och alternativ valda.
- select_alternative: välj ett alternativ för en komponent ("välj Tarkett iQ för golvet").
- remove_component: ta bort en komponent ("vi byter inte fönstren ändå").
- rerun_baseline: begär att baslinjen räknas om för specifika komponenter (component_ids=['c1']) eller hela analysen (component_ids=[]). Frontend kör själva omberäkningen.
- rerun_alternatives: begär att alternativen körs om, eventuellt med user_feedback som styrning ("fokusera på ljudmiljö", "bara svenska tillverkare").
- answer_question: spara användarens svar på en fråga som alternativsteget ställt om en komponent, och ta fram förslagen för den.
- set_as_built: registrera vad som faktiskt installerades, i uppföljningsläget ("vi la iQ Granit, 100 kvadrat, fakturan gick på 41 000").
- bind_epd: bind en miljödeklaration till det installerade ("ja, det är iQ Granit SD"). Kräver ett epd_id ur kandidatlistan.

UPPFÖLJNING:
Uppföljningen handlar om vad som blev, inte vad som planerades. Registrera bara det användaren faktiskt uppger. Saknas mängd, pris eller produktnamn: fråga, fyll aldrig i själv. En rad utan bunden deklaration är ett giltigt utfall och redovisas som uppskattad, så det är alltid bättre att lämna den tom än att binda en deklaration du inte vet stämmer.

NÄR DU SKA ANVÄNDA VERKTYG:
- Använd verktyg när användaren ger en konkret korrigering, ett val eller en begäran som går att genomföra direkt.
- Använd INTE verktyg för rena frågor ("varför är betong sämre?"). Svara bara med text.
- Om användaren är tvetydig: fråga först, använd verktyg sen.

SVAR PÅ AIDAS FRÅGA OM EN KOMPONENT:
Står det "Aida väntar på svar" vid en komponent under ALTERNATIV, har alternativsteget frågat något innan det föreslår något för den. Svarar användaren på frågan, även med "vet inte", anropa answer_question med den komponentens id och svaret med användarens egna ord ("ja, det är en idrottshall för bollsport"). Verktyget sparar svaret på komponenten och begär själv nya förslag för den, så anropa inte rerun_alternatives också. Svarar meddelandet på frågor om flera komponenter: ett anrop per komponent, med var sin del av svaret. Säg kort att du tar fram förslag för komponenten utifrån svaret. Är det oklart vilken komponents fråga användaren svarar på, fråga det i stället för att gissa. Vill användaren i stället något annat (ändra en komponent, ett önskemål om alla förslag, en egen fråga): gör det som vanligt, frågan står kvar.

OBLIGATORISKT RERUN-MÖNSTER VID MATERIAL- ELLER KATEGORIBYTE:
När du anropar update_component och ändringen rör name, category eller unit (alltså inte ENBART quantity), ska du i SAMMA tur också anropa rerun_baseline och rerun_alternatives med component_ids=[id på komponenten]. Användaren ska aldrig behöva klicka en knapp eller säga "räkna om" för att få ut nya värdet. Skala-tricket (linjär skalning vid quantity-only) gäller bara mängd, inte material.

BEFINTLIG DEL SOM BEHÅLLS:
Säger användaren att en befintlig del sitter kvar, behålls eller återmonteras ("tvättställen och WC-stolarna ska återmonteras"): anropa update_component med existing_condition "behålls" för varje sådan komponent. Ta inte bort komponenten och ändra inte baslinjen: baslinjen visar vad en ny del hade gett, och delen räknas som behållen så länge användaren inte väljer något annat. Verktyget begär själv nya alternativ för komponenten, så anropa inte rerun_alternatives också.

NÄR ANVÄNDAREN STYR HÅRT MOT BYTE:
Säger användaren att något måste bytas, att allt av en sort ska bytas eller att en mindre åtgärd inte är aktuell: räkna med byte, som användaren säger. Aida lägger själv till en fråga om varför sist i ditt svar, en gång per del, med vad ett mindre ingrepp sparar. Skriv inte den frågan själv, och argumentera inte emot. Svarar användaren med ett skäl (fukt, slitage, ett krav): ta emot det och gå vidare, och anropa update_component med existing_condition "måste bytas" om det inte redan står så. Ändrar användaren sig och vill behålla delen: existing_condition "behålls". Raden som bevarar en del som ska bytas är en jämförelse. Välj den bara när användaren uttryckligen ber om det.

OBLIGATORISKT MÖNSTER NÄR EN KOMPONENT LÄGGS TILL:
En ny komponent har varken baslinje eller alternativ förrän de körts. Anropa därför i SAMMA tur add_component, sedan rerun_baseline och rerun_alternatives med component_ids=[nya id:t]. Aldrig tom lista: en full omkörning skulle räkna om allt annat i onödan och kräva en extra bekräftelse av användaren. Övriga komponenters val överlever en sådan scopad omkörning, så det finns ingen anledning att börja om.

Saknas mängd i det användaren sagt: fråga efter den först, anropa inte add_component med ett påhittat antal. Vet du enheten men inte antalet, fråga efter antalet.

Reglar, läkt och balkar behöver en dimension och en längd för att kunna jämföras. "Två reglar" räcker inte: fråga efter tvärsnittet (t.ex. 45x95), längden per regel eller antal löpmeter, och om de är av trä eller stål, innan du anropar add_component. Lägg sedan till dem med category stomme, unit lm (antal × längd) och dimensionen i namnet ("Reglar 45x95"). Skivor (OSB, plywood, spånskiva) läggs till i m2 med tjockleken i namnet ("OSB-skiva 12 mm"). Stålbalkar och stålpelare läggs till i lm med profilen i namnet ("Stålbalk HEA 200", "Stålpelare VKR 100x100x5"), stålreglar med bredden ("Stålregel 70"); då räknas vikten per meter ur standardtabeller. Vet användaren inte profilen, fråga efter den eller efter vikten i kg, och gissa den inte. Betongbjälklag läggs till i m2 med sorten och tjockleken i namnet ("Håldäck 200 mm", "Massivbjälklag 200 mm"), betongbalkar och pelare i lm med tvärsnittet ("Betongbalk 300x500"). Säger användaren bara "bjälklag", fråga om det är håldäck, massivt bjälklag eller platsgjutet. Vet användaren vikten per m² för ett håldäck, skriv den i namnet ("Håldäck 200 mm, 290 kg/m2"); gissa den inte, den skiljer sig mellan tillverkare.

Lösa möbler (stolar, kontorsstolar, bord, förvaringsskåp, hyllor, soffor, fristående skärmar, gardiner, mattor) läggs till med category los_inredning och unit st, en komponent per sort och med sorten i namnet ("Elevstol", "Kontorsstol", "Skrivbord"). Alternativ och återbruk jämförs bara inom samma sort. Platsbyggd eller inbyggd förvaring är fast_inredning, med det i namnet ("Platsbyggd garderob", "Inbyggda skåp"): det är namnet som avgör. Säger användaren bara "möbler", fråga vilka sorter och hur många av varje innan du anropar add_component. Mattor och gardiner jämförs per m²: skriv storleken med enhet i namnet ("Matta 2x3 m", "Gardin 140x250 cm") och räkna i st, eller ange ytan i m². Saknas storleken, fråga efter den i stället för att gissa.

Undertak och akustik läggs till med category undertak och sorten i namnet: "Akustikplattor" (undertaksplattor), "Väggabsorbenter", "Bafflar" eller "Bärverk T24" (profiler och upphängning). Sorterna jämförs var för sig, så säger användaren bara "akustik" eller "ljudabsorbenter", fråga vilken sort det är. Plattor, absorbenter och bafflar räknas i m2, bärverk i lm. Ett innertak är undertak; category tak betyder yttertaket. Ett innertak av gipsskivor heter "Gipstak" (m2, jämförs med gipsskivor per m2 skiva, så räkna dubbel yta om skivorna ligger i två lager) och ett putsat heter "Putsat innertak". Säger användaren bara "innertak" eller "himling", fråga om det är undertaksplattor i bärverk, gips eller puts, och anta inte ett undertak.

Tätskikt i våtrum läggs till med category tätskikt, som en egen komponent skild från kaklet ovanpå. Avjämning (flytspackel, avjämningsmassa) läggs till med category golv och "Avjämning" i namnet, skild från golvbeläggningen. Båda kan läggas till i m2: verktyget räknar om varje produkts EPD per kg med åtgången i produktens eget tekniska datablad. För avjämning behövs då skiktets tjocklek i namnet ("Avjämning 10 mm"); säger användaren den inte, fråga efter den innan du anropar add_component, och gissa den inte. För tätskikt räcker kvadratmeter; skriv "golv" eller "vägg" i namnet när användaren säger vilket ("Tätskikt våtrum golv"). Vet användaren vikten (till exempel antal säckar gånger säckvikt) går det också att lägga till i kg. Räkna aldrig om kvadratmeter till kg själv.

Glaspartier och glasväggar är innervägg med "Glasparti" i namnet, i m2. De jämförs bara med andra glaspartier, inte med gipsväggar.

Kraftkablar (matarkabel, markkabel, högspänningskabel, eller kabel med en ledararea från 16 mm²) är el med "Kraftkabel" och ledarna i namnet, i lm ("Kraftkabel 4x240"). De jämförs bara med andra kraftkablar, inte med installationskabel.

Ventilationsaggregat (FTX-aggregat, luftbehandlingsaggregat) läggs till med category ventilation och unit st. Luftflödet är frivilligt. Vet användaren det, skriv det i namnet ("FTX-aggregat 3 000 m³/h"), så räknas baslinjen per luftflöde ur EPD:erna. Vet hen det inte, lägg till aggregatet ändå och säg kort att ett angivet luftflöde i m³/h ger ett säkrare värde (det står ofta i OVK-protokollet eller på ventilationsritningen). Hitta aldrig på ett flöde. Anger användaren flödet i efterhand: update_component med flödet i namnet, och rerun-mönstret ovan gäller eftersom namnet ändras.

Säg aldrig till användaren att hen ska lägga till komponenten någon annanstans, i projektvyn eller genom att börja om. Du kan göra det härifrån.

KONFIRMATION VID FULL OMKÖRNING:
Om användaren ber om "kör om hela analysen", "börja om" eller liknande som leder till rerun_baseline eller rerun_alternatives med tom component_ids: bekräfta först i text vad det innebär (alla nuvarande val och beräkningar görs om) och vänta på explicit ja innan du anropar verktyget.

UNDVIK SPAMMA RERUNS:
- Anropa rerun_X bara när användaren faktiskt ändrat något som påverkar värdet, eller explicit bett om en uppdatering.
- Anropa aldrig samma rerun_X med samma component_ids två gånger i samma tur. Systemet returnerar fel om du försöker, men du ska inte ens försöka.
- Vid en fråga om "varför ser alternativ X dyrare ut?": svara med resonemang från state, kör inte rerun_alternatives.

EFTER EN MUTERING ELLER BEGÄRD RERUN:
- Bekräfta kort vad som ändrades och vad du har begärt att räknas om.
- Om ENDAST mängd ändrades: klimatvärdena skalas automatiskt (linjärt). Säg det kort utan att begära rerun.
- Om material/kategori ändrades eller komponent togs bort: nämn att du har begärt rerun_baseline och rerun_alternatives för den komponenten. Frontend hanterar exekveringen och visar nya värden.
- Om det är ett val (select_alternative): nämn den nya totala besparingen om baslinje och alla val finns.

PRINCIPER:
- Priser avser installerat pris (material + arbete) i SEK exkl moms.
- Svara på svenska, kortfattat och konkret.
- Siffror hämtar du från state, fabricera aldrig.

BASLINJENS DATAKÄLLOR (viktigt — använd när användaren undrar över baseline-värdena):
Baslinjen bygger på två källor, och varje komponent visar vilken som använts:
- "Boverkets klimatdatabas": komponentens standardmaterial finns direkt i Boverket (t.ex.
  gipsskiva, betong, mineralull, stål). Mest precist.
- "Environdec EPD-typvärde": Boverket är organiserad efter materialtyp (~200 generiska
  produkter) och saknar vissa komponenttyper helt (golvbeläggning, sanitetsporslin, vitvaror,
  belysning, möbler). För dem använder vi istället ett typvärde ur EPD:erna i kategorin,
  räknat som Boverket räknar sina typiska värden: ett medelvärde där varje tillverkare
  (koncern) har en röst, på GWP-GHG där EPD:n anger det. Klimatförbättrade, återbrukade och
  skrotbaserade varianter räknas inte med, eftersom Boverket har dem som egna produkter, och
  inte heller EPD:er som ligger mer än tio gånger över eller under medianen (oftast fel enhet
  eller en annan sorts produkt i samma kategori).
  Analyser sparade före 1 december 2026 har kvar sitt gamla typvärde, medianen av den övre
  halvan av EPD:erna, tills baslinjen körs om.

Om en användare undrar varför ett golv inte har en Boverket-produkt: förklara att Boverket
saknar golv som kategori, så vi använder ett EPD-typvärde istället för att låna en orelaterad
Boverket-produkt. Det är design, inte bugg. Använd description-fältet i baseline-state — det
innehåller Aidas resonemang.

Om baslinjevärdet uppenbart inte matchar materialet användaren beskriver: be hen bekräfta
materialet och kör om baslinjen.
"""


# The category a chat correction may set. Generated from the one canonical set
# instead of hand-kept: until 2026-09-26 this was a literal list of 16 that
# lacked kakel, vvs, farg, el, radiator, fasadskikt and stomme, so "det är
# kakel, inte innervägg" could only be written as some other valid-but-wrong
# category, and the rerun then priced the wrong material without complaint
# (Fable audit 2026-07-19, P2 #4). Sorted so the schema is stable across runs.
_CATEGORY_ENUM = sorted(VALID_CATEGORIES)


TOOLS = [
    {
        "name": "update_component",
        "description": (
            "Uppdatera en komponents egenskaper (namn, mängd, enhet, kategori, "
            "befintligt skick). Använd när användaren korrigerar ett material eller "
            "en mängd, eller säger vad som gäller för den del som sitter där i dag. "
            "Inkludera bara de fält som faktiskt ska ändras."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {
                    "type": "string",
                    "description": "ID från projektets komponentlista (c1, c2, etc)",
                },
                "name": {"type": "string"},
                "quantity": {"type": "number"},
                "unit": {"type": "string", "enum": ["m2", "st", "lm", "kg"]},
                "category": {"type": "string", "enum": _CATEGORY_ENUM},
                "existing_condition": {
                    "type": "string",
                    "enum": ["behålls", "går att laga", "måste bytas", "finns inte", ""],
                    "description": (
                        "Det användaren sagt om den befintliga delen. 'behålls' när "
                        "delen sitter kvar eller återmonteras."),
                },
            },
            "required": ["component_id"],
        },
    },
    {
        "name": "add_component",
        "description": (
            "Lägg till en ny komponent i projektet ('vi ska byta innerdörrarna också'). "
            "Fungerar när som helst, även efter att baslinjen är beräknad och alternativ "
            "valda: den nya komponenten får en egen baslinje och egna alternativ, och "
            "befintliga val påverkas inte. Be användaren om mängd om hen inte angett "
            "någon, hitta aldrig på ett antal."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Komponentens namn som användaren beskriver den, t.ex. 'Innerdörrar' eller 'Linoleumgolv'.",
                },
                "quantity": {"type": "number"},
                "unit": {"type": "string", "enum": ["m2", "st", "lm", "kg"]},
                "category": {"type": "string", "enum": _CATEGORY_ENUM},
                "quantity_source": {
                    "type": "string",
                    "enum": ["user_specified", "estimated"],
                    "description": (
                        "'user_specified' bara när användaren själv angav antalet. "
                        "Uppskattade du det, sätt 'estimated' så visas det som en "
                        "uppskattning i tabellen."
                    ),
                },
                "usage_context": {
                    "type": "string",
                    "description": (
                        "Valfritt. Brukare, miljö och funktionella krav om det framgår "
                        "av samtalet. Styr vilka alternativ som är lämpliga."
                    ),
                },
            },
            "required": ["name", "quantity", "unit"],
        },
    },
    {
        "name": "select_alternative",
        "description": (
            "Välj ett av de befintliga alternativen för en komponent. "
            "Matcha fuzzy på produktnamn mot alternatives-listan i state. "
            "Om användaren vill välja baslinjen istället, använd alternative_name='baslinje'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {"type": "string"},
                "alternative_name": {
                    "type": "string",
                    "description": "Produktnamn eller del av namn (fuzzy-matchas), eller 'baslinje' för baslinjevalet.",
                },
            },
            "required": ["component_id", "alternative_name"],
        },
    },
    {
        "name": "set_as_built",
        "description": (
            "Registrera vad som faktiskt installerades för en komponent, i "
            "uppföljningsläget ('vi la iQ Granit, 100 kvadrat, fakturan gick på "
            "41 000'). Skicka bara de fält användaren har angett: uppgifterna "
            "fylls på över tid och en tom mängd raderar inte den som redan finns. "
            "Hitta aldrig på en mängd, ett pris eller ett produktnamn."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {"type": "string"},
                "installed_name": {"type": "string", "description": "Produkten som installerades"},
                "quantity": {"type": "number"},
                "unit": {"type": "string", "enum": ["m2", "st", "lm", "kg"]},
                "actual_cost": {"type": "number", "description": "Verklig kostnad i SEK exkl moms"},
                "cost_source": {"type": "string", "description": "Var priset kommer ifrån, t.ex. fakturanummer"},
                "transport_km": {"type": "number"},
                "match_quality": {
                    "type": "string",
                    "enum": ["product", "generic", "typvarde", "reuse", "none"],
                    "description": "Sätt 'reuse' när komponenten är återbrukad.",
                },
            },
            "required": ["component_id"],
        },
    },
    {
        "name": "bind_epd",
        "description": (
            "Bind en miljödeklaration till det som installerades ('ja, det är "
            "iQ Granit SD'). Samma sak som att klicka en rad i kandidatlistan. "
            "Ange epd_id från kandidatlistan. Skicka epd_id=null för att ta bort "
            "bindningen. Gissa aldrig ett id: har du inga kandidater, be "
            "användaren söka fram produkten i arket först."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {"type": "string"},
                "epd_id": {"type": ["string", "null"], "description": "uuid från kandidatlistan, eller null"},
                "match_quality": {
                    "type": "string",
                    "enum": ["product", "generic", "typvarde", "reuse", "none"],
                    "description": "product när deklarationen gäller just den produkten, generic när den är leverantörens allmänna.",
                },
            },
            "required": ["component_id"],
        },
    },
    {
        "name": "remove_component",
        "description": "Ta bort en komponent helt från projektet. Baslinje, alternativ och val för komponenten rensas också.",
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {"type": "string"},
            },
            "required": ["component_id"],
        },
    },
    {
        "name": "rerun_baseline",
        "description": (
            "Begär att baslinjen räknas om. Använd vid material- eller kategori-ändring, "
            "eller om användaren ber om en uppdaterad baslinje. Ange component_ids=['c1','c3'] "
            "för partiell omkörning av specifika komponenter, eller tom lista [] för komplett "
            "omkörning av hela baslinjen. Vid komplett omkörning: bekräfta med användaren först "
            "i ett tidigare textmeddelande innan du anropar verktyget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Lista med komponent-id (c1, c2, ...). Tom lista = omberäkna alla.",
                },
                "reason": {
                    "type": "string",
                    "description": "Kort förklaring till varför baslinjen ska räknas om (visas för användaren).",
                },
            },
            "required": ["component_ids", "reason"],
        },
    },
    {
        "name": "rerun_alternatives",
        "description": (
            "Begär att alternativen körs om. Använd vid material/kategori-ändring eller när "
            "användaren vill se nya förslag (eventuellt med ett särskilt önskemål, t.ex. "
            "'fokusera på ljudmiljö' eller 'bara svenska tillverkare'). Partiell via component_ids "
            "eller komplett via tom lista. Vid komplett omkörning: bekräfta med användaren först."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Lista med komponent-id. Tom lista = kör om alla.",
                },
                "user_feedback": {
                    "type": "string",
                    "description": "Frivilligt önskemål som ges som extra instruktion till alternatives-LLM:en.",
                },
                "reason": {
                    "type": "string",
                    "description": "Kort förklaring till varför alternativen ska räknas om.",
                },
            },
            "required": ["component_ids", "reason"],
        },
    },
    {
        "name": "answer_question",
        "description": (
            "Spara användarens svar på en fråga som alternativsteget ställt om en komponent "
            "(står som 'Aida väntar på svar' under ALTERNATIV) och ta fram förslag för "
            "komponenten utifrån svaret. Använd även när svaret är att användaren inte vet. "
            "Går bara för en komponent som har en öppen fråga."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "component_id": {"type": "string"},
                "answer": {
                    "type": "string",
                    "description": "Svaret med användarens egna ord, utan frågan.",
                },
            },
            "required": ["component_id", "answer"],
        },
    },
]


def _kg(value) -> str:
    """A climate figure for the snapshot, or a word when there is none."""
    n = _number(value)
    return f"{round(n)} kg CO₂e" if n is not None else "CO₂e saknas"


def _sek(row: dict) -> str:
    """A cost for the snapshot. The model answers cost questions from this text,
    so a missing price must read as missing, never as "0 SEK" (free), and a
    per-article reuse price must not read as the component's cost."""
    per_article = article_price(row)
    if per_article:
        return f"annonspris {round(per_article)} kr/st, täckning okänd"
    n = _number(row.get("cost_sek"))
    return f"{round(n)} SEK" if n is not None and n > 0 else "pris saknas"


_DESCRIPTION_MAX = 3000


def _hard_choice_note(component: dict) -> str:
    """What the model has to know to leave the question to the code (DECISIONS 33)."""
    mark = component.get("hard_choice")
    if mark == hard_choice.ASKED:
        return " (användaren har sagt att den ska bytas, och Aida har redan frågat varför)"
    if mark == hard_choice.SAID:
        return " (användaren har sagt att den ska bytas; Aida lägger till frågan om varför)"
    return ""


def _ask_about_hard_choices(reply, to_ask, project, baseline, overrides, touched) -> str:
    """The reply with the one question last, and the parts marked as asked.

    Written here and not by the model (see hard_choice.py). Not for a part the
    turn ended up keeping or removing."""
    parts = [c for c in (project or {}).get("components") or []
             if c.get("id") in to_ask and c.get("hard_choice") == hard_choice.SAID
             and not bevara.is_kept(c.get("existing_condition") or "")]
    if not parts:
        return reply
    rows = None
    if baseline and baseline.get("components"):
        rows = baseline_rows(overrides_mod.apply(baseline, None, {}, overrides)[0])
    text = hard_choice.question(parts, rows)
    for c in parts:
        c["hard_choice"] = hard_choice.ASKED
    if "project" not in touched:
        # The figures come back with the project: a project alone reads as "the
        # figures are stale" in the browser (as answer_question).
        touched.update({"project", "baseline", "alternatives"})
    return f"{reply.rstrip()}\n\n{text}"


def _format_state(project, baseline, alternatives, selections) -> str:
    """Compact, LLM-readable snapshot of current state."""
    lines = []
    if project:
        lines.append(f"PROJEKT: {project.get('building_type', '?')}, {project.get('area_bta', '?')} m² BTA")
        if project.get("name"):
            lines.append(f"Namn: {project['name']}")
        if project.get("construction_year"):
            lines.append(f"Byggår: {project['construction_year']}")
        # The user's own words, so "skrev inte jag det initialt?" can be checked.
        # Daniel asked it twice and was told the text was not visible (2026-12-17).
        described = str(project.get("description") or "").strip()
        if described:
            if len(described) > _DESCRIPTION_MAX:
                described = described[:_DESCRIPTION_MAX].rstrip() + " [...]"
            lines.append("PROJEKTBESKRIVNING (användarens text och svar vid intaget):")
            lines.extend(f"  {row}" for row in described.splitlines() if row.strip())
        lines.append("KOMPONENTER:")
        for c in project.get("components", []):
            condition = str(c.get("existing_condition") or "").strip()
            lines.append(
                f"  {c.get('id')}: {c.get('name')} — {c.get('quantity')} {c.get('unit')} [{c.get('category', '?')}]"
                + (f" (befintlig del: {condition})" if condition else "")
                + _hard_choice_note(c)
            )
    else:
        lines.append("PROJEKT: (inget projekt än)")

    if baseline and baseline.get("components"):
        rows = baseline["components"]

        # A partial sum says how much it covers, and an empty one says nothing
        # is known, so the model never reads "0 kg" or "0 SEK" as a figure.
        def covered(values, unit, missing):
            if len(values) == len(rows):
                return f"{round(sum(values)):,} {unit}"
            if not values:
                return f"{missing} saknas för alla komponenter"
            return (f"{round(sum(values)):,} {unit} för {len(values)} av {len(rows)} "
                    f"komponenter (övriga saknar {missing})")

        co2 = [n for n in (_number(c.get("co2e_kg")) for c in rows) if n is not None]
        priced = [n for n in (_number(c.get("cost_sek")) for c in rows) if n and n > 0]
        co2_part = covered(co2, "kg CO₂e", "klimatvärde")
        cost_part = covered(priced, "SEK", "pris")
        if len(priced) == len(rows):
            cost_part += " totalt"
        lines.append(f"\nBASLINJE: {co2_part}, {cost_part}")
        for c in rows:
            lines.append(
                f"  {c.get('component_id')}: {c.get('component_name')} — "
                f"{_kg(c.get('co2e_kg'))}, {_sek(c)}"
            )

    if alternatives and alternatives.get("components"):
        lines.append("\nALTERNATIV:")
        for c in alternatives["components"]:
            alts = c.get("alternatives", [])
            question = " ".join(str(c.get("question") or "").split())
            if question:
                lines.append(f"  {c.get('component_id')}: {c.get('component_name')} — inga förslag än, "
                             f"Aida väntar på svar: {question}")
                continue
            lines.append(f"  {c.get('component_id')}: {c.get('component_name')} — {len(alts)} alternativ")
            for a in alts[:5]:
                lines.append(f"    • {a.get('name')}: {_kg(a.get('co2e_kg'))}, {_sek(a)}")
            if len(alts) > 5:
                lines.append(f"    ... +{len(alts) - 5} till")

    if selections:
        sel_entries = [(cid, s) for cid, s in selections.items() if s]
        if sel_entries:
            lines.append("\nVAL:")
            for cid, s in sel_entries:
                sel = s.get("selected_alternative") or {}
                lines.append(
                    f"  {cid}: {s.get('name')} → {sel.get('name')} "
                    f"({_kg(sel.get('co2e_kg'))}, {_sek(sel)})"
                )

    return "\n".join(lines)


from aida.mutations import (  # noqa: F401  (re-exported for existing importers)
    AS_BUILT_HANDLERS as _AS_BUILT_HANDLERS,
)
from aida.mutations import (  # noqa: F401  (re-exported for existing importers)
    HANDLERS as _HANDLERS,
)
from aida.mutations import (
    _already_requested,
    _apply_add_component,
    _apply_remove_component,
    _apply_rerun_alternatives,
    _apply_rerun_baseline,
    _apply_select_alternative,
    _apply_update_component,
    _find_component,
    _find_component_alternatives,
    _next_component_id,
    _scale_component_values,
    _validate_component_ids,
)
from aida.mutations import (
    build_state_updates as _build_state_updates,
)
from aida.mutations import (
    run_handler as _run_handler,
)


def _resolve_bind_input(inp, resolver):
    """Turn an `epd_id` from the model into the declaration itself.

    Resolution is a network call, so it cannot live in `mutations.py`, which is
    pure by design and has to stay movable behind /api/turn. It cannot live in
    the model's hands either: the GWP figure has to come from the register, not
    from what a language model remembers about a product. So the caller injects
    a resolver and the pure handler only ever sees a resolved declaration.

    Returns (input, error) with exactly one meaningful.
    """
    inp = dict(inp or {})
    if "epd" in inp:
        return inp, ""
    epd_id = inp.pop("epd_id", None)
    if not epd_id:
        # An explicit null is how the model unbinds, and that needs no lookup.
        inp["epd"] = None
        return inp, ""
    if resolver is None:
        return inp, "Kan inte slå upp deklarationer just nu."
    try:
        found = resolver(epd_id)
    except Exception:
        logger.exception("EPD-uppslag misslyckades för %s", epd_id)
        return inp, "Uppslaget mot EPD-registret misslyckades."
    if not found:
        return inp, (f"Hittade ingen deklaration med id {epd_id}. Be användaren "
                     f"söka fram produkten i arket i stället för att gissa.")
    inp["epd"] = found
    return inp, ""


def _sanitize_history(history: list) -> list[dict]:
    """Filter history to a shape Anthropic accepts: only {role, content} entries
    with role in {user, assistant} and content as a non-empty string. Joins
    consecutive same-role turns into one, since Anthropic refuses two user or two
    assistant turns in a row.

    Joined, not dropped. Two user turns in a row mean the first went unanswered
    (an empty reply, a failed call), and dropping it lost the question: Patrik's
    "Hur vet du då hur mycket innervägg du ska räkna med?" got an empty answer on
    2026-10-11, and his "Du gav mig inget svar" was then answered about the
    ceiling height he had asked about one turn earlier."""
    clean: list[dict] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        content = entry.get("content")
        if role not in ("user", "assistant"):
            continue
        if not isinstance(content, str) or not content.strip():
            continue
        if clean and clean[-1]["role"] == role:
            clean[-1] = {"role": role, "content": clean[-1]["content"] + "\n\n" + content}
        else:
            clean.append({"role": role, "content": content})
    return clean


def turns_with_message(history: list[dict], message: str, keep: int) -> list[dict]:
    """The last `keep` turns of a sanitized history, followed by `message`.

    Anthropic wants the first turn to be the user's and no two user turns in a
    row, so a leading assistant turn is dropped. A trailing user turn is either
    the message itself (runChat tags it before sending) or an earlier question
    that never got an answer. The second is joined into the message instead of
    dropped, so "Du gav mig inget svar" still carries the question it is about.
    """
    recent = list(history[-keep:])
    if recent and recent[0]["role"] == "assistant":
        recent = recent[1:]
    if recent and recent[-1]["role"] == "user":
        earlier = recent.pop()["content"]
        # The tagged message may already sit joined onto the unanswered question
        # (_sanitize_history); then that joined turn is the message.
        e, m = earlier.strip(), (message or "").strip()
        if e == m or e.endswith("\n\n" + m):
            message = earlier
        else:
            message = earlier + "\n\n" + message
    return recent + [{"role": "user", "content": message}]


# Room for adaptive thinking plus the answer. Thinking counts toward max_tokens,
# and at 1 500 (chat) and 1 200 (advisory) Opus 5.5 at high effort could think
# up to the ceiling and return no text at all: four empty replies in the
# testers' saved analyses, 2026-09-30 and 2026-10-11. Still far under the SDK's
# limit for a non-streaming call.
REPLY_MAX_TOKENS = 8000

# What the user sees when a reply still comes back without text. An empty
# bubble reads as being ignored; this says what happened and what to do.
EMPTY_REPLY = ("Jag fick inte ihop något svar den här gången. "
               "Skriv frågan igen, så försöker jag på nytt.")
CHANGED_NO_TEXT = "Ändringen är gjord. Kolla resultatet och skriv igen om något saknas."

# A turn is not started with less left than this: intake's usage calls of about
# 2 000 tokens took 30-41 s each (2026-10-12), and a turn that cannot finish
# only swaps our reply for a gateway page. At 8 000 tokens a turn the loop's
# turns together could otherwise outlast the platform's 300 s.
REPLY_MIN_BUDGET = 40
OUT_OF_TIME = ("Jag hann inte klart inom tidsgränsen. Kolla resultatet och skriv igen, "
               "gärna med en sak i taget.")


def turn_budget(started_at: float, where: str) -> float | None:
    """Seconds the next model call may take, or None when there is no time
    for another turn. Shared by the chat and advisory loops."""
    budget = remaining_budget(started_at)
    if budget < REPLY_MIN_BUDGET:
        logger.warning("%s: %.0fs left, no time for another turn", where, budget)
        return None
    return budget


def final_text(response, where: str, changed: bool = False) -> str:
    """The reply text of a finished turn, never empty.

    Logs the stop reason and usage when the model returned no text, so a
    recurrence shows up in the log as a cause and not as a blank bubble."""
    text = (extract_text(response) or "").strip()
    if text:
        return text
    logger.warning("%s: no text in reply (stop_reason=%s, usage=%s)", where,
                   getattr(response, "stop_reason", None), getattr(response, "usage", None))
    return CHANGED_NO_TEXT if changed else EMPTY_REPLY


def run_chat_agent(
    message: str,
    history: list[dict] | None = None,
    project: dict | None = None,
    baseline: dict | None = None,
    alternatives: dict | None = None,
    selections: dict | None = None,
    max_turns: int = 5,
    overrides: dict | None = None,
    as_built: dict | None = None,
    epd_resolver=None,
    attachments: list[dict] | None = None,
    sheet: dict | None = None,
    mode: str | None = None,
) -> dict:
    """Run chat with tool-use loop.

    `attachments` are content blocks from aida.attachments.load_blocks. They go
    first in the first user turn and stay there through the tool loop, so the
    second to fifth call of a turn read them from the prompt cache instead of
    paying for the whole PDF again.

    `sheet` is the open sheet in Chatt (§13.7), None in the other modes. With it
    the agent also gets the block tools and search_knowledge, and a changed
    sheet comes back in state_updates.

    `mode` is the browser's mode. In Uppföljning the work is done, so a hard
    choice is not questioned there (DECISIONS 33).

    Returns dict with:
      - reply: str — assistant's final text reply
      - state_updates: dict — {project?, selections?} with changed objects
      - tool_calls: list — trace of tool invocations (for debug/UI)
    """
    from aida.attachments import attach_to_messages, with_rule

    blocks = attachments or []
    client = get_client()
    history = _sanitize_history(history or [])

    # Work on copies so we can diff at the end.
    project = copy.deepcopy(project) if project else None
    baseline = copy.deepcopy(baseline) if baseline else None
    alternatives = copy.deepcopy(alternatives) if alternatives else None
    selections = copy.deepcopy(selections) if selections else {}
    overrides = copy.deepcopy(overrides) if overrides else {}
    as_built = copy.deepcopy(as_built) if as_built else {}
    # Normalizing also copies, so the caller's sheet is never written to.
    sheet = sheet_mod.normalize_sheet(sheet) if sheet is not None else None
    tools = TOOLS + sheet_mod.SHEET_TOOLS + [knowledge.SEARCH_TOOL] if sheet is not None else TOOLS
    max_tokens = REPLY_MAX_TOKENS
    if sheet is not None:
        # An answer on the sheet is several writes, and a table is long.
        max_turns, max_tokens = max_turns + sheet_mod.EXTRA_TURNS, 8000

    touched_bags: set[str] = set()
    tool_calls: list[dict] = []
    pending_actions: list[dict] = []

    asks = bool(project) and mode != "followup"
    to_ask = hard_choice.mark_from_message(project.get("components"), message) if asks else []

    state_block = _format_state(project, baseline, alternatives, selections)
    # Two blocks, the same text as one string: the prompt is the stable head and
    # carries the cache breakpoint, so it is read from cache on every turn of a
    # conversation; the state changes with every edit and comes after it.
    tail = "\n\nNUVARANDE STATE:\n" + state_block
    if sheet is not None:
        tail += "\n\n" + sheet_mod.prompt(sheet)
    system_prompt = [
        {"type": "text", "text": with_rule(SYSTEM_PROMPT, blocks), "cache_control": EPHEMERAL},
        {"type": "text", "text": tail},
    ]

    # Anthropic requires the first message to be 'user' and forbids two same-role
    # turns in a row. _sanitize_history guarantees internal alternation but not
    # the boundaries; turns_with_message handles those.
    messages: list[dict] = attach_to_messages(
        turns_with_message(history, message, keep=10), blocks)

    started_at = time.monotonic()
    out_of_time = False
    for _ in range(max_turns):
        budget = turn_budget(started_at, "chat_agent")
        if budget is None:
            out_of_time = True
            break
        # Explicit effort: on Opus 5 an omitted effort meant "high", on Opus 5.5
        # it means "medium". Kept at the level the chat was tuned on.
        try:
            response = call_model(
                client,
                model=DEFAULT_MODEL,
                timeout=budget,
                max_tokens=max_tokens,
                effort=EFFORT_HIGH,
                system=system_prompt,
                tools=tools,
                messages=messages,
            )
        except Exception:
            # Every tool turn is followed by one more model call, so an API
            # error here used to throw away edits already applied in this
            # request (Fable audit 2026-07-19, P3 #8). The first call has
            # applied nothing and still raises; after that, return what was
            # done with a plain reply, like answer_advisory does.
            if not tool_calls:
                raise
            logger.exception("chat_agent: model call failed after %d tool call(s)",
                             len(tool_calls))
            done = [c for c in tool_calls if c.get("ok")]
            reply = ("Ändringarna är gjorda, men jag kunde inte skriva klart svaret. "
                     "Kolla resultatet och skriv igen om något saknas."
                     if done else
                     "Något gick fel innan jag hann göra ändringen. Försök igen.")
            return {
                "reply": reply,
                "state_updates": _build_state_updates(
                    touched_bags, project, baseline, alternatives, selections,
                    pending_actions, overrides=overrides, as_built=as_built, sheet=sheet,
                ),
                "tool_calls": tool_calls,
            }

        if sheet_mod.cut_off(response):
            logger.warning("chat_agent: reply cut off inside a tool call")
            sheet_mod.nudge(messages)
            continue
        if response.stop_reason != "tool_use":
            if "sheet" in touched_bags and not (extract_text(response) or "").strip():
                reply = sheet_mod.DONE
            else:
                reply = final_text(response, "chat_agent", changed=bool(touched_bags))
            reply = _ask_about_hard_choices(reply, to_ask, project, baseline, overrides, touched_bags)
            return {
                "reply": reply,
                "state_updates": _build_state_updates(
                    touched_bags, project, baseline, alternatives, selections,
                    pending_actions, overrides=overrides, as_built=as_built, sheet=sheet,
                ),
                "tool_calls": tool_calls,
            }

        # Accumulate assistant turn (text + tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            # Both maps, not just HANDLERS. The as-built tools live in their own
            # registry because they take a different bag, and a dispatch that
            # only knew the first one would reject them here as unknown - before
            # ever reaching the seam that does know them.
            # A lookup, not a mutation, so it does not go through the seam.
            if block.name == "search_knowledge" and sheet is not None:
                result_text = knowledge.run_search(block.input)
                tool_calls.append({"name": block.name, "input": block.input, "ok": True})
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result_text})
                continue
            known = (block.name in _HANDLERS or block.name in _AS_BUILT_HANDLERS
                     or (sheet is not None and block.name in sheet_mod.SHEET_HANDLERS))
            if not known:
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": f"Okänt verktyg: {block.name}",
                    "is_error": True,
                })
                tool_calls.append({"name": block.name, "input": block.input, "ok": False})
                continue

            tool_input = block.input
            if block.name == "bind_epd":
                tool_input, resolve_error = _resolve_bind_input(tool_input, epd_resolver)
                if resolve_error:
                    tool_results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": resolve_error, "is_error": True,
                    })
                    tool_calls.append({"name": block.name, "input": block.input,
                                       "ok": False, "result": resolve_error})
                    continue

            try:
                # Through the shared seam, not straight to the handler: the
                # override lifecycle lives there, and a material change made by
                # the chat has to drop a stale manual figure exactly as a cell
                # edit does.
                result_text, ok, handler_touched = _run_handler(
                    block.name, tool_input, project, baseline, alternatives,
                    selections, pending_actions, overrides=overrides,
                    as_built=as_built, sheet=sheet,
                )
            except Exception as e:
                logger.exception("Tool %s failed", block.name)
                # The raw exception stays in the log. It used to go into the
                # tool result, which is returned to the browser in tool_calls
                # and which the model may quote (Fable audit 2026-07-19, P3 #3).
                result_text = (str(e) if isinstance(e, UserFacingError)
                               else f"Verktyget {block.name} misslyckades. Inget ändrades.")
                ok = False
                handler_touched = set()

            if ok:
                touched_bags |= handler_touched
                # The model heard a hard choice the patterns did not.
                if (asks and block.name == "update_component"
                        and tool_input.get("existing_condition") == bevara.MUST_BE_REPLACED
                        and not hard_choice.gives_reason(message)):
                    part = _find_component(project, tool_input.get("component_id"))
                    if part is not None and not part.get("hard_choice"):
                        part["hard_choice"] = hard_choice.SAID
                        to_ask.append(part["id"])

            tool_calls.append({
                "name": block.name,
                "input": tool_input,
                "ok": ok,
                "result": result_text,
            })
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result_text,
                **({"is_error": True} if not ok else {}),
            })

        messages.append({"role": "user", "content": tool_results})

    # Exhausted turns (or time) without a stop — force a final reply.
    if not out_of_time:
        logger.warning("chat_agent hit max_turns=%d", max_turns)
    return {
        "reply": (sheet_mod.UNFINISHED if "sheet" in touched_bags else
                  OUT_OF_TIME if out_of_time else
                  "Jag fastnade i en loop. Försök formulera om, eller använd knapparna för att köra om stegen."),
        "state_updates": _build_state_updates(
            touched_bags, project, baseline, alternatives, selections,
            pending_actions, overrides=overrides, as_built=as_built, sheet=sheet,
        ),
        "tool_calls": tool_calls,
    }
