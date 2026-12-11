"""HTML for anläggningsläget: the page at /anlaggning and the chooser block.

Kept out of web/app.py on purpose. The building page's template is not edited:
with the flag on, index() appends CHOOSER_BLOCK before </body>, and with the
flag off the page is byte for byte what it was
(scripts/test_anlaggning_byggnad_oforandrad.py).
"""

from __future__ import annotations

# Appended to the building page when the flag is on. Byggnad is the default and
# has focus, so Enter or a click on it continues exactly as before.
CHOOSER_BLOCK = r"""<!-- anlaggning:start -->
<style>
#ptChooser{position:fixed;inset:0;background:rgba(68,68,68,.45);display:none;align-items:center;justify-content:center;z-index:10000;padding:16px}
#ptChooser.open{display:flex}
#ptChooser .pt-box{background:#fff;border-radius:12px;max-width:520px;width:100%;padding:24px 24px 20px;box-shadow:0 12px 40px rgba(68,68,68,.25);font-family:'Roboto',-apple-system,sans-serif;color:#444}
#ptChooser h2{font-size:18px;font-weight:700;margin:0 0 4px}
#ptChooser p{font-size:16px;color:#444;margin:0 0 16px;line-height:1.5}
#ptChooser .pt-options{display:grid;grid-template-columns:1fr 1fr;gap:12px}
#ptChooser button.pt-opt{text-align:left;border:1px solid #D6D6D0;background:#fff;border-radius:10px;padding:14px;cursor:pointer;font-family:inherit;color:#444}
#ptChooser button.pt-opt strong{display:block;font-size:16px;font-weight:700;margin-bottom:4px}
#ptChooser button.pt-opt span{font-size:14px;color:#444;line-height:1.4}
#ptChooser button.pt-opt.default{border-color:#B5201F;box-shadow:inset 3px 0 0 #B5201F}
#ptChooser button.pt-opt:hover{background:rgba(181,32,31,.04)}
#ptChooser button.pt-opt:focus-visible{outline:2px solid #B5201F;outline-offset:2px}
@media (max-width:520px){#ptChooser .pt-options{grid-template-columns:1fr}}
</style>
<div id="ptChooser" role="dialog" aria-modal="true" aria-labelledby="ptTitle">
  <div class="pt-box">
    <h2 id="ptTitle">Vad ska du räkna på?</h2>
    <p>Välj vilken sorts projekt det är. Du kan byta senare.</p>
    <div class="pt-options">
      <button type="button" class="pt-opt default" id="ptBuilding"><strong>Byggnad</strong><span>Ombyggnad eller renovering av ett hus, som förut.</span></button>
      <button type="button" class="pt-opt" id="ptInfra"><strong>Anläggning</strong><span>Gata, gång- och cykelväg, VA eller park. Räknas som mark och infras klimatkalkyl.</span></button>
    </div>
  </div>
</div>
<script>
(function(){
  var box=document.getElementById('ptChooser');
  function open(){box.classList.add('open');document.getElementById('ptBuilding').focus();}
  function close(){box.classList.remove('open');}
  document.getElementById('ptBuilding').onclick=close;
  document.getElementById('ptInfra').onclick=function(){location.href='/anlaggning';};
  box.addEventListener('keydown',function(e){if(e.key==='Escape')close();});
  if(typeof window.createNewProject==='function'){
    var orig=window.createNewProject;
    // Only the user's own "Nytt projekt" (called without arguments), and only
    // once the building flow really reset: not after a cancelled confirm, not
    // when the page itself starts a new project after a deletion.
    window.createNewProject=async function(){
      var userClick=!arguments.length;
      var r=await orig.apply(this,arguments);
      if(userClick&&(typeof state==='undefined'||!state.project))open();
      return r;
    };
  }
  // First visit in the session: ask once. If the welcome dialog is up, wait
  // until it is closed instead of stacking a second dialog on top of it.
  var pending=new URLSearchParams(location.search).get('typ')!=='byggnad'&&!sessionStorage.getItem('aidaPtChosen');
  function openPending(){if(!pending)return;pending=false;sessionStorage.setItem('aidaPtChosen','1');open();}
  if(typeof window.closeWelcome==='function'){
    var origClose=window.closeWelcome;
    window.closeWelcome=function(){try{return origClose.apply(this,arguments);}finally{var w=document.getElementById('welcomeModal');if(!w||w.style.display!=='flex')openPending();}};
  }
  window.addEventListener('load',function(){setTimeout(function(){var w=document.getElementById('welcomeModal');if(w&&w.style.display==='flex')return;openPending();},400);});
  if(typeof window.openWelcome==='function'){var origOpen=window.openWelcome;window.openWelcome=function(){if(box.classList.contains('open')){close();pending=true;}return origOpen.apply(this,arguments);};}
})();
</script>
<!-- anlaggning:slut -->"""


PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="sv">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Aida | Klimatkalkyl för anläggning</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap" rel="stylesheet">
{% if has_supabase %}<script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.117.2/dist/umd/supabase.min.js" integrity="sha384-WgXwGL6fUsYJWNaKJgVbrJKGRQwc1vieh2oy4kw9nXqpNDz3tdSsqEYUgeHD/NuF" crossorigin="anonymous"></script>{% endif %}
<style>
/* Grafisk handbok 2026, skärmpaletten (s. 46): the same tokens as the building page. */
:root{--kk-gold:#FFCC01;--kk-gold-light:#FFF186;--kk-red-orange:#E84E0D;--kk-dark-red:#B5201F;--kk-burgundy:#890200;--kk-cream:#FFF9DE;
--kk-warm-bg:#FFFDF3;--kk-charcoal:#444444;--kk-text:#444444;--kk-gray-50:#FFFDF3;--kk-gray-100:#F6F6F2;--kk-gray-200:#E6E6E0;--kk-gray-300:#D6D6D0;
--kk-gray-400:#ACACA0;--kk-gray-500:#444444;--kk-red-pale:rgba(181,32,31,.04);--a13:#B5201F;--a4:#EF7D00;--a5:#FFCC01;--sink:#444444}
*{box-sizing:border-box}
body{margin:0;font-family:'Roboto',Arial,-apple-system,BlinkMacSystemFont,sans-serif;background:var(--kk-warm-bg);color:var(--kk-text);font-size:16px;line-height:1.5}
.topbar{background:#fff;height:56px;display:flex;align-items:center;justify-content:space-between;padding:0 24px;border-bottom:3px solid var(--kk-gold-light)}
.logo{display:flex;align-items:center;gap:10px;color:var(--kk-charcoal);text-decoration:none}
.logo svg{width:28px;height:28px;color:var(--kk-red-orange)}
.logo span{font-size:16px;font-weight:700;letter-spacing:.5px}
.logo em{font-style:normal;font-weight:400;color:var(--kk-gray-500);font-size:14px;letter-spacing:0}
.pill{display:inline-flex;align-items:center;height:28px;padding:0 12px;border:1px solid var(--kk-gray-200);border-radius:100px;font-size:12px;font-weight:500;color:var(--kk-gray-500);text-decoration:none;background:#fff;cursor:pointer;font-family:inherit}
.pill:hover{border-color:var(--kk-gray-300);color:var(--kk-charcoal)}
main{max-width:1120px;margin:0 auto;padding:24px 24px 64px}
h1{font-size:24px;font-weight:700;letter-spacing:-.3px;margin:8px 0 4px;color:var(--kk-charcoal)}
.lead{color:var(--kk-gray-500);margin:0 0 24px;max-width:70ch}
section.step{background:#fff;border:1px solid var(--kk-gray-200);border-radius:10px;padding:20px 22px;margin-bottom:16px}
section.step h2{font-size:18px;font-weight:700;margin:0 0 4px;color:var(--kk-charcoal);display:flex;gap:10px;align-items:baseline}
section.step h2 .n{display:inline-flex;width:22px;height:22px;border-radius:50%;background:var(--kk-gray-100);color:var(--kk-gray-500);font-size:12px;align-items:center;justify-content:center;flex:none}
.hint{color:var(--kk-gray-500);font-size:16px;margin:0 0 12px;max-width:75ch}
textarea{width:100%;min-height:120px;border:1px solid var(--kk-gray-200);border-radius:8px;padding:10px 12px;font:inherit;font-size:16px;resize:vertical}
textarea:focus,input:focus,select:focus{outline:2px solid var(--kk-dark-red);outline-offset:1px}
.btn{padding:9px 18px;background:var(--kk-dark-red);color:#fff;border:none;border-radius:5px;cursor:pointer;font-size:16px;font-weight:600;font-family:inherit}
.btn:hover{background:var(--kk-burgundy)}.btn:disabled{opacity:.4;cursor:not-allowed}
.btn.sec{background:#fff;color:var(--kk-charcoal);box-shadow:inset 0 0 0 1px var(--kk-gray-400)}.btn.sec:hover{background:var(--kk-gray-100)}
.row-actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
.status{font-size:14px;color:var(--kk-gray-500)}.status.err{color:var(--kk-dark-red)}
table.calc{width:100%;border-collapse:collapse;font-size:14px}
table.calc th{text-align:left;font-weight:500;color:var(--kk-gray-500);font-size:12px;padding:6px 8px;border-bottom:1px solid var(--kk-gray-200)}
table.calc td{padding:6px 8px;border-bottom:1px solid var(--kk-gray-100);vertical-align:top}
table.calc td.num,table.calc th.num{text-align:right;white-space:nowrap}
table.calc input{width:96px;padding:4px 6px;border:1px solid var(--kk-gray-200);border-radius:6px;font:inherit;font-size:14px;text-align:right}
table.calc input.km{width:70px}
table.calc select{font:inherit;font-size:14px;padding:3px 4px;border:1px solid var(--kk-gray-200);border-radius:6px}
.cat{display:block;color:var(--kk-gray-500);font-size:12px}
.badge{display:inline-block;font-size:12px;border-radius:100px;padding:1px 8px;margin-top:3px;cursor:default}
.badge.user{background:var(--kk-cream);color:var(--kk-text)}
.badge.ai{background:var(--kk-gray-100);color:var(--kk-gray-500)}
.badge.warn{background:rgba(232,78,13,.12);color:var(--kk-text)}
.quote{display:block;color:var(--kk-gray-500);font-size:12px;border-left:2px solid var(--kk-gray-300);padding-left:8px;margin-top:4px;max-width:46ch}
.x{background:none;border:none;color:var(--kk-gray-500);cursor:pointer;font-size:16px;line-height:1;padding:2px 6px;border-radius:4px}
.x:hover{color:var(--kk-dark-red);background:var(--kk-red-pale)}
.add{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}
.add select{max-width:420px;min-width:0;flex:1 1 220px;width:100%;font:inherit;font-size:14px;padding:6px;border:1px solid var(--kk-gray-200);border-radius:8px}
.measures{display:grid;gap:8px}
.measure{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--kk-gray-200);border-radius:8px;padding:10px 12px}
.measure.ai{box-shadow:inset 3px 0 0 var(--kk-dark-red)}
.measure input{margin-top:3px}
.measure strong{font-weight:500}
.measure .why{display:block;color:var(--kk-gray-500);font-size:14px}
.measure ul{margin:6px 0 0 18px;padding:0;color:var(--kk-gray-500);font-size:14px}
.case{background:var(--kk-gray-50)}
details summary{cursor:pointer;color:var(--kk-gray-500);font-size:14px;margin-top:8px}
.result-head{display:flex;gap:12px 32px;flex-wrap:wrap;align-items:flex-end;margin:4px 0 18px}
.big{font-size:34px;font-weight:300;letter-spacing:-.5px;color:var(--kk-charcoal);line-height:1.1}
.big small{font-size:14px;color:var(--kk-gray-500);font-weight:400;letter-spacing:0;display:block}
.bars{display:grid;gap:10px;margin-bottom:12px}
.bar-row{display:grid;grid-template-columns:150px 1fr 90px;gap:12px;align-items:center;font-size:14px}
.bar{height:22px;background:var(--kk-gray-100);border-radius:4px;display:flex;overflow:hidden}
.bar i{display:block;height:100%}
.legend{display:flex;gap:16px;font-size:12px;color:var(--kk-gray-500);flex-wrap:wrap}
.legend b{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.note{border-left:3px solid var(--kk-gold);background:var(--kk-cream);padding:10px 12px;border-radius:0 8px 8px 0;font-size:16px;margin-top:14px}
.note ul{margin:6px 0 0 18px;padding:0}
.gate{max-width:520px;margin:80px auto;background:#fff;border:1px solid var(--kk-gray-200);border-radius:10px;padding:24px;text-align:center}
@media (max-width:720px){main{padding:16px 12px 48px}section.step{padding:16px 14px}.topbar{padding:0 12px}.topbar .pill{padding:0 9px;font-size:12px}.bar-row{grid-template-columns:90px 1fr 64px}.wrap{overflow-x:auto}
table.calc.rows thead{display:none}table.calc.rows tr{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:flex-end;padding:10px 0;border-bottom:1px solid var(--kk-gray-200)}
table.calc.rows td{border:none;padding:0}table.calc.rows td:first-child{flex-basis:100%}table.calc.rows td:empty{display:none}table.calc.rows td.del{margin-left:auto}
table.calc.rows td[data-label]::before{content:attr(data-label);display:block;font-size:12px;color:var(--kk-gray-500);text-align:left}.quote{max-width:none}table.calc th.num,table.calc:not(.rows) td.num{white-space:normal}table.calc:not(.rows) td,table.calc:not(.rows) th{padding:6px 4px}}
@media (prefers-reduced-motion:no-preference){.bar i{transition:width .35s ease}}
</style>
</head>
<body>
<header class="topbar">
  <a class="logo" href="/?typ=byggnad" title="Till Aida för byggnader">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="12" cy="12" r="5"/><path d="M12 1v3M12 20v3M1 12h3M20 12h3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/></svg>
    <span>Aida <em>anläggning</em></span>
  </a>
  <div style="display:flex;gap:8px"><button class="pill" type="button" id="resetBtn">Nytt projekt</button><a class="pill" href="/?typ=byggnad">Byt till byggnad</a></div>
</header>
<div id="gate" class="gate" style="display:none"><p>Logga in i Aida först, sedan kan du räkna på anläggning.</p><a class="btn" href="/?typ=byggnad" style="text-decoration:none;display:inline-block">Till inloggningen</a></div>
<main id="app">
  <h1>Klimatkalkyl för anläggningsprojekt</h1>
  <p class="lead">Räkna klimatpåverkan för gata, gång- och cykelväg, VA eller park på samma sätt som mark och infras beräkningsverktyg: en referenskalkyl för hur projektet byggs som vanligt, och en klimatförbättrad kalkyl. Aida föreslår mängder och åtgärder. Själva uträkningen är vanlig kod, med faktorerna från Trafikverkets klimatkalkyl och miljödeklarationer.</p>

  <section class="step">
    <h2><span class="n">1</span>Beskriv projektet</h2>
    <p class="hint">Skriv vad som ska byggas, med de mängder du har: längder, bredder, ytor, antal brunnar, rör och stolpar. Klistra gärna in mängdförteckningen.</p>
    <textarea id="desc" placeholder="Till exempel: Ny gång- och cykelväg, 500 meter lång och 3 meter bred, med ABT 40 mm på AG 60 mm. Kantsten av betong på ena sidan. Dagvatten med sex brunnar och 120 meter betongrör 500. Femton belysningsstolpar."></textarea>
    <div class="row-actions"><button class="btn" id="proposeBtn" type="button">Föreslå mängder</button><span class="status" id="proposeStatus" aria-live="polite"></span></div>
    <div id="questions"></div>
  </section>

  <section class="step">
    <h2><span class="n">2</span>Referenskalkyl</h2>
    <p class="hint">Så här byggs projektet om inga särskilda klimatåtgärder görs. Ändra mängderna, ta bort rader eller lägg till egna. Transportavståndet kan du ändra om du vet var materialet kommer ifrån.</p>
    <div class="wrap"><table class="calc" id="refTable"></table></div>
    <div class="add"><select id="refAdd" aria-label="Lägg till post i referenskalkylen"></select><button class="btn sec" type="button" id="refAddBtn">Lägg till rad</button></div>
  </section>

  <section class="step">
    <h2><span class="n">3</span>Åtgärder</h2>
    <p class="hint">Välj åtgärder att prova. Aida lägger in dem i den klimatförbättrade kalkylen, där du sedan kan justera varje rad. Fallstudierna är underlag ur mark och infras verktyg och räknas inte in av sig själva.</p>
    <div class="measures" id="measures"></div>
    <div class="row-actions"><button class="btn" id="applyBtn" type="button">Skapa klimatförbättrad kalkyl</button><span class="status" id="applyStatus" aria-live="polite"></span></div>
    <h3 style="font-size:16px;font-weight:700;margin:20px 0 6px">Klimatförbättrad kalkyl</h3>
    <div class="wrap"><table class="calc" id="impTable"></table></div>
    <div class="add"><select id="impAdd" aria-label="Lägg till post i den klimatförbättrade kalkylen"></select><button class="btn sec" type="button" id="impAddBtn">Lägg till rad</button></div>
  </section>

  <section class="step">
    <h2><span class="n">4</span>Resultat</h2>
    <div id="result"><p class="hint">Resultatet visas här när referenskalkylen har minst en rad.</p></div>
  </section>
</main>
<script>
const SUPABASE_URL = {{ supabase_url|tojson }};
const SUPABASE_ANON_KEY = {{ supabase_anon_key|tojson }};
let sb = null;
if (SUPABASE_URL && window.supabase) sb = window.supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY);
async function api(url, body) {
  const headers = {'Content-Type': 'application/json'};
  if (sb) { const s = await sb.auth.getSession(); if (s.data.session) headers['Authorization'] = 'Bearer ' + s.data.session.access_token; }
  const r = await fetch(url, body === undefined ? {headers} : {method: 'POST', headers, body: JSON.stringify(body)});
  let j; try { j = await r.json(); } catch (e) { j = {error: r.status >= 500 ? 'Serverfel (' + r.status + '). Försök igen om en stund.' : 'Oväntat svar från servern.'}; }
  if (!r.ok) throw new Error(j.error || ('Fel ' + r.status));
  return j;
}
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (x, d, min) => (x == null || isNaN(x)) ? '' : Number(x).toLocaleString('sv-SE', {maximumFractionDigits: d == null ? 1 : d, minimumFractionDigits: min || 0});
const KEY = 'aida-anlaggning-v1';
let CAT = null, BY = {}, MEAS = {};
let S = {desc: '', ref: [], imp: [], proposed: [], chosen: [], questions: [], missing: [], dropped: null};
function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} }
function load() { try { const s = JSON.parse(localStorage.getItem(KEY) || 'null'); if (s) S = Object.assign(S, s); } catch (e) {} }
const FUEL = {diesel: 'Diesel', hvo: 'HVO', el: 'El'};

function options(sel, refOnly) {
  const groups = {};
  CAT.poster.filter(p => p.slag !== 'kolsänka' || !refOnly).forEach(p => { (groups[p.kategori || 'Övrigt'] = groups[p.kategori || 'Övrigt'] || []).push(p); });
  let h = '<option value="">Välj en post …</option>';
  Object.keys(groups).sort((a, b) => a.localeCompare(b, 'sv')).forEach(g => {
    h += '<optgroup label="' + esc(g) + '">';
    groups[g].sort((a, b) => (b.i_referens - a.i_referens) || a.namn.localeCompare(b.namn, 'sv')).forEach(p => {
      h += '<option value="' + esc(p.id) + '">' + esc(p.namn) + ' (' + esc(p.enhet) + ')' + (refOnly && !p.i_referens ? ' · klimatförbättrad' : '') + '</option>';
    });
    h += '</optgroup>';
  });
  sel.innerHTML = h;
}

function badge(line) {
  if (line.origin === 'ai') return '<span class="badge ai" title="Aidas förslag">Aida föreslog</span>' + (line.source ? '<span class="quote">' + esc(line.source) + '</span>' : '');
  if (line.origin === 'measure') return '<span class="badge ai">' + esc(line.note || 'Åtgärd') + '</span>';
  return '<span class="badge user">Du angav</span>';
}

function table(id, rows, side, res) {
  const t = document.getElementById(id);
  if (!rows.length) { t.innerHTML = '<tr><td class="status">Inga rader än.</td></tr>'; return; }
  t.classList.add('rows');
  let h = '<thead><tr><th>Post</th><th class="num">Mängd</th><th>Enhet</th><th class="num">Transport, km</th>' + (side === 'imp' ? '<th class="num">Eget värde A1-A3</th>' : '') + '<th>Drivmedel</th><th class="num">kg CO2e</th><th></th></tr></thead><tbody>';
  rows.forEach((l, i) => {
    const p = BY[l.item_id]; if (!p) return;
    const r = res && res.rader && res.rader[i];
    const mach = p.slag === 'maskin';
    h += '<tr><td>' + esc(p.namn) + '<span class="cat">' + esc(p.kategori) + '</span>' + badge(l) + (p.osäker ? '<span class="badge warn" title="' + esc(p.osäker) + '">Osäkert värde</span>' : '') + '</td>';
    h += '<td class="num" data-label="Mängd"><input inputmode="decimal" data-s="' + side + '" data-i="' + i + '" data-f="quantity" value="' + esc(l.quantity) + '" aria-label="Mängd för ' + esc(p.namn) + '"></td><td data-label="Enhet">' + esc(p.enhet) + '</td>';
    h += '<td class="num"' + (mach ? '>' : ' data-label="Transport, km">') + (mach ? '' : '<input class="km" inputmode="decimal" data-s="' + side + '" data-i="' + i + '" data-f="transport_km" value="' + esc(l.transport_km == null ? '' : l.transport_km) + '" placeholder="' + esc(p.transport_km) + '" aria-label="Eget transportavstånd">') + '</td>';
    if (side === 'imp') h += '<td class="num"' + (mach ? '>' : ' data-label="Eget värde A1-A3">') + (mach ? '' : '<input class="km" inputmode="decimal" data-s="imp" data-i="' + i + '" data-f="own_a1a3" value="' + esc(l.own_a1a3 == null ? '' : l.own_a1a3) + '" placeholder="' + esc(fmt(p.a1a3_kg_per_enhet, 3)) + '" aria-label="Eget värde per enhet, till exempel 0 för återbrukat">') + '</td>';
    h += '<td' + (mach ? ' data-label="Drivmedel">' : '>') + (mach ? '<select data-s="' + side + '" data-i="' + i + '" data-f="fuel">' + p.drivmedel.map(f => '<option value="' + f + '"' + ((l.fuel || 'diesel') === f ? ' selected' : '') + '>' + FUEL[f] + '</option>').join('') + '</select>' : '') + '</td>';
    h += '<td class="num"' + (r ? ' data-label="kg CO2e"' : '') + '>' + (r ? fmt(r.total_kg, 0) : '') + '</td><td class="del"><button class="x" type="button" data-del="' + side + '" data-i="' + i + '" aria-label="Ta bort ' + esc(p.namn) + '">×</button></td></tr>';
  });
  t.innerHTML = h + '</tbody>';
}

function renderMeasures() {
  const box = document.getElementById('measures');
  const prop = {}; S.proposed.forEach(m => prop[m.id] = m.varför);
  const ids = new Set(S.ref.map(l => l.item_id));
  const relevant = CAT.åtgärder.filter(m => m.typ === 'fallstudie' || prop[m.id] !== undefined ||
    (m.typ === 'byt_post' && m.byten.some(b => ids.has(b.från))) || (m.typ === 'drivmedel' && ids.has(m.maskin)));
  if (!relevant.length) { box.innerHTML = '<p class="status">Åtgärderna visas när referenskalkylen har rader de gäller.</p>'; return; }
  relevant.sort((a, b) => (prop[b.id] !== undefined) - (prop[a.id] !== undefined) || (a.typ === 'fallstudie') - (b.typ === 'fallstudie'));
  box.innerHTML = relevant.map(m => {
    const ai = prop[m.id] !== undefined;
    if (m.typ === 'fallstudie') return '<div class="measure case' + (ai ? ' ai' : '') + '"><div><strong>' + esc(m.titel) + '</strong><span class="why">' + esc(ai ? 'Aida: ' + prop[m.id] : m.beskrivning) + '</span><details><summary>Fallstudien i siffror</summary><ul>' + m.underlag.map(u => '<li>' + esc(u) + '</li>').join('') + '</ul><p class="hint" style="margin:6px 0 0">' + esc(m.så_räknas_det) + ' Källa: ' + esc(m.källa) + '.</p></details></div></div>';
    return '<label class="measure' + (ai ? ' ai' : '') + '"><input type="checkbox" data-m="' + esc(m.id) + '"' + (S.chosen.includes(m.id) ? ' checked' : '') + '><div><strong>' + esc(m.titel) + '</strong><span class="why">' + esc(ai ? 'Aida: ' + prop[m.id] : m.beskrivning) + '</span></div></label>';
  }).join('');
}

function renderQuestions() {
  const q = document.getElementById('questions');
  let h = '';
  if (S.questions.length) h += '<div class="note"><strong>Aida undrar</strong><ul>' + S.questions.map(x => '<li>' + esc(x) + '</li>').join('') + '</ul></div>';
  if (S.missing.length) h += '<div class="note"><strong>Finns inte i katalogen</strong> och räknas inte: <ul>' + S.missing.map(x => '<li>' + esc(x) + '</li>').join('') + '</ul></div>';
  q.innerHTML = h;
}

let lastResult = null, calcTimer = null;
function renderAll() { table('refTable', S.ref, 'ref', lastResult && lastResult.referens); table('impTable', S.imp, 'imp', lastResult && lastResult.förbättrad); renderMeasures(); renderQuestions(); }

function payload(rows) { return rows.map(l => ({item_id: l.item_id, quantity: l.quantity, transport_km: l.transport_km, own_a1a3: l.own_a1a3, fuel: l.fuel, note: l.note, source: l.source})); }

async function recalc() {
  const box = document.getElementById('result');
  if (!S.ref.length) { lastResult = null; box.innerHTML = '<p class="hint">Resultatet visas här när referenskalkylen har minst en rad.</p>'; renderAll(); return; }
  try { lastResult = await api('/api/anlaggning/berakna', {referens: payload(S.ref), förbättrad: payload(S.imp)}); }
  catch (e) { box.innerHTML = '<p class="status err">' + esc(e.message) + '</p>'; return; }
  renderAll(); renderResult();
}
function schedule() { save(); clearTimeout(calcTimer); calcTimer = setTimeout(recalc, 350); }

function bar(sc, max) {
  const w = v => (max > 0 ? Math.max(0, v) / max * 100 : 0).toFixed(2) + '%';
  return '<div class="bar"><i style="width:' + w(sc.a1a3_kg) + ';background:var(--a13)"></i><i style="width:' + w(sc.a4_kg) + ';background:var(--a4)"></i><i style="width:' + w(sc.a5_kg) + ';background:var(--a5)"></i></div>';
}
function renderResult() {
  const R = lastResult, r = R.referens, i = R.förbättrad, box = document.getElementById('result');
  const max = Math.max(r.total_kg, i.total_kg);
  const pct = R.skillnad_procent;
  let h = '<div class="result-head"><div class="big">' + (pct == null ? '–' : (pct <= 0 ? '−' : '+') + fmt(Math.abs(pct), 0) + ' %') + '<small>' + (pct == null ? 'Ingen referens att jämföra med' : (pct <= 0 ? 'lägre klimatpåverkan än referensen' : 'högre klimatpåverkan än referensen')) + '</small></div>';
  h += '<div class="big">' + fmt(Math.abs(R.skillnad_kg) / 1000, 1) + ' ton<small>CO2e ' + (R.skillnad_kg <= 0 ? 'mindre' : 'mer') + (R.skillnad_kg < 0 ? ', som ' + fmt(R.motsvarar_svenskars_årsutsläpp, 1) + ' svenskars utsläpp på ett år' : '') + '</small></div></div>';
  h += '<div class="bars"><div class="bar-row"><span>Referens</span>' + bar(r, max) + '<span class="num">' + fmt(r.total_kg / 1000, 1) + ' ton</span></div>';
  h += '<div class="bar-row"><span>Klimatförbättrad</span>' + bar(i, max) + '<span class="num">' + fmt(i.total_kg / 1000, 1) + ' ton</span></div></div>';
  h += '<div class="legend"><span><b style="background:var(--a13)"></b>Tillverkning (A1-A3)</span><span><b style="background:var(--a4)"></b>Transport till bygget (A4)</span><span><b style="background:var(--a5)"></b>Arbetsmaskiner (A5)</span></div>';
  const cats = Array.from(new Set(Object.keys(r.per_kategori).concat(Object.keys(i.per_kategori))));
  h += '<details open><summary>Per materialkategori</summary><div class="wrap"><table class="calc"><thead><tr><th>Kategori</th><th class="num">Referens, ton</th><th class="num">Klimatförbättrad, ton</th></tr></thead><tbody>' +
    cats.map(c => '<tr><td>' + esc(c) + '</td><td class="num">' + fmt((r.per_kategori[c] || 0) / 1000, 2, 2) + '</td><td class="num">' + fmt((i.per_kategori[c] || 0) / 1000, 2, 2) + '</td></tr>').join('') +
    '<tr><td>A1-A3 / A4 / A5</td><td class="num">' + [r.a1a3_kg, r.a4_kg, r.a5_kg].map(v => fmt(v / 1000, 1)).join(' / ') + '</td><td class="num">' + [i.a1a3_kg, i.a4_kg, i.a5_kg].map(v => fmt(v / 1000, 1)).join(' / ') + '</td></tr></tbody></table></div></details>';
  if (i.kolsänkor_kg) h += '<div class="note">Kolsänkor (biokol) lagrar ' + fmt(-i.kolsänkor_kg / 1000, 1) + ' ton CO2e. De redovisas för sig och är inte avdragna från resultatet, som i mark och infras verktyg.</div>';
  const unsure = i.rader.concat(r.rader).filter(x => x.osäker);
  if (unsure.length) h += '<div class="note">' + esc(unsure[0].namn) + ' har ett osäkert värde i Excel-filen: ' + esc(unsure[0].osäker) + '</div>';
  h += '<details><summary>Källor för varje rad</summary><ul style="font-size:14px;color:var(--kk-gray-500)">' +
    Array.from(new Map(r.rader.concat(i.rader).map(x => [x.item_id, x])).values()).map(x => '<li>' + esc(x.namn) + ': ' + x.källor.map(k => esc(k.källa) + ' (' + esc(k.år) + ')').join('; ') + '</li>').join('') + '</ul></details>';
  h += '<details><summary>Så skiljer sig Aida från Excel-verktyget</summary><ul style="font-size:14px">' + R.skillnader_mot_excel.map(d => '<li><strong style="font-weight:500">' + esc(d.titel) + '.</strong> ' + esc(d.excel) + ' ' + esc(d.aida) + '</li>').join('') + '</ul></details>';
  h += '<div class="row-actions"><button class="btn sec" type="button" id="csvBtn">Ladda ner som CSV</button></div>';
  box.innerHTML = h;
  document.getElementById('csvBtn').onclick = csv;
}

function csv() {
  const R = lastResult; const lines = [['Kalkyl', 'Kategori', 'Post', 'Mängd', 'Enhet', 'Transport km', 'Drivmedel', 'A1-A3 kg', 'A4 kg', 'A5 kg', 'Totalt kg', 'Underlag']];
  [['Referens', R.referens], ['Klimatförbättrad', R.förbättrad]].forEach(([n, sc]) => sc.rader.forEach(x => lines.push([n, x.kategori, x.namn, x.mängd, x.enhet, x.transport_km == null ? '' : x.transport_km, x.drivmedel || '', x.a1a3_kg.toFixed(1), x.a4_kg.toFixed(1), x.a5_kg.toFixed(1), x.total_kg.toFixed(1), x.underlag || ''])));
  // A cell starting with = + @ or a dash before text is a formula in Excel; the text comes from the model.
  const cell = v => { let t = String(v); if (/^[=+@]|^-(?![\d.,])/.test(t)) t = "'" + t; return '"' + t.replace(/"/g, '""') + '"'; };
  const body = lines.map(l => l.map(cell).join(';')).join('\r\n');
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(['﻿' + body], {type: 'text/csv'})); a.download = 'aida-anlaggning.csv'; a.click();
}

function num(v) { if (v === '' || v == null) return null; const x = parseFloat(String(v).replace(/\s/g, '').replace(',', '.')); return isNaN(x) ? v : x; }

document.addEventListener('input', e => {
  const el = e.target; if (!el.dataset || !el.dataset.s || !el.dataset.f) return;
  const rows = el.dataset.s === 'ref' ? S.ref : S.imp, l = rows[+el.dataset.i]; if (!l) return;
  if (el.dataset.f === 'fuel') l.fuel = el.value; else l[el.dataset.f] = el.dataset.f === 'quantity' ? (num(el.value) == null ? 0 : num(el.value)) : num(el.value);
  if (el.dataset.f === 'quantity') l.origin = l.origin === 'ai' ? 'ai' : l.origin;
  schedule();
});
document.addEventListener('change', e => { const el = e.target; if (el.dataset && el.dataset.f === 'fuel') { const rows = el.dataset.s === 'ref' ? S.ref : S.imp; rows[+el.dataset.i].fuel = el.value; schedule(); } if (el.dataset && el.dataset.m) { const id = el.dataset.m; S.chosen = el.checked ? S.chosen.concat([id]) : S.chosen.filter(x => x !== id); save(); } });
document.addEventListener('click', e => { const b = e.target.closest('[data-del]'); if (!b) return; const rows = b.dataset.del === 'ref' ? S.ref : S.imp; rows.splice(+b.dataset.i, 1); renderAll(); schedule(); });

function addRow(side) {
  const sel = document.getElementById(side + 'Add'); if (!sel.value) return;
  (side === 'ref' ? S.ref : S.imp).push({item_id: sel.value, quantity: 0, origin: 'user'}); sel.value = ''; renderAll(); schedule();
}
document.getElementById('refAddBtn').onclick = () => addRow('ref');
document.getElementById('impAddBtn').onclick = () => addRow('imp');
document.getElementById('desc').addEventListener('input', e => { S.desc = e.target.value; save(); });
document.getElementById('resetBtn').onclick = () => { if (!confirm('Börja om med ett tomt projekt? Det du har här tas bort.')) return; localStorage.removeItem(KEY); location.reload(); };

document.getElementById('proposeBtn').onclick = async () => {
  const st = document.getElementById('proposeStatus'), btn = document.getElementById('proposeBtn');
  if (!S.desc.trim()) { st.className = 'status err'; st.textContent = 'Skriv en beskrivning först.'; return; }
  btn.disabled = true; st.className = 'status'; st.textContent = 'Aida läser beskrivningen. Det tar ungefär en halv minut.';
  try {
    const p = await api('/api/anlaggning/forslag', {beskrivning: S.desc});
    S.ref = p.rader.map(r => ({item_id: r.item_id, quantity: r.quantity, source: r.source, origin: 'ai'}));
    S.proposed = p.åtgärder; S.chosen = p.åtgärder.map(m => m.id).filter(id => (MEAS[id] || {}).typ !== 'fallstudie');
    S.questions = p.frågor; S.missing = p.saknas; S.imp = [];
    const dropped = p.bortsorterat.rader.length;
    st.textContent = p.rader.length + ' rader föreslagna' + (dropped ? ', ' + dropped + ' sorterades bort för att de inte fanns i katalogen' : '') + '. Granska mängderna nedan.';
    save(); renderAll(); await applyMeasures();
  } catch (e) { st.className = 'status err'; st.textContent = e.message; }
  btn.disabled = false;
};

async function applyMeasures() {
  const st = document.getElementById('applyStatus');
  if (!S.ref.length) { st.className = 'status err'; st.textContent = 'Referenskalkylen är tom.'; return; }
  try {
    const r = await api('/api/anlaggning/atgarder', {referens: payload(S.ref), åtgärder: S.chosen});
    S.imp = r.rader.map((l, i) => Object.assign({}, l, {origin: (l.note ? 'measure' : (S.ref[i] || {}).origin || 'user')}));
    st.className = 'status'; st.textContent = r.tillämpade.length ? r.tillämpade.length + ' åtgärder inlagda.' : 'Inga byten gjorda: den förbättrade kalkylen är en kopia av referensen.';
    save(); schedule();
  } catch (e) { st.className = 'status err'; st.textContent = e.message; }
}
document.getElementById('applyBtn').onclick = applyMeasures;

(async function init() {
  if (sb) { const s = await sb.auth.getSession(); if (!s.data.session) { document.getElementById('app').style.display = 'none'; document.getElementById('gate').style.display = 'block'; return; } }
  try { CAT = await api('/api/anlaggning/katalog'); } catch (e) { document.getElementById('result').innerHTML = '<p class="status err">' + esc(e.message) + '</p>'; return; }
  CAT.poster.forEach(p => BY[p.id] = p); CAT.åtgärder.forEach(m => MEAS[m.id] = m);
  options(document.getElementById('refAdd'), true); options(document.getElementById('impAdd'), false);
  load(); S.ref = S.ref.filter(l => BY[l.item_id]); S.imp = S.imp.filter(l => BY[l.item_id]); S.chosen = S.chosen.filter(id => MEAS[id]);
  document.getElementById('desc').value = S.desc || '';
  renderAll(); if (S.ref.length) recalc();
})();
</script>
</body>
</html>"""
