"""Routes for anläggningsläget, registered on the Flask app by register().

Every route answers 404 unless the flag is on (flag.enabled(), read per
request). Auth and rate limits are the building flow's own decorators, passed
in so this module does not import web.app (which imports it).
"""

from __future__ import annotations

import logging

from flask import abort, jsonify, render_template_string, request

from aida.anlaggning import calc, catalog, flag, measures, page

logger = logging.getLogger(__name__)


def add_chooser(html: str) -> str:
    """The building page with the project-type chooser appended before </body>.
    Only called with the flag on; the page itself is not edited."""
    head, sep, tail = html.rpartition("</body>")
    if not sep:
        return html
    return head + page.CHOOSER_BLOCK + sep + tail


def register(app, *, require_auth, rate_limited, step_failed, timeout_errors, supabase) -> None:
    def gated(f):
        def inner(*args, **kwargs):
            if not flag.enabled():
                abort(404)
            return f(*args, **kwargs)
        inner.__name__ = f.__name__
        return inner

    @app.before_request
    def anlaggning_hidden_when_off():
        # Runs before Flask raises its routing errors, so with the flag off a
        # GET on a POST-only route is a 404 too, not a 405 that shows it exists.
        path = request.path
        if (path == "/anlaggning" or path.startswith("/api/anlaggning/")) and not flag.enabled():
            abort(404)

    @app.route("/anlaggning")
    @gated
    def anlaggning_page():
        url, key = supabase()
        return render_template_string(page.PAGE_TEMPLATE, supabase_url=url, supabase_anon_key=key,
                                      has_supabase=bool(url))

    @app.route("/api/anlaggning/katalog")
    @gated
    @require_auth
    def anlaggning_katalog():
        return jsonify(catalog.public_catalog())

    @app.route("/api/anlaggning/berakna", methods=["POST"])
    @gated
    @require_auth
    def anlaggning_berakna():
        data = request.get_json(silent=True) or {}
        try:
            ref = calc.lines_from(data.get("referens"))
            imp = calc.lines_from(data.get("förbättrad"))
            return jsonify(calc.compare(ref, imp))
        except calc.CalcError as e:
            return jsonify({"error": str(e)}), 400

    @app.route("/api/anlaggning/atgarder", methods=["POST"])
    @gated
    @require_auth
    def anlaggning_atgarder():
        data = request.get_json(silent=True) or {}
        try:
            ref = calc.lines_from(data.get("referens"))
            ids = data.get("åtgärder") or []
            if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                raise calc.CalcError("Åtgärderna måste vara en lista med id.")
            out = measures.apply(ref, ids)
            out["rader"] = [line.__dict__ for line in out["rader"]]
            return jsonify(out)
        except calc.CalcError as e:
            return jsonify({"error": str(e)}), 400

    @app.route("/api/anlaggning/forslag", methods=["POST"])
    @gated
    @require_auth
    @rate_limited
    def anlaggning_forslag():
        from aida.anlaggning import proposer

        data = request.get_json(silent=True) or {}
        text = str(data.get("beskrivning") or "").strip()
        if not text:
            return jsonify({"error": "Beskrivning saknas"}), 400
        try:
            return jsonify(proposer.propose(text))
        except timeout_errors:
            return jsonify({"error": "Förslaget tog för lång tid. Försök igen, eller korta beskrivningen."}), 504
        except Exception as e:
            return step_failed(e, "förslaget till anläggningskalkyl")
