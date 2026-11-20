"""The feature flag for anläggningsläget.

Off unless the environment says AIDA_ANLAGGNING=1. Neither production nor stage
sets it (Vercel environment variables, checked 2026-11-14), so the mode does
not exist there: the routes answer 404 and the page renders exactly as before.
Read on every call, not at import, so a test can switch it per request.
"""

from __future__ import annotations

import os

FLAG_VAR = "AIDA_ANLAGGNING"


def enabled() -> bool:
    # The literal name, not FLAG_VAR: scripts/test_env_example.py finds the
    # variables the code reads by searching for os.environ.get("...").
    return os.environ.get("AIDA_ANLAGGNING", "").strip() == "1"
