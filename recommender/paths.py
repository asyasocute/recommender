"""project-root paths: data, caches and .env stay at the repo root, next to the package.
RECOMMENDER_PROFILE=<name> switches to another listener: their own db, exports and .env overrides in data/profiles/<name>/,
their site on PORT (default 8001). without it everything is the main user's, exactly as before."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
ENV = ROOT / ".env"
PROFILE = os.environ.get("RECOMMENDER_PROFILE", "")
if PROFILE and not re.fullmatch(r"[a-z0-9_-]+", PROFILE):
    raise SystemExit(f"bad profile name {PROFILE!r}: use lowercase letters, digits, - and _")
DATA = ROOT / "data" / "profiles" / PROFILE if PROFILE else ROOT / "data"
PROFILE_ENV = DATA / ".env" if PROFILE else None  # RYM_USER / LASTFM_USER of this listener; api keys come from ENV
PORT = int(os.environ.get("PORT", 8001 if PROFILE else 8000))
