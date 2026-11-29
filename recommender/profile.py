"""a second listener on the same machine, without touching the main user's data.

uv run python -m recommender.profile <name> --lastfm <last.fm user> --rym <rym user>

creates data/profiles/<name>/ with its own .env and music.db, seeded with the main db's public api caches (last.fm /
deezer / listenbrainz answers, so the first pool build doesn't refetch thousands of them). never writes to the main db.
then run every command with RECOMMENDER_PROFILE=<name> (site on port 8001)."""
import argparse
import re
import sqlite3

from recommender import paths, store

# public api answers worth sharing; spotify keys hold the main user's own playlists
SHARED_CACHE = "select * from {t} where key not like 'spotify:%'"


def create(name: str, lastfm_user: str, rym_user: str):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise SystemExit("profile name: lowercase letters, digits, - and _")
    main_db = paths.ROOT / "data" / "music.db"
    d = paths.ROOT / "data" / "profiles" / name
    if (d / "music.db").exists():
        raise SystemExit(f"{d} already exists")
    d.mkdir(parents=True)
    (d / ".env").write_text(f"RYM_USER={rym_user}\nLASTFM_USER={lastfm_user}\n")
    db = store.connect(d / "music.db")
    if main_db.exists():
        src = sqlite3.connect(f"file:{main_db}?mode=ro", uri=True)  # read-only: the main db can't change
        with db:
            for t in ("lastfm_cache", "api_cache"):
                db.executemany(f"insert or ignore into {t} values (?,?,?)", src.execute(SHARED_CACHE.format(t=t)))
        src.close()
    n = {t: db.execute(f"select count(*) from {t}").fetchone()[0] for t in ("lastfm_cache", "api_cache", "ratings")}
    print(f"created {d}: caches {n['lastfm_cache']} + {n['api_cache']}, ratings {n['ratings']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--lastfm", required=True)
    ap.add_argument("--rym", required=True)
    a = ap.parse_args()
    create(a.name, a.lastfm, a.rym)
