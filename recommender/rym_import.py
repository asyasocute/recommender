"""rym's own recommendations → candidates. the page is fetched by hand on request (one page, via the user's browser,
see NOTES.md) and saved in cache/html; this only reads that saved copy.

uv run python -m recommender.rym_import      # then rebuild: uv run python -m recommender.candidates --rebuild
"""
import json
from datetime import datetime, timezone

from recommender import candidates, rym, sources, store
from recommender.clients.deezer import Deezer
from recommender.clients.lastfm import LastFM

PAGE = f"{rym.BASE}/recommendations/{rym.USER}/release/"


def import_recs(db) -> int:
    """the saved «Sonemic Recommends» list replaces the previous one in rym_recs; returns how many"""
    path = rym.cache_path(PAGE)
    if not path.exists():
        raise SystemExit(f"no saved page {path}; it has to be fetched first (by hand, on request)")
    recs = rym.parse_recs_html(path.read_text())
    dz, fm, seeds = Deezer(db), LastFM(db), sources.Seeds(db)
    rows = dict(candidates.resolve_rym_rec(dz, fm, seeds, r) for r in recs)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with db:
        db.execute("delete from rym_recs")
        db.executemany("insert into rym_recs values (?,?,?)", [(k, json.dumps(v, ensure_ascii=False), now) for k, v in rows.items()])
    return len(rows)


if __name__ == "__main__":
    print("rym recs imported:", import_recs(store.connect()))
