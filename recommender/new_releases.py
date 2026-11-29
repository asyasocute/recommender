"""new albums / eps from my top artists (by ratings + plays), straight from deezer discographies refreshed daily.
the pool sees releases only after its 30-day deezer cache expires; this list doesn't wait.

uv run python -m recommender.new_releases
"""
import json
import re
from datetime import date, datetime, timedelta, timezone

from recommender import candidates, sources, store, text
from recommender.clients.deezer import Deezer

N_ARTISTS = 150
WINDOW_DAYS = 60
REISSUE = re.compile(r"remaster|anniversary|reissue|re-issue", re.I)  # old music in new packaging


def build(db) -> list[dict]:
    seeds, dz = sources.Seeds(db), Deezer(db)
    lib = sources.library(db, seeds)
    rated_by_artist, rated_titles = candidates.rated_index(db, lib)
    since = (date.today() - timedelta(days=WINDOW_DAYS)).isoformat()
    out = {}
    for k, w in seeds.top(N_ARTISTS):
        d = dz.find_artist(list(dict.fromkeys(seeds.query_names[k])))
        if not d:
            continue
        for al in dz.albums(d["id"], max_age=1):
            if (al.get("record_type") not in ("album", "ep") or (al.get("release_date") or "") < since
                    or text.NOT_AN_ALBUM.search(al["title"]) or REISSUE.search(al["title"])):
                continue
            t = text.norm_title(al["title"])
            if candidates.is_rated(k, t, rated_by_artist, rated_titles):
                continue
            out.setdefault(text.album_key(k, al["title"]), {
                "key": text.album_key(k, al["title"]), "artist": d["name"], "title": al["title"], "date": al["release_date"],
                "type": al["record_type"], "cover": al.get("cover_medium"), "url": al["link"], "seed": round(w, 2)})
    return sorted(out.values(), key=lambda r: r["date"], reverse=True)


def save(db, rows):
    with db:
        db.execute("delete from new_releases")
        db.execute("insert into new_releases values (?,?)", (datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(rows, ensure_ascii=False)))


def load(db) -> tuple[str, list[dict]] | None:
    row = db.execute("select built_at, data from new_releases").fetchone()
    return (row[0], json.loads(row[1])) if row else None


if __name__ == "__main__":
    db = store.connect()
    rows = build(db)
    save(db, rows)
    for r in rows:
        print(r["date"], r["type"], r["artist"], "—", r["title"])
