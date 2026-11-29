"""bring data/music.db up to date. never touches rateyourmusic.com (decision 2026-11-28, see NOTES.md).

uv run python -m recommender.sync              # newest rym csv export + cached release pages + scrobble dumps + new scrobbles from last.fm
uv run python -m recommender.sync --offline    # same without last.fm
"""
import argparse
import csv
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from recommender import rym, store
from recommender.clients.lastfm import LastFM
from recommender.paths import DATA

EXPORTS = DATA / "exports"
DOWNLOADS = Path.home() / "Downloads"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def latest_export() -> Path:
    """newest `<user>-music-export*.csv` from ~/Downloads or data/; archived into data/exports/ by mtime"""
    found = [*DOWNLOADS.glob(f"{rym.USER}-music-export*.csv"), *DATA.glob(f"{rym.USER}-music-export*.csv"), *EXPORTS.glob("*.csv")]
    if not found:
        raise SystemExit(f"no rym export found; download it from your rym profile into {DOWNLOADS}")
    newest = max(found, key=lambda p: p.stat().st_mtime)
    if newest.parent != EXPORTS:
        EXPORTS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(newest.stat().st_mtime).strftime("%Y-%m-%dT%H%M%S")
        dest = EXPORTS / f"{rym.USER}-music-export-{stamp}.csv"
        if not dest.exists():
            shutil.copy2(newest, dest)
        newest = dest
    return newest


def parse_export(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8"), skipinitialspace=True):
        r = {k: html.unescape(v or "") for k, v in r.items()}  # the export html-escapes text (&amp;, &#34;)
        name = f"{r['First Name']} {r['Last Name']}".strip()
        latin = f"{r['First Name localized']} {r['Last Name localized']}".strip() or None
        rows.append({
            "album_id": r["RYM Album"],
            "title": r["Title"],
            "artists": [{"artist_id": None, "name": name, "latin": latin}],
            "rating": int(r["Rating"]) / 2 or None,  # export scale 0..10, 0 = unrated
            "wishlist": r["Ownership"] == "w",
        })
    return rows


def sync_ratings(db, rows: list[dict]):
    current = {r["album_id"]: r for r in db.execute("select * from ratings")}
    # a broken export must not look like "everything was removed"
    if current and len(rows) < 0.8 * len(current):
        raise SystemExit(f"collection shrank {len(current)} -> {len(rows)}; refusing to sync, check the export")
    ts, changed = now(), 0
    with db:
        for r in rows:
            old = current.pop(r["album_id"], None)
            if not old or old["rating"] != r["rating"] or bool(old["wishlist"]) != r["wishlist"]:
                db.execute("insert into rating_history values (?,?,?,?)", (r["album_id"], r["rating"], r["wishlist"], ts))
                changed += 1
            # the export has no urls/artist ids/dates; keep what an earlier collection crawl gave us
            db.execute(
                "insert or replace into ratings values (?,?,?,?,?,?,?,?)",
                (r["album_id"], old["url"] if old else None, old["artists"] if old else json.dumps(r["artists"], ensure_ascii=False),
                 r["rating"], r["wishlist"], old["date"] if old else None, ts, r["title"]),
            )
        for album_id in current:
            db.execute("insert into rating_history values (?,null,null,?)", (album_id, ts))
            db.execute("delete from ratings where album_id = ?", (album_id,))
    print(f"ratings: {len(rows)} in collection, {changed} new/changed, {len(current)} removed")


def sync_releases(db):
    """parse cached release pages (re-parse after a PARSER_VERSION bump)"""
    have = {r["album_id"]: r["parser_version"] for r in db.execute("select album_id, parser_version from releases")}
    parsed = 0
    for r in db.execute("select album_id, url from ratings where url is not null").fetchall():
        path = rym.cache_path(rym.BASE + r["url"])
        if have.get(r["album_id"]) == rym.PARSER_VERSION or not path.exists():
            continue
        with db:
            db.execute("insert or replace into releases values (?,?,?,?,?)",
                       (r["album_id"], r["url"], json.dumps(rym.parse_release(path.read_text()), ensure_ascii=False), rym.PARSER_VERSION, now()))
        parsed += 1
    total = db.execute("select count(*) from releases").fetchone()[0]
    print(f"releases: {parsed} parsed, {total} albums with a rym page")


def _insert_scrobbles(db, tracks):
    db.executemany(
        "insert or ignore into scrobbles values (?,?,?,?,?,?,?)",
        [(int(t["date"]["uts"]), t["artist"]["#text"], t["album"]["#text"] or None, t["name"],
          t["artist"]["mbid"] or None, t["album"]["mbid"] or None, t["mbid"] or None)
         for t in tracks if "date" in t],  # now-playing items have no date
    )


def import_scrobbles(db, online: bool):
    """dumps from the last.fm export tool (pages of user.getRecentTracks items), then the live api"""
    before = db.execute("select count(*) from scrobbles").fetchone()[0]
    with db:
        for path in sorted(DATA.glob("scrobbles-*.json")):
            for page in json.loads(path.read_text()):
                _insert_scrobbles(db, page)
        if online:
            since = db.execute("select coalesce(max(uts), 0) from scrobbles").fetchone()[0]
            _insert_scrobbles(db, LastFM(db).recent_tracks(since))
    after = db.execute("select count(*) from scrobbles").fetchone()[0]
    print(f"scrobbles: {after} total, {after - before} new")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="no last.fm calls")
    a = ap.parse_args()
    db = store.connect()
    export = latest_export()
    print(f"export: {export.name}")
    sync_ratings(db, parse_export(export))
    sync_releases(db)
    import_scrobbles(db, online=not a.offline)


if __name__ == "__main__":
    main()
