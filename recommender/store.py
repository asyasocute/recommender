import json
import sqlite3
from datetime import datetime, timezone
from recommender.paths import DATA

DB = DATA / "music.db"

SCHEMA = """
create table if not exists ratings (
    album_id text primary key,
    url text,               -- null for albums first seen in a csv export (it has no urls)
    artists json not null,  -- [{artist_id, name, latin}]
    rating real,            -- stars 0.5..5, null = unrated
    wishlist integer not null,
    date text,              -- date shown in the collection (rated/added)
    synced_at text not null,
    title text
);
create table if not exists rating_history (
    album_id text not null,
    rating real,
    wishlist integer,       -- null with rating null = removed from collection
    seen_at text not null
);
create table if not exists releases (
    album_id text primary key,
    url text not null,
    data json not null,     -- rym.parse_release output; raw html stays in cache/html
    parser_version integer not null,
    parsed_at text not null
);
create table if not exists lastfm_cache (
    key text primary key,   -- method + sorted params
    response json not null,
    fetched_at text not null
);
create table if not exists api_cache (
    key text primary key,   -- service:url?sorted params
    response json not null,
    fetched_at text not null
);
create table if not exists scrobbles (
    uts integer not null,
    artist text not null,
    album text,
    track text not null,
    artist_mbid text,
    album_mbid text,
    track_mbid text,
    primary key (uts, artist, track)
);
-- "want to listen" saved on the local site (rym's own wishlist comes from the export)
create table if not exists my_wishlist (
    key text primary key,   -- artist_key|norm_title, same as recommend.album_key
    artist text not null,
    title text not null,
    cover text,
    url text,
    added_at text not null
);
-- "already heard" marked on the site: hidden from recs, listed for rating on rym
create table if not exists my_heard (
    key text primary key,
    artist text not null,
    title text not null,
    added_at text not null
);
-- rym's own «Sonemic Recommends», pasted by hand on the site (latest paste replaces the previous one)
create table if not exists rym_recs (
    key text primary key,   -- artist_key|norm_title of the resolved album
    data json not null,     -- parsed row (avg, ratings, genres, year, type) + resolved artist/title/cover/url
    added_at text not null
);
-- albums the recs page showed, first time only (feedback metric: what share of shown albums got «хочу» / «не хочу» / «слушала»)
drop table if exists shown;  -- old per-render log, replaced by seen
create table if not exists seen (
    key text primary key,
    first_shown_at text not null
);
-- "already rated": rated on rym under another title (LP! = OFFLINE!), counts as rated everywhere
create table if not exists my_rated (
    key text primary key,
    artist text not null,
    title text not null,
    added_at text not null
);
-- «любимое»: all-time favourites, weigh more than their rating (key artist|norm_title of the rym artist name)
create table if not exists favorites (
    key text primary key,
    artist text not null,
    title text not null,
    added_at text not null
);
-- latest «новинки» check (recommender/new_releases.py), one row
create table if not exists new_releases (built_at text, data json);
-- (artist key, norm title) of albums rated under a native-script title, found by the last pool rebuild
create table if not exists rated_alias (artist_key text, title text, primary key (artist_key, title));
-- "not heard": overrides scrobble-based heard detection (scrobbles were wrong)
create table if not exists my_unheard (
    key text primary key,
    added_at text not null
);
-- "don't want to listen": hidden from recommendations
create table if not exists my_skip (
    key text primary key,
    artist text not null,
    title text not null,
    added_at text not null
);
"""


def connect(path=None) -> sqlite3.Connection:
    path = path or DB
    path.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def library(db) -> list[dict]:
    """every album in the collection, joined with its parsed release page when we have one"""
    out = []
    for r in db.execute(
        "select r.*, x.data from ratings r left join releases x using (album_id) order by r.album_id"
    ):
        d = json.loads(r["data"]) if r["data"] else {}
        out.append(d | {"album_id": r["album_id"], "url": r["url"], "my_rating": r["rating"], "wishlist": bool(r["wishlist"]), "date": r["date"]})
    return out


def cached(db, table: str, key: str, max_age_days: float | None = None):
    """cached api response (parsed json) or None; older than max_age_days counts as missing.
    the stale row is returned by stale() so a failed refresh can fall back to it"""
    row = db.execute(f"select response, fetched_at from {table} where key = ?", (key,)).fetchone()
    if not row:
        return None
    if max_age_days is not None:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(row["fetched_at"])
        if age.total_seconds() > max_age_days * 86400:
            return None
    return json.loads(row["response"])


def stale(db, table: str, key: str):
    row = db.execute(f"select response from {table} where key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else None
