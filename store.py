import json
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "data" / "music.db"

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
-- albums the recs page showed (for the feedback metric: what share of shown albums got «хочу» / «не хочу» / «слушала»)
create table if not exists shown (
    key text not null,
    shown_at text not null
);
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


def connect(path=DB) -> sqlite3.Connection:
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
