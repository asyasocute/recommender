"""album recommendations.

build_pool(db): artist candidates (last.fm + deezer, fused) + known liked/wishlist artists → deezer albums →
                last.fm tags → per-album features. slow the first time (api calls), cached afterwards.
rank(pool, explore, niche): cheap re-ranking with the two knobs (see NOTES.md, "explore knob").

uv run recommend.py --explore 0.7 --niche 0.5 [--rebuild]
"""
import argparse
import json
import math
import random
import re
import unicodedata
from datetime import datetime, timezone

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

import sources
import store
from deezer import Deezer, deezer_similar
from lastfm import LastFM
from listenbrainz import listenbrainz_similar

N_NEW_ARTISTS = 400
# a known artist reached only through similarity (not in my top seeds) is a weak signal; album eval 2026-11-29:
# 1.0 → top100 0.28/0.25, 0.3 → 0.31/0.29 (explore 0/0.5), in_pool 0.61 either way
KNOWN_VIA_SIMILAR = 0.3
N_KNOWN_ARTISTS = 300
ALBUMS_PER_ARTIST = 5
N_MODES = 12
# artist-level eval 2026-11-29: adding scrobble_collabs at 0.7 → recall@50/100/200 0.35/0.42/0.47 → 0.38/0.44/0.51, @25 same
# + listenbrainz lb-radio at 1.0 → 0.339/0.432/0.508/0.542. genius graph at 0.35 hurts @25 (mainstream producers) → not in yet
CANDIDATE_SOURCES = (sources.lastfm_similar, deezer_similar, sources.scrobble_collabs, listenbrainz_similar)
SOURCE_WEIGHTS = (1.0, 1.0, 0.7, 1.0)
JUNK_TAGS = re.compile(r"^(\d{4}s?|\d0s|seen live|albums? i own|favou?rites?|favou?rite albums?|my .*|best .*|awesome|love|amazing|beautiful|good|"
                       r"spotify|soundcloud|bandcamp|vinyl|cd|lp|ep|album|mixtape|under \d+ listeners|.*\d+ listeners|"
                       # insult/troll tags (last.fm users tag what they hate)
                       r"govno|говно|кал|хуйня|shit|crap|trash|garbage|overrated|underrated|cringe|boring|meh|annoying|worst.*|pretentious|"
                       r"fake .*|not .*|.*sucks?|garbage .*|shit .*)$")


EDITION = r"(deluxe|edition|remaster|version|explicit|clean|bonus|expanded|anniversary|director.s cut|reissue)"
# shortcut: drops real acts named like this (the band Archive), switch to a deny-list if that matters
NOT_AN_ARTIST = re.compile(r"\b(archives?|leaks?|unreleased|type beats?|vault)\b", re.I)  # fan re-upload accounts
NOT_AN_ALBUM = re.compile(r"\b(live|remix(es)?|instrumentals?|karaoke|sped up|slowed|acapella|a cappella|"
                          r"greatest hits|best of|the essential|anthology|collection|complete edition)\b", re.I)


HEARD_MIN_TRACKS = 3  # this many distinct scrobbled tracks = "i've heard it, just never rated it"


def album_key(artist_key: str, title: str) -> str:
    return f"{artist_key}|{norm_title(title)}"


def norm_title(t: str) -> str:
    """(...) / [...] are dropped whole: editions, "hosted by", soundtrack notes all differ between sources"""
    t = unicodedata.normalize("NFKC", t).casefold()
    t = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", t) or t
    t = re.sub(rf"\s*(:|-|–)\s*[^:–-]*{EDITION}.*$", "", t)
    return re.sub(r"[\W_]+", "", t) or t


def clean_tags(tags: list[tuple[str, int]]) -> dict[str, float]:
    return {t: c / 100 for t, c in tags if c >= 5 and not JUNK_TAGS.match(t)}


def _pct(x: np.ndarray) -> np.ndarray:
    """percentile rank in [0, 1]; ties share a rank"""
    if len(x) < 2:
        return np.full(len(x), 0.5)
    order = x.argsort().argsort()
    return order / (len(x) - 1)


def library(db, seeds: sources.Seeds):
    """(artist_key, norm_title) → my rating / wishlist, plus tag queries for my albums.
    a collab is registered under every participant; the item object is shared, so dedupe by identity when iterating"""
    out = {}
    for r in db.execute("select artists, title, rating, wishlist from ratings"):
        artists = json.loads(r["artists"])
        item = {"rating": r["rating"], "wishlist": bool(r["wishlist"]), "title": r["title"],
                "queries": [n for n in (artists[0]["latin"], artists[0]["name"]) if n]}
        for a in artists:
            key = seeds.alias.get(sources.norm(a["latin"] or a["name"])) or sources.norm(a["latin"] or a["name"])
            item.setdefault("artist_key", key)
            out[(key, norm_title(r["title"] or ""))] = item
    return out


def unique(lib: dict) -> list[dict]:
    return list({id(v): v for v in lib.values()}.values())


def album_tags(fm: LastFM, artist_names: list[str], title: str) -> dict[str, float]:
    for name in dict.fromkeys(artist_names):
        if tags := clean_tags(fm.album_tags(name, title)):
            return tags
    for name in dict.fromkeys(artist_names):
        if tags := clean_tags(fm.artist_tags(name)):
            return {t: 0.5 * v for t, v in tags.items()}  # artist-level fallback counts for less
    return {}


def stature(fm: LastFM, names: list[str]) -> dict[str, float]:
    """norm_title → how big this release is within the artist's own discography, 0..1 on a log scale.
    1 = the artist's most played release on last.fm, 0.5 = a tenth of it, 0 = a hundredth or less.
    tells a main album from early/filler releases, which deezer fans alone don't"""
    for name in dict.fromkeys(names):
        if top := fm.top_albums(name):
            plays: dict[str, int] = {}
            for title, n in top:
                t = norm_title(title)
                plays[t] = max(plays.get(t, 0), n)
            peak = max(plays.values()) or 1
            return {t: min(max(1 + math.log10(max(n, 1) / peak) / 2, 0.0), 1.0) for t, n in plays.items()}
    return {}


def scrobbled_albums(db, seeds: sources.Seeds) -> dict[tuple[str, str], int]:
    """(artist_key, norm_title) → distinct tracks I scrobbled from it"""
    tracks: dict[tuple[str, str], set] = {}
    for r in db.execute("select distinct artist, album, track from scrobbles where album is not null"):
        a = sources.norm(r["artist"])
        tracks.setdefault((seeds.alias.get(a, a), norm_title(r["album"])), set()).add(r["track"])
    return {k: len(v) for k, v in tracks.items()}


def _dedupe_via(via):
    """fused sources each list the same seed; keep its first (strongest) entry"""
    seen, out = set(), []
    for name, w in via:
        if sources.norm(name) not in seen:
            seen.add(sources.norm(name))
            out.append((name, w))
    return out


FINISHED = 0.6     # share of an album's tracks scrobbled → «дослушала», hidden from recs
REPEAT_PLAYS = 8   # one track this many times while the rest is barely touched → «трек на репите»


def scrobble_stats(db, seeds: sources.Seeds) -> dict[tuple[str, str], dict]:
    """(artist_key, norm_title) → distinct tracks, total plays, most played track"""
    out: dict[tuple[str, str], dict] = {}
    for r in db.execute("select artist, album, track, count(*) n from scrobbles where album is not null group by artist, album, track"):
        a = sources.norm(r["artist"])
        st = out.setdefault((seeds.alias.get(a, a), norm_title(r["album"])), {"tracks": {}, "plays": 0})
        t = norm_title(r["track"])
        st["tracks"][t] = st["tracks"].get(t, 0) + r["n"]
        st["plays"] += r["n"]
        if r["n"] >= max(st["tracks"].values()):
            st["top"] = (r["track"], st["tracks"][t])
    return out


def heard_state(n_heard: int, total: int | None, top_plays: int) -> str | None:
    """finished / started / repeat / None. whether a started album is worth finishing is the model's call (fit), not this"""
    if not n_heard:
        return None
    if n_heard == 1 and (total or 0) < 4:
        return None  # one track of a single / unknown-length release
    if total and n_heard / total >= FINISHED or (not total and n_heard >= HEARD_MIN_TRACKS):
        return "finished"
    return "repeat" if top_plays >= REPEAT_PLAYS else "started"


assert heard_state(9, 12, 3) == "finished" and heard_state(2, 12, 30) == "repeat" and heard_state(3, 12, 2) == "started"
assert heard_state(0, 12, 0) is None and heard_state(4, None, 1) == "finished"
assert heard_state(1, 18, 13) == "repeat" and heard_state(1, 18, 2) == "started" and heard_state(1, 2, 30) is None


def _attach_heard(db, seeds, pool, dz, fm):
    stats = scrobble_stats(db, seeds)
    for p in pool:
        st = stats.get((p["artist_key"], norm_title(p["title"]))) or stats.get((sources.norm(p["artist"]), norm_title(p["title"])))
        if not st:
            p.update(heard=0, heard_state=None)
            continue
        total = None
        if p.get("deezer_url"):
            total = dz.get(f"/album/{p['deezer_url'].rsplit('/', 1)[-1]}").get("nb_tracks")
        if not total:
            info = fm.album_info(p["artist"], p["title"])
            tracks = (info.get("tracks") or {}).get("track") or []
            total = len(tracks) if isinstance(tracks, list) else 1
        p.update(heard=len(st["tracks"]), heard_plays=st["plays"], album_tracks=total or None, top_track=st.get("top"),
                 heard_state=heard_state(len(st["tracks"]), total, st.get("top", ("", 0))[1]))


def build_pool(db) -> list[dict]:
    seeds = sources.Seeds(db)
    fm, dz = LastFM(db), Deezer(db)
    lib = library(db, seeds)
    known = seeds.known()
    heard = scrobbled_albums(db, seeds)

    fused = sources.fuse(*CANDIDATE_SOURCES, weights=SOURCE_WEIGHTS)(db, seeds)
    # similar artists from every source, known ones included: an artist i've heard a little of is neither "new" nor among
    # my top seeds, and used to fall through both (mbv, daft punk, sade, yung lean in the album eval). only disliked ones go
    new = sorted(((k, c) for k, c in fused.items() if seeds.weight.get(k, 0.0) >= 0 and not NOT_AN_ARTIST.search(c["name"])),
                 key=lambda kv: -kv[1]["score"])[:N_NEW_ARTISTS]
    artists = {k: {"name": c["name"], "artist_score": c["score"] * (KNOWN_VIA_SIMILAR if k in known else 1.0),
                   "via": _dedupe_via(c["via"])[:3], "known": k in known,
                   "queries": list(dict.fromkeys(seeds.query_names.get(k, []) + [c["name"]])), "sources": c["sources"]} for k, c in new}
    top_rrf = new[0][1]["score"] if new else 1.0
    for rank, (k, w) in enumerate(seeds.top(N_KNOWN_ARTISTS)):
        artists[k] = {"name": seeds.name[k], "artist_score": top_rrf / (1 + rank * 0.05), "via": [("you", round(w, 2))],
                      "known": True, "queries": list(dict.fromkeys(seeds.query_names[k]))}
    for (k, _), item in lib.items():
        if item["wishlist"] and item["rating"] is None and k not in artists:
            artists[k] = {"name": item["queries"][0], "artist_score": 0.0, "via": [("wishlist", 0)], "known": True, "queries": item["queries"]}

    pool, seen_ids = [], set()  # collabs show up under every participating artist
    for i, (k, a) in enumerate(artists.items()):
        d = dz.find_artist(a["queries"])
        if not d:
            continue
        best: dict[str, dict] = {}
        for al in dz.albums(d["id"]):
            if al.get("record_type") not in ("album", "ep") or NOT_AN_ALBUM.search(al["title"]) or al["id"] in seen_ids:
                continue
            t = norm_title(al["title"])
            if t not in best or al["fans"] > best[t]["fans"]:
                best[t] = al
        mine = {t for (ak, t) in lib if ak == k}
        st = stature(fm, a["queries"] + [d["name"]])
        picks = []
        for t, al in sorted(best.items(), key=lambda kv: -kv[1]["fans"]):
            lib_item = lib.get((k, t))
            if lib_item and lib_item["rating"] is not None:
                continue  # already rated
            if lib_item is None and t in mine:
                continue
            picks.append((t, al, bool(lib_item and lib_item["wishlist"])))
        # wishlist albums always make it in; others capped per artist
        picks = [p for p in picks if p[2]] + [p for p in picks if not p[2]][:ALBUMS_PER_ARTIST]
        for t, al, wish in picks:
            seen_ids.add(al["id"])
            pool.append({
                "artist_key": k, "artist": d["name"], "title": al["title"], "year": (al.get("release_date") or "")[:4],
                "type": al["record_type"], "fans": al["fans"], "deezer_url": al["link"], "cover": al.get("cover_medium"),
                "wishlist": wish, "known_artist": a["known"], "artist_score": a["artist_score"], "via": a["via"], "sources": a.get("sources", []),
                "tags": album_tags(fm, a["queries"] + [d["name"]], al["title"]),
                "stature": st.get(t, 0.0 if st else None),  # missing from a known discography = minor release
                "heard": heard.get((k, t), 0) or heard.get((sources.norm(d["name"]), t), 0),
            })
        if i % 25 == 0:
            print(f"artists {i}/{len(artists)}, albums {len(pool)}", flush=True)

    # rym wishlist albums deezer doesn't have: still in the pool (wishlist stays in recs), cover/tags from last.fm
    in_pool = {album_key(p["artist_key"], p["title"]) for p in pool}
    # artist aliases differ between rym and deezer (Lazygod = Cartier God): a wishlist title already in the pool counts too
    wish_titles = {norm_title(p["title"]) for p in pool if p["wishlist"]}
    for item in unique(lib):
        if not item["wishlist"] or item["rating"] is not None or not item["title"]:
            continue
        k = seeds.alias.get(sources.norm(item["queries"][0]), sources.norm(item["queries"][0]))
        if album_key(k, item["title"]) in in_pool or norm_title(item["title"]) in wish_titles:
            continue
        info = next((i for q in item["queries"] if (i := fm.album_info(q, item["title"]))), {})
        cover = next((im["#text"] for im in reversed(info.get("image", [])) if im.get("#text")), None)
        pool.append({
            "artist_key": k, "artist": info.get("artist") or item["queries"][0], "title": item["title"], "year": "", "type": "album",
            "fans": 0, "deezer_url": None, "lastfm_url": info.get("url"), "cover": cover, "wishlist": True, "known_artist": k in known,
            "artist_score": artists.get(k, {}).get("artist_score", 0.0), "via": [("wishlist", 0)], "sources": [],
            "tags": album_tags(fm, item["queries"], item["title"]), "stature": None, "heard": heard.get((k, norm_title(item["title"])), 0),
        })

    # my «хочу послушать» list (saved on the site) must survive rebuilds even if its artist drops out of the candidates
    in_pool = {album_key(p["artist_key"], p["title"]) for p in pool}
    for r in db.execute("select * from my_wishlist"):
        if r["key"] in in_pool:
            continue
        k = r["key"].split("|", 1)[0]
        pool.append({
            "artist_key": k, "artist": r["artist"], "title": r["title"], "year": "", "type": "album", "fans": 0,
            "deezer_url": r["url"] if r["url"] and "deezer" in r["url"] else None, "lastfm_url": None, "cover": r["cover"],
            "wishlist": True, "known_artist": k in known, "artist_score": artists.get(k, {}).get("artist_score", 0.0),
            "via": [("wishlist", 0)], "sources": [], "tags": album_tags(fm, [r["artist"]], r["title"]), "stature": None,
            "heard": heard.get((k, norm_title(r["title"])), 0),
        })

    # albums i started but that aren't candidates yet: add them so the model can say whether they're worth finishing
    in_pool = {album_key(p["artist_key"], p["title"]) for p in pool}
    for h in build_heard(db):
        if h["state"] not in ("started", "repeat") or h["key"] in in_pool:
            continue
        k = h["key"].split("|", 1)[0]
        info = fm.album_info(h["artist"], h["title"])
        cover = next((im["#text"] for im in reversed(info.get("image", [])) if im.get("#text")), None)
        a = artists.get(k)
        pool.append({
            "artist_key": k, "artist": h["artist"], "title": h["title"], "year": "", "type": "album", "fans": 0,
            "deezer_url": None, "lastfm_url": info.get("url"), "cover": cover, "wishlist": False, "known_artist": True,
            "artist_score": a["artist_score"] if a else 0.0, "via": [("you", 0)], "sources": [],
            "tags": album_tags(fm, [h["artist"]], h["title"]), "stature": stature(fm, [h["artist"]]).get(norm_title(h["title"])),
        })
        in_pool.add(h["key"])

    _attach_heard(db, seeds, pool, dz, fm)

    # my tag profile: rated albums weighted by (rating - mean)
    rated = [(item, album_tags(fm, item["queries"], item["title"])) for item in unique(lib) if item["rating"] is not None and item["title"]]
    dv = DictVectorizer()
    X = dv.fit_transform([t for _, t in rated] + [p["tags"] for p in pool])
    X = normalize(TfidfTransformer().fit_transform(X))
    Xr, Xp = X[: len(rated)], X[len(rated):]
    w = np.array([seeds.rating_weight(item["rating"], item["artist_key"]) for item, _ in rated])
    pos = normalize(np.asarray(Xr.T @ np.clip(w, 0, None)).reshape(1, -1))
    neg = normalize(np.asarray(Xr.T @ np.clip(-w, 0, None)).reshape(1, -1))
    liked = Xr[w > 0]
    tag_fit = (Xp @ pos.T).ravel() - 0.5 * (Xp @ neg.T).ravel()
    closest = (Xp @ liked.T).max(axis=1).toarray().ravel() if liked.shape[0] else np.zeros(len(pool))
    for p, f, c in zip(pool, tag_fit, closest):
        p["tag_fit"] = float(f) if p["tags"] else None
        p["closest_liked"] = float(c)

    # «почему» card: my rated albums most similar by tags, my ratings of this artist, the album's main tags
    sims = (Xp @ Xr.T).toarray()
    by_artist: dict[str, list] = {}
    for (ak, _), item in lib.items():
        if item["rating"] is not None and item["title"]:
            by_artist.setdefault(ak, {})[id(item)] = (item["title"], item["rating"])
    ratings = np.array([item["rating"] for item, _ in rated])

    def nearest(row, mask, k, floor):
        return [(rated[j][0]["title"], rated[j][0]["queries"][0], rated[j][0]["rating"], round(float(row[j]), 2))
                for j in np.argsort(-np.where(mask, row, -1))[:k] if mask[j] and row[j] > floor]

    for p, row in zip(pool, sims):
        p["similar_liked"] = nearest(row, ratings >= 4.0, 3, 0.2)
        p["similar_disliked"] = nearest(row, ratings <= 2.5, 1, 0.4)
        p["artist_ratings"] = sorted(by_artist.get(p["artist_key"], {}).values(), key=lambda x: -x[1])
        p["top_tags"] = [t for t, _ in sorted(p["tags"].items(), key=lambda kv: -kv[1])[:6]]

    # taste modes for grouping the output: nmf over the same tag space; a mode's label is its top tags,
    # its affinity is the rating-weighted mean of my albums in it (not used for ranking)
    nmf = NMF(N_MODES, init="nndsvda", max_iter=500, random_state=0)
    W = nmf.fit_transform(X)
    names = dv.get_feature_names_out()
    labels = [", ".join(names[np.argsort(-c)[:4]]) for c in nmf.components_]
    Wr = W[: len(rated)]
    aff = (Wr * w[:, None]).sum(0) / (Wr.sum(0) + 1e-9)
    for p, row in zip(pool, W[len(rated):]):
        m = int(row.argmax()) if row.sum() > 0 else None
        p["mode"] = labels[m] if m is not None else None
        p["mode_affinity"] = round(float(aff[m]), 3) if m is not None else None
    return pool


NOT_A_RELEASE = re.compile(r"^(singles?|unreleased|leaks?|untitled)$|\b(leaks|unreleased|archive)\b", re.I)


def build_heard(db) -> list[dict]:
    """every scrobbled, unrated album with how much of it i heard (last.fm track counts, cached).
    feeds the «оценить» tab (finished) and «дослушать» (started / one track on repeat)"""
    seeds, fm = sources.Seeds(db), LastFM(db)
    lib = library(db, seeds)
    rated = {k for k, item in lib.items() if item["rating"] is not None}
    names = {}
    for r in db.execute("select artist, album, max(uts) last from scrobbles where album is not null and album != '' group by artist, album"):
        a = sources.norm(r["artist"])
        k = (seeds.alias.get(a, a), norm_title(r["album"]))
        if k not in rated and not NOT_A_RELEASE.search(r["album"]):
            names.setdefault(k, (r["artist"], r["album"], r["last"]))
    out = []
    for k, st in scrobble_stats(db, seeds).items():
        if k not in names:
            continue
        top = st.get("top", ("", 0))
        if len(st["tracks"]) < 2 and top[1] < REPEAT_PLAYS:
            continue  # one stray track: not a listen of the album
        artist, album, last = names[k]
        info = fm.album_info(artist, album)
        tracks = (info.get("tracks") or {}).get("track") or []
        total = len(tracks) if isinstance(tracks, list) else 1
        cover = next((im["#text"] for im in reversed(info.get("image", [])) if im.get("#text")), None)
        if (tracks and total <= 2) or (not tracks and norm_title(top[0]) == norm_title(album)):
            continue  # a single, not an album
        out.append({"key": f"{k[0]}|{k[1]}", "artist": artist, "title": album, "cover": cover, "tracks": len(st["tracks"]), "total": total or None,
                    "plays": st["plays"], "top": top, "last": last,
                    "state": heard_state(len(st["tracks"]), total or None, top[1])})
    return sorted(out, key=lambda h: -h["last"])


def save_heard(db, heard):
    with db:
        db.execute("create table if not exists heard (data json)")
        db.execute("delete from heard")
        db.execute("insert into heard values (?)", (json.dumps(heard, ensure_ascii=False),))


def load_heard(db) -> list[dict]:
    try:
        row = db.execute("select data from heard").fetchone()
    except Exception:
        return []
    return json.loads(row[0]) if row else []


SEPARATOR = re.compile(r"\s+[—–-]\s+")


def parse_line(line: str) -> tuple[str, str] | None:
    """«artist — album» (also – or -); None if there's no separator"""
    parts = SEPARATOR.split(line.strip(), maxsplit=1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 and all(parts) else None


def resolve_album(dz: Deezer, fm: LastFM, artist: str, title: str) -> dict:
    """a hand-typed «artist — album or track» → album info for my_wishlist. tries a deezer album, then a deezer track
    (→ the album it's on), then last.fm; falls back to the text as typed"""
    want_a, want_t = sources.norm(artist), norm_title(title)
    for al in dz.get("/search/album", q=f"{artist} {title}", limit=10).get("data", []):
        if sources.norm(al["artist"]["name"]) == want_a and norm_title(al["title"]) == want_t:
            return {"artist": al["artist"]["name"], "title": al["title"], "cover": al.get("cover_medium"), "url": al["link"], "found": "deezer"}
    for tr in dz.get("/search", q=f"{artist} {title}", limit=10).get("data", []):
        if sources.norm(tr["artist"]["name"]) == want_a and norm_title(tr["title"]) == want_t:
            al = tr["album"]
            return {"artist": tr["artist"]["name"], "title": al["title"], "cover": al.get("cover_medium"),
                    "url": f"https://www.deezer.com/album/{al['id']}", "found": "deezer (по треку)"}
    if info := fm.album_info(artist, title):
        cover = next((im["#text"] for im in reversed(info.get("image", [])) if im.get("#text")), None)
        return {"artist": info.get("artist") or artist, "title": info.get("name") or title, "cover": cover, "url": info.get("url"), "found": "last.fm"}
    return {"artist": artist, "title": title, "cover": None, "url": None, "found": None}


assert parse_line("Bladee — Eversince") == ("Bladee", "Eversince") and parse_line("100 gecs - 1000 gecs") == ("100 gecs", "1000 gecs")
assert parse_line("just a title") is None and parse_line("Jay-Z — 4:44") == ("Jay-Z", "4:44")


def save_pool(db, pool):
    with db:
        db.execute("create table if not exists pool (built_at text, data json)")
        db.execute("delete from pool")
        db.execute("insert into pool values (?,?)", (datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(pool, ensure_ascii=False)))


def load_pool(db) -> list[dict] | None:
    try:
        row = db.execute("select data from pool").fetchone()
    except Exception:
        return None
    return json.loads(row[0]) if row else None


# album eval grid 2026-11-29 (split folds 0-2 / 3-4): flat optimum; mode affinity adds nothing
FIT_WEIGHTS = {"artist": 0.5, "tag": 0.2, "stature": 0.3, "mode": 0.0}
DIVERSITY = 0.25   # mmr penalty: score − DIVERSITY · max tag-cosine to albums already picked
MMR_WINDOW = 200


def features(pool: list[dict], explore=0.5, niche=0.5, w=FIT_WEIGHTS) -> dict[str, np.ndarray]:
    """per-album ranking features and the final score (no sampling noise); evaluate.py scores these directly"""
    artist = _pct(np.array([p["artist_score"] for p in pool]))
    tf = np.array([p["tag_fit"] if p["tag_fit"] is not None else np.nan for p in pool])
    tag = np.where(np.isnan(tf), 0.5, _pct(np.nan_to_num(tf, nan=np.nanmedian(tf) if np.isfinite(tf).any() else 0)))
    big = np.array([p.get("stature") if p.get("stature") is not None else 0.5 for p in pool])
    ma = np.array([p.get("mode_affinity") if p.get("mode_affinity") is not None else np.nan for p in pool])
    mode = np.where(np.isnan(ma), 0.5, _pct(np.nan_to_num(ma, nan=0.0)))
    fit = w["artist"] * artist + w["tag"] * tag + w["stature"] * big + w.get("mode", 0.0) * mode
    novelty = 0.5 * np.array([not p["known_artist"] for p in pool]) + 0.5 * (1 - _pct(np.array([p["closest_liked"] for p in pool])))
    obscurity = 1 - _pct(np.log1p(np.array([p["fans"] for p in pool], dtype=float)))
    score = fit + 1.2 * (explore - 0.5) * novelty + 0.8 * (niche - 0.5) * obscurity
    # explore lowers the fit floor but never removes it
    keep = fit >= np.quantile(fit, 0.6 - 0.5 * explore)
    return {"fit": fit, "novelty": novelty, "obscurity": obscurity, "stature": big, "score": score, "keep": keep}


def _mmr(order: list[int], score: np.ndarray, pool: list[dict]) -> list[int]:
    """re-order the head of the list so near-identical albums (by tags) don't stack up; the tail keeps its order"""
    head, tail = order[:MMR_WINDOW], order[MMR_WINDOW:]
    if len(head) < 2 or DIVERSITY == 0:
        return order
    V = normalize(DictVectorizer().fit_transform([pool[i]["tags"] or {"_": 1.0} for i in head]))
    sim = (V @ V.T).toarray()
    has_tags = np.array([bool(pool[i]["tags"]) for i in head])
    sim[~has_tags, :] = 0
    sim[:, ~has_tags] = 0
    left, picked, max_sim = list(range(len(head))), [], np.zeros(len(head))
    while left:
        j = max(left, key=lambda j: score[head[j]] - DIVERSITY * max_sim[j])
        left.remove(j)
        picked.append(head[j])
        max_sim = np.maximum(max_sim, sim[j])
    return picked + tail


def _finished(p) -> bool:
    """pools built before heard_state existed fall back to the old track-count rule"""
    return p.get("heard_state") == "finished" if "heard_state" in p else p.get("heard", 0) >= HEARD_MIN_TRACKS


def rank(pool: list[dict], explore=0.5, niche=0.5, n=30, rng_seed=None, hide_heard=True, min_tau=0.0) -> list[dict]:
    if not pool:
        return []
    f = features(pool, explore, niche)
    score = f["score"]
    keep = f["keep"] | np.array([bool(p["wishlist"]) for p in pool])  # wishlists never fall under the fit floor
    rng = random.Random(rng_seed)
    tau = max(0.15 * explore, min_tau)
    noisy = score + np.array([-tau * math.log(-math.log(rng.random() or 1e-12)) for _ in pool])  # gumbel-top-k
    order = _mmr([i for i in np.argsort(-noisy) if keep[i]], noisy, pool)
    out, seen_artists = [], set()
    for i in order:
        p = pool[i]
        if hide_heard and _finished(p) and not p["wishlist"]:
            continue
        if p["artist_key"] in seen_artists and not p["wishlist"]:
            continue
        seen_artists.add(p["artist_key"])
        out.append(p | {k: round(float(f[k][i]), 3) for k in ("fit", "novelty", "obscurity", "stature", "score")})
        if len(out) == n:
            break
    return out


assert norm_title("with 2 (hosted by d9lton)") == norm_title("With 2") and norm_title("(What's the Story) Morning Glory?") != ""
assert norm_title("Brat (Deluxe Edition)") == norm_title("BRAT") and norm_title("10,000 gecs") == "10000gecs"
assert norm_title("Silver Eye: Deluxe Edition") == norm_title("Silver Eye") and norm_title("Mellon Collie (Remastered)") == "melloncollie"
assert NOT_AN_ARTIST.search("RipSquaD Archive") and NOT_AN_ARTIST.search("Izaya Tiji Archive") and not NOT_AN_ARTIST.search("Bladee")
assert NOT_AN_ALBUM.search("Greatest Hits") and NOT_AN_ALBUM.search("TRON: Legacy - The Complete Edition")
assert NOT_AN_ALBUM.search("Live At Sin-é") and NOT_AN_ALBUM.search("You're Not The One (Remixes)") and not NOT_AN_ALBUM.search("Alive")
assert clean_tags([("2018", 50), ("dream pop", 100), ("seen live", 80), ("rare", 2), ("govno", 40), ("overrated", 30)]) == {"dream pop": 1.0}
assert list(_pct(np.array([3.0, 1.0, 2.0]))) == [1.0, 0.0, 0.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore", type=float, default=0.5)
    ap.add_argument("--niche", type=float, default=0.5)
    ap.add_argument("-n", type=int, default=30)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    db = store.connect()
    pool = None if a.rebuild else load_pool(db)
    if pool is None:
        pool = build_pool(db)
        save_pool(db, pool)
        save_heard(db, build_heard(db))
    for r in rank(pool, a.explore, a.niche, a.n):
        mark = " [в вишлисте]" if r["wishlist"] else ""
        via = ", ".join(v[0] for v in r["via"])
        print(f"{r['score']:5.2f}  {r['artist']} — {r['title']} ({r['year']}, {r['type']}, {r['fans']} fans){mark}  ← {via}")


if __name__ == "__main__":
    main()
