"""candidate pool: fused similar-artist sources + my known / wishlist artists → deezer albums → last.fm tags →
tf-idf taste profile, stature, heard states, nmf taste modes and «почему» data. slow the first time (api calls),
cached afterwards. ranking lives in rank.py.

uv run python -m recommender.candidates [--rebuild] [--explore 0.7 --niche 0.5 -n 30]
"""
import argparse
import json
import math
import re
from datetime import datetime, timezone

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from recommender import sources, store
from recommender.clients.deezer import Deezer, deezer_similar
from recommender.clients.lastfm import LastFM
from recommender.clients.lastfm import cover as lastfm_cover
from recommender.clients.listenbrainz import listenbrainz_similar
from recommender.heard import _attach_heard, build_heard, save_heard
from recommender.rank import rank
from recommender.sources import library, unique
from recommender.text import NOT_AN_ALBUM, NOT_AN_ARTIST, album_key, clean_tags, norm_title, same_title

N_NEW_ARTISTS = 400


# a known artist reached only through similarity (not in my top seeds) is a weak signal; album eval 2026-11-29:
# 1.0 → top100 0.28/0.25, 0.3 → 0.31/0.29 (explore 0/0.5), in_pool 0.61 either way
KNOWN_VIA_SIMILAR = 0.3


N_KNOWN_ARTISTS = 300


ALBUMS_PER_ARTIST = 5
# many releases she cares about aren't on streaming (user, 2026-11-29): per artist, up to this many well-listened
# last.fm albums deezer doesn't carry; stature ≥ 0.4 ≈ at least ~1/6 of the artist's most played release
OFF_STREAMING_PER_ARTIST = 2
OFF_STREAMING_MIN_STATURE = 0.4


N_MODES = 12


# artist-level eval 2026-11-29: adding scrobble_collabs at 0.7 → recall@50/100/200 0.35/0.42/0.47 → 0.38/0.44/0.51, @25 same
# + listenbrainz lb-radio at 1.0 → 0.339/0.432/0.508/0.542. genius graph at 0.35 hurts @25 (mainstream producers) → not in yet
# rym_recs: rym's own recommendations (imported by hand, see rym_import.py); can't be eval'd fairly (rym saw every
# rating, so held-out ones leak) → judged by the feedback metric on the site, «от rym» vs «наши»
CANDIDATE_SOURCES = (sources.lastfm_similar, deezer_similar, sources.scrobble_collabs, listenbrainz_similar, sources.rym_recs)


SOURCE_WEIGHTS = (1.0, 1.0, 0.7, 1.0, 1.0)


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


def is_rated(k: str, t: str, rated_by_artist: list[tuple[str, str]], rated_titles: set[str]) -> bool:
    """album (artist key, norm title) is one i rated: same artist (incl. prefix aliases) and same title (incl. spelling
    variants), or a long distinctive title i rated under any artist name"""
    return t in rated_titles or any(_same_artist(ak, k) and same_title(rt, t) for ak, rt in rated_by_artist)


def _same_artist(a: str, b: str) -> bool:
    """artist keys that are one act under rym's and the streaming name («blackkraylilrari» / «blackkray»)"""
    return a == b or min(len(a), len(b)) >= 5 and (a.startswith(b) or b.startswith(a))


assert _same_artist("blackkraylilrari", "blackkray") and not _same_artist("lil", "liltracy") and not _same_artist("che", "chelsea")


NON_LATIN = re.compile(r"[^\x00-\u024f]")


def _rated_aliases(dz: Deezer, d: dict, titles: list[str]) -> set[str]:
    """norm titles of deezer albums that are my rated albums under another script (무너지기 = Crumbling,
    ワールドイズユアーズ = World Is Yours): deezer's own search maps the original title to its latin one.
    only a latin first hit by the same artist counts. shortcut: romanizations deezer can't find (ランプ幻想 = Lamp Genso)
    still slip through; a kana/hangul romanizer would catch them"""
    out = set()
    for title in titles:
        if not NON_LATIN.search(title):
            continue
        hits = dz.get("/search/album", q=f"{d['name']} {title}", limit=5).get("data", [])
        if hits and sources.norm(hits[0]["artist"]["name"]) == sources.norm(d["name"]) and not NON_LATIN.search(hits[0]["title"]):
            out.add(norm_title(hits[0]["title"]))
    return out


def _lastfm_albums(fm: LastFM, names: list[str], skip: set[str], n=ALBUMS_PER_ARTIST, min_stature=0.0, st=None) -> list[str]:
    """most played albums on last.fm not in `skip` (my library / what deezer has); skips non-albums and, with
    min_stature, releases far less played than the artist's biggest one"""
    st = st or {}
    for name in dict.fromkeys(names):
        if top := fm.top_albums(name):
            out = []
            for title, _ in top:
                t = norm_title(title)
                if (title != "(null)" and not NOT_AN_ALBUM.search(title) and not any(same_title(t, s) for s in skip)
                        and t not in {norm_title(x) for x in out} and st.get(t, 1.0) >= min_stature):
                    out.append(title)
                if len(out) == n:
                    break
            return out
    return []


def _dedupe_via(via):
    """fused sources each list the same seed; keep its first (strongest) entry"""
    seen, out = set(), []
    for name, w in via:
        if sources.norm(name) not in seen:
            seen.add(sources.norm(name))
            out.append((name, w))
    return out


def build_pool(db) -> list[dict]:
    seeds = sources.Seeds(db)
    fm, dz = LastFM(db), Deezer(db)
    lib = library(db, seeds)
    known = seeds.known()

    fused = sources.fuse(*CANDIDATE_SOURCES, weights=SOURCE_WEIGHTS)(db, seeds)
    # similar artists from every source, known ones included: an artist i've heard a little of is neither "new" nor among
    # my top seeds, and used to fall through both (mbv, daft punk, sade, yung lean in the album eval). only disliked ones go
    new = sorted(((k, c) for k, c in fused.items() if seeds.weight.get(k, 0.0) >= 0 and not NOT_AN_ARTIST.search(c["name"])),
                 key=lambda kv: -kv[1]["score"])[:N_NEW_ARTISTS]
    artists = {k: {"name": c["name"], "artist_score": c["score"] * (KNOWN_VIA_SIMILAR if k in known else 1.0),
                   "via": _dedupe_via(c["via"])[:3], "known": k in known,
                   "queries": list(dict.fromkeys(seeds.query_names.get(k, []) + [c["name"]])), "sources": c["sources"]} for k, c in new}
    top_rrf = new[0][1]["score"] if new else 1.0
    for i, (k, w) in enumerate(seeds.top(N_KNOWN_ARTISTS)):
        artists[k] = {"name": seeds.name[k], "artist_score": top_rrf / (1 + i * 0.05), "via": [("you", round(w, 2))],
                      "known": True, "queries": list(dict.fromkeys(seeds.query_names[k]))}
    for (k, _), item in lib.items():
        if item["wishlist"] and item["rating"] is None and k not in artists:
            artists[k] = {"name": item["queries"][0], "artist_score": 0.0, "via": [("wishlist", 0)], "known": True, "queries": item["queries"]}

    # a long, distinctive title i rated counts as rated under any artist name (black kray = sickboyrari = …)
    rated_titles = {t for (_, t), item in lib.items() if item["rating"] is not None and len(t) >= 8}
    aliases: set[tuple[str, str]] = set()  # (artist key, latin title) of albums i rated under a native-script title
    pool, seen_ids, no_deezer = [], set(), []  # collabs show up under every participating artist
    for i, (k, a) in enumerate(artists.items()):
        d = dz.find_artist(a["queries"])
        if not d:
            no_deezer.append((k, a, set(), ALBUMS_PER_ARTIST))
            continue
        best: dict[str, dict] = {}
        for al in dz.albums(d["id"]):
            if al.get("record_type") not in ("album", "ep") or NOT_AN_ALBUM.search(al["title"]) or al["id"] in seen_ids:
                continue
            t = norm_title(al["title"])
            if t not in best or al["fans"] > best[t]["fans"]:
                best[t] = al
        mine = {t for (ak, t) in lib if ak == k}
        rated_here = {t for (ak, t), item in lib.items() if item["rating"] is not None and _same_artist(ak, k)} | rated_titles
        rated_aliases = _rated_aliases(dz, d, [lib[(k, t)]["title"] for t in mine - best.keys() if lib[(k, t)]["rating"] is not None])
        aliases.update((k, t) for t in rated_aliases)
        st = stature(fm, a["queries"] + [d["name"]])
        picks = []
        # tried ordering by last.fm stature instead of deezer fans (2026-11-29): in_pool 0.65 → 0.67 but top100 0.33 → 0.31,
        # the extra main albums of known artists include ones i rated low and crowd the top. kept fans
        for t, al in sorted(best.items(), key=lambda kv: -kv[1]["fans"]):
            lib_item = lib.get((k, t))
            if lib_item and lib_item["rating"] is not None or t in rated_aliases or any(same_title(t, r) for r in rated_here):
                continue  # already rated (possibly spelled differently or in another script)
            if lib_item is None and t in mine:
                continue
            picks.append((t, al, bool(lib_item and lib_item["wishlist"])))
        # wishlist albums always make it in; others capped per artist
        picks = [p for p in picks if p[2]] + [p for p in picks if not p[2]][:ALBUMS_PER_ARTIST]
        # plus what deezer doesn't carry (soundcloud-only mixtapes etc.), from last.fm
        no_deezer.append((k, a, set(best), OFF_STREAMING_PER_ARTIST))
        for t, al, wish in picks:
            seen_ids.add(al["id"])
            pool.append({
                "artist_key": k, "artist": d["name"], "title": al["title"], "year": (al.get("release_date") or "")[:4],
                "type": al["record_type"], "fans": al["fans"], "deezer_url": al["link"], "cover": al.get("cover_medium"),
                "wishlist": wish, "known_artist": a["known"], "artist_score": a["artist_score"], "via": a["via"], "sources": a.get("sources", []),
                "tags": album_tags(fm, a["queries"] + [d["name"]], al["title"]),
                "stature": st.get(t, 0.0 if st else None),  # missing from a known discography = minor release
            })
        if i % 25 == 0:
            print(f"artists {i}/{len(artists)}, albums {len(pool)}", flush=True)

    def extra(k, artist, title, *, wishlist, info=None, cover=None, url=None, tags_from=None, via="wishlist", stature_=None, sources_=()):
        """an album outside the deezer discography walk: rym wishlist, my list, albums i started"""
        info = info or {}
        in_pool.add(album_key(k, title))
        pool.append({
            "artist_key": k, "artist": info.get("artist") or artist, "title": title, "year": "", "type": "album",
            "fans": None, "deezer_url": url if url and "deezer" in url else None, "lastfm_url": info.get("url"),
            "cover": cover or lastfm_cover(info), "wishlist": wishlist, "known_artist": k in known,
            "artist_score": artists.get(k, {}).get("artist_score", 0.0), "via": via if isinstance(via, list) else [(via, 0)],
            "sources": list(sources_),
            "tags": album_tags(fm, tags_from or [artist], title), "stature": stature_,
        })

    # rym wishlist albums deezer doesn't have: still in the pool (wishlist stays in recs), cover/tags from last.fm
    in_pool = {album_key(p["artist_key"], p["title"]) for p in pool}
    rym_info: dict[str, dict] = {}

    # albums only last.fm knows: whole discographies of artists deezer doesn't have (godspeed…), and for everyone else
    # the well-listened releases that aren't on streaming (soundcloud / youtube-only mixtapes)
    for k, a, on_deezer, n in no_deezer:
        st = stature(fm, a["queries"])
        skip = {t for (ak, t) in lib if _same_artist(ak, k)} | on_deezer | rated_titles
        for title in _lastfm_albums(fm, a["queries"], skip, n, min_stature=OFF_STREAMING_MIN_STATURE if on_deezer else 0.0, st=st):
            info = fm.album_info(a["queries"][0], title)
            tracks = (info.get("tracks") or {}).get("track") or []
            if album_key(k, title) not in in_pool and isinstance(tracks, list) and len(tracks) >= 4:  # not a single
                extra(k, a["name"], title, wishlist=False, info=info, tags_from=a["queries"], via=a["via"], sources_=a.get("sources", []),
                      stature_=st.get(norm_title(title)))
    # artist aliases differ between rym and deezer (Lazygod = Cartier God): a wishlist title already in the pool counts too
    wish_titles = {norm_title(p["title"]) for p in pool if p["wishlist"]}
    for item in unique(lib):
        if not item["wishlist"] or item["rating"] is not None or not item["title"]:
            continue
        k = seeds.alias.get(sources.norm(item["queries"][0]), sources.norm(item["queries"][0]))
        if album_key(k, item["title"]) in in_pool or norm_title(item["title"]) in wish_titles:
            continue
        info = next((i for q in item["queries"] if (i := fm.album_info(q, item["title"]))), {})
        extra(k, item["queries"][0], item["title"], wishlist=True, info=info, tags_from=item["queries"])

    # my «хочу послушать» list (saved on the site) must survive rebuilds even if its artist drops out of the candidates
    for r in db.execute("select * from my_wishlist"):
        if r["key"] not in in_pool:
            extra(r["key"].split("|", 1)[0], r["artist"], r["title"], wishlist=True, cover=r["cover"], url=r["url"])

    # rym's own recommendations (pasted on the site): candidates too, labelled with rym's average
    rated_keys = {album_key(k, t) for (k, t), item in lib.items() if item["rating"] is not None}
    for r in db.execute("select key, data from rym_recs"):
        d = json.loads(r["data"])
        if r["key"] not in in_pool and r["key"] not in rated_keys:
            extra(r["key"].split("|", 1)[0], d["artist"], d["title"], wishlist=False, cover=d.get("cover"), url=d.get("url"), via="rym")
        rym_info[r["key"]] = {k: d.get(k) for k in ("avg", "ratings", "genres", "rym_url")}

    # albums i started but that aren't candidates yet: add them so the model can say whether they're worth finishing
    heard_list = build_heard(db)
    for h in heard_list:
        if h["state"] in ("started", "repeat") and h["key"] not in in_pool:
            extra(h["key"].split("|", 1)[0], h["artist"], h["title"], wishlist=False, info=fm.album_info(h["artist"], h["title"]),
                  via="you", stature_=stature(fm, [h["artist"]]).get(norm_title(h["title"])))
    save_heard(db, heard_list)  # «оценить» / «дослушать» read it; built once per rebuild

    for p in pool:
        if info := rym_info.get(album_key(p["artist_key"], p["title"])):
            p["rym"] = info

    # one last rated check over everything, whatever path an album came in by (my list, spotify playlists, started albums…)
    save_rated_aliases(db, aliases)  # the site's «оценить» uses them too
    rated_by_artist, _ = rated_index(db, lib)
    pool[:] = [p for p in pool if not is_rated(p["artist_key"], norm_title(p["title"]), rated_by_artist, rated_titles)]

    _attach_heard(db, seeds, pool, dz, fm)

    # my tag profile: rated albums weighted by (rating - mean)
    rated = [(item, album_tags(fm, item["queries"], item["title"])) for item in unique(lib) if item["rating"] is not None and item["title"]]
    dv = DictVectorizer()
    X = dv.fit_transform([t for _, t in rated] + [p["tags"] for p in pool])
    X = normalize(TfidfTransformer().fit_transform(X))
    Xr, Xp = X[: len(rated)], X[len(rated):]
    w = np.array([seeds.rating_weight(item["rating"], item["artist_key"]) + sources.FAVORITE_BONUS * item.get("favorite", False)
                  for item, _ in rated])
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


def resolve_album(dz: Deezer, fm: LastFM, artist: str, title: str) -> dict:
    """a hand-typed «artist — album or track» → album info for my_wishlist. tries a deezer album, then a deezer track
    (→ the album it's on), then last.fm; falls back to the text as typed"""
    want_a, want_t = sources.norm(artist), norm_title(title)
    for al in dz.get("/search/album", q=f"{artist} {title}", limit=10).get("data", []):
        if al.get("record_type") == "single":
            continue  # a track's own single; the track search below finds the album it's on
        if sources.norm(al["artist"]["name"]) == want_a and norm_title(al["title"]) == want_t:
            return {"artist": al["artist"]["name"], "title": al["title"], "cover": al.get("cover_medium"), "url": al["link"], "found": "deezer"}
    tracks = [tr for tr in dz.get("/search", q=f"{artist} {title}", limit=10).get("data", [])
              if sources.norm(tr["artist"]["name"]) == want_a and norm_title(tr["title"]) == want_t]
    # the same track sits on its single and on the album: prefer the release that isn't named after the track
    tracks.sort(key=lambda tr: norm_title(tr["album"]["title"]) == want_t)
    for tr in tracks[:1]:
        al = tr["album"]
        return {"artist": tr["artist"]["name"], "title": al["title"], "cover": al.get("cover_medium"),
                "url": f"https://www.deezer.com/album/{al['id']}", "found": "deezer (по треку)"}
    if info := fm.album_info(artist, title):
        return {"artist": info.get("artist") or artist, "title": info.get("name") or title, "cover": lastfm_cover(info),
                "url": info.get("url"), "found": "last.fm"}
    return {"artist": artist, "title": title, "cover": None, "url": None, "found": None}


def resolve_rym_rec(dz: Deezer, fm: LastFM, seeds: sources.Seeds, rec: dict) -> tuple[str, dict]:
    """(album key, row to store) for one parsed rym recommendation"""
    found = None
    for a in rec["artists"]:
        for t in rec["titles"]:
            if (found := resolve_album(dz, fm, a, t))["found"]:
                break
        if found and found["found"]:
            break
    found = found if found and found["found"] else {"artist": rec["artist"], "title": rec["title"], "cover": None, "url": None}
    k = sources.norm(found["artist"])
    return album_key(seeds.alias.get(k, k), found["title"]), rec | {"rym_url": rec.get("url")} | {k2: found[k2] for k2 in ("artist", "title", "cover", "url")}


def save_rated_aliases(db, aliases):
    with db:
        db.execute("delete from rated_alias")
        db.executemany("insert into rated_alias values (?,?)", sorted(aliases))


def rated_index(db, lib) -> tuple[list[tuple[str, str]], set[str]]:
    """(artist key, norm title) of every rated album incl. native-script aliases from the last rebuild, and the long
    titles that count under any artist: the inputs of is_rated"""
    by_artist = [(ak, t) for (ak, t), item in lib.items() if item["rating"] is not None]
    titles = {t for _, t in by_artist if len(t) >= 8}
    by_artist += [tuple(r) for r in db.execute("select artist_key, title from rated_alias")]
    by_artist += [tuple(r[0].split("|", 1)) for r in db.execute("select key from my_rated")]  # «уже оценила» on the site
    return by_artist, titles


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
    for r in rank(pool, a.explore, a.niche, a.n):
        mark = " [в вишлисте]" if r["wishlist"] else ""
        via = ", ".join(v[0] for v in r["via"])
        print(f"{r['score']:5.2f}  {r['artist']} — {r['title']} ({r['year']}, {r['type']}, {r['fans'] or '?'} fans){mark}  ← {via}")


if __name__ == "__main__":
    main()
