"""how much of an album i've heard, from scrobbles: finished / started / one track on repeat.
feeds hiding finished albums from recs, the «оценить» tab and «дослушать»."""
import json

from recommender import sources
from recommender.clients.lastfm import LastFM
from recommender.sources import library
from recommender.text import NOT_A_RELEASE, norm_title

HEARD_MIN_TRACKS = 3  # this many distinct scrobbled tracks = "i've heard it, just never rated it"


def scrobbled_albums(db, seeds: sources.Seeds) -> dict[tuple[str, str], int]:
    """(artist_key, norm_title) → distinct tracks I scrobbled from it"""
    tracks: dict[tuple[str, str], set] = {}
    for r in db.execute("select distinct artist, album, track from scrobbles where album is not null"):
        a = sources.norm(r["artist"])
        tracks.setdefault((seeds.alias.get(a, a), norm_title(r["album"])), set()).add(r["track"])
    return {k: len(v) for k, v in tracks.items()}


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
