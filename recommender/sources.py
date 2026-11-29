"""candidate sources. each returns {artist_key: {"name", "score", "via": [(seed_name, contribution), ...]}}"""
import json
import math
import re
import time
import unicodedata
from collections import defaultdict

from recommender.clients.lastfm import LastFM
from recommender.text import norm_title

SCROBBLE_WEIGHT = 0.3
HALF_LIFE_DAYS = 180
BUSY_SHARE = 0.05         # top 5% of artists by decayed plays = "listening a lot right now"
FAVORITE_BONUS = 1.5     # an all-time favourite counts as its rating + this (favourites ≠ highest rated: user, 2026-11-29)
LOW_RATING_SHRINK = 1.0   # set to 0.5 to halve low ratings of busy artists (user: opinions change "по-разному"); pending eval
COLLAB = re.compile(r"\s(&|x|×|feat\.?|ft\.?|with|vs\.?)\s|,|&", re.I)


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).casefold().strip()
    s = re.sub(r"^the\s+", "", s)
    return re.sub(r"[\W_]+", "", s) or s


class Seeds:
    """artist taste weights from rym ratings (centered on the user's mean) and decayed scrobble counts"""

    def __init__(self, db, exclude_keys: frozenset = frozenset(), scrobble_weight=SCROBBLE_WEIGHT):
        self.exclude = exclude_keys
        self.alias: dict[str, str] = {}
        self.name: dict[str, str] = {}
        self.query_names: dict[str, list[str]] = {}
        self.weight: dict[str, float] = defaultdict(float)
        rows = db.execute("select artists, title, rating from ratings where rating is not null").fetchall()
        fav = favorites(db)
        mean = sum(r["rating"] for r in rows) / len(rows)
        self.mean = mean
        now = time.time()
        plays: dict[str, float] = defaultdict(float)
        for r in db.execute("select artist, uts from scrobbles"):
            plays[r["artist"]] += 0.5 ** ((now - r["uts"]) / 86400 / HALF_LIFE_DAYS)
        # scrobble keys first: the low-rating shrink below needs to know who i'm listening to now
        self.recent: dict[str, float] = defaultdict(float)
        for artist, p in plays.items():
            self.recent[self._key(artist)] += p
        busy = sorted(self.recent.values())[int(len(self.recent) * (1 - BUSY_SHARE))] if self.recent else math.inf
        self.busy = {k for k, p in self.recent.items() if p >= busy}
        matched = set()
        for r in rows:
            artists = json.loads(r["artists"])
            hit = favorite_key(fav, artists, r["title"])
            matched.add(hit)
            bonus = FAVORITE_BONUS if hit else 0.0
            for a in artists:
                key = self._key(a["latin"] or a["name"], a["name"])
                if key in exclude_keys:
                    continue
                self.weight[key] += self.rating_weight(r["rating"], key) + bonus
                self.query_names.setdefault(key, [n for n in (a["name"], a["latin"]) if n])
        for k, (artist, _) in fav.items():  # a favourite i never rated on rym (justice) counts as a 5
            if k not in matched and (key := self._key(artist)) not in exclude_keys:
                self.weight[key] += 5.0 - mean + FAVORITE_BONUS
                self.query_names.setdefault(key, [artist])
        for artist, p in plays.items():
            key = self._key(artist)
            if key in exclude_keys:
                continue
            self.weight[key] += scrobble_weight * math.log1p(p)
            self.query_names.setdefault(key, [artist])
            self.query_names[key].insert(0, artist)  # the last.fm spelling is the best query

    def rating_weight(self, rating: float, key: str) -> float:
        """rating − mean; a low rating of an artist i'm listening to a lot right now counts half (likely outdated)"""
        w = rating - self.mean
        return w * LOW_RATING_SHRINK if w < 0 and key in self.busy else w

    def _key(self, *names: str) -> str:
        keys = [norm(n) for n in names if n]
        key = next((self.alias[k] for k in keys if k in self.alias), keys[0])
        for k in keys:
            self.alias.setdefault(k, key)
        self.name.setdefault(key, names[0])
        return key

    def known(self) -> set[str]:
        return set(self.alias)

    def top(self, n: int, positive=True):
        items = [(k, w) for k, w in self.weight.items() if (w > 0) == positive]
        return sorted(items, key=lambda kv: -abs(kv[1]))[:n]


def favorites(db) -> dict[str, tuple[str, str]]:
    """«любимое»: album key → (artist, title)"""
    return {r["key"]: (r["artist"], r["title"]) for r in db.execute("select key, artist, title from favorites")}


def favorite_key(fav: dict, artists: list[dict], title: str) -> str | None:
    """the favourites key this rated album matches (any artist spelling, title spelling variants), or None"""
    t = norm_title(title or "")
    for a in artists:
        for n in (a["latin"], a["name"]):
            if n and (k := f"{norm(n)}|{t}") in fav:
                return k
    return None


def library(db, seeds: Seeds):
    """(artist_key, norm_title) → my rating / wishlist, plus tag queries for my albums.
    a collab is registered under every participant; the item object is shared, so dedupe by identity when iterating"""
    out, fav = {}, favorites(db)
    for r in db.execute("select album_id, artists, title, rating, wishlist from ratings"):
        artists = json.loads(r["artists"])
        item = {"rating": r["rating"], "wishlist": bool(r["wishlist"]), "title": r["title"], "album_id": r["album_id"],
                "favorite": favorite_key(fav, artists, r["title"]) is not None,
                "queries": [n for n in (artists[0]["latin"], artists[0]["name"]) if n]}
        for a in artists:
            key = seeds.alias.get(norm(a["latin"] or a["name"])) or norm(a["latin"] or a["name"])
            item.setdefault("artist_key", key)
            out[(key, norm_title(r["title"] or ""))] = item
    return out


def unique(lib: dict) -> list[dict]:
    return list({id(v): v for v in lib.values()}.values())


def lastfm_similar(db, seeds: Seeds, n_pos=300, n_neg=60) -> dict:
    fm = LastFM(db)
    out: dict[str, dict] = {}
    for key, w in seeds.top(n_pos) + seeds.top(n_neg, positive=False):
        similar = []
        for q in dict.fromkeys(seeds.query_names[key]):
            if similar := fm.similar_artists(q):
                break
        for name, match in similar:
            if COLLAB.search(name):
                continue
            c = out.setdefault(norm(name), {"name": name, "score": 0.0, "via": []})
            c["score"] += w * match
            c["via"].append((seeds.name[key], round(w * match, 3)))
    for c in out.values():
        c["via"].sort(key=lambda v: -v[1])
    return out


assert norm("The Field") == norm("field") and norm("Mid-Air Thief") == "midairthief"
assert COLLAB.search("Bladee&Thaiboy Digital") and COLLAB.search("Bladee, ecco2k") and not COLLAB.search("Xaviersobased")


FEAT = re.compile(r"\b(?:feat\.?|ft\.|featuring)\s+([^)\]]+)|[(\[]\s*(?:with|w/)\s+([^)\]]+)", re.I)
PROD = re.compile(r"[(\[]?\s*\b(?:prod\.?|produced)(?:\s+by)?\s+([^)\]]+)", re.I)
PARTS = re.compile(r"\s*(?:,|&|\+|\s(?:x|×|and)\s)\s*", re.I)


def track_credits(artist: str, track: str, standalone: set[str]) -> tuple[list[str], list[str]]:
    """(performers, producers) named in a scrobble. "A & B" is split only when a part is an artist on its own
    (keeps "Tyler, The Creator" / "Earth, Wind & Fire" whole)"""
    def split(s):
        return [p.strip() for p in PARTS.split(PROD.split(s)[0]) if p.strip()]
    parts = split(artist)
    who = parts if len(parts) > 1 and any(norm(p) in standalone for p in parts) else [PROD.split(artist)[0].strip()]
    prods = []
    for text in (artist, track):
        for m in PROD.finditer(text):
            prods += split(m.group(1))
    for m in FEAT.finditer(PROD.sub("", track)):
        who += split(m.group(1) or m.group(2))
    return who, prods


NOT_NAMES = {"me", "you", "him", "her", "them", "us", "myself", "friends", "everyone", "god", "love", "u"}


def scrobble_collabs(db, seeds: Seeds, prod_weight=0.5) -> dict:
    """artists (and producers) credited on tracks of my seed artists in my own scrobbles.
    score = Σ seed_w · log1p(distinct shared tracks); producers count prod_weight"""
    standalone = {norm(r[0]) for r in db.execute("select distinct artist from scrobbles")}
    shared: dict[tuple[str, str], set] = defaultdict(set)
    names: dict[str, str] = {}
    for r in db.execute("select distinct artist, track from scrobbles"):
        if norm(r["artist"]) in seeds.exclude:
            continue  # eval: a hidden artist's own tracks would leak them
        who, prods = track_credits(r["artist"], r["track"], standalone)
        keys = {}
        for n, kind in [(n, "who") for n in who] + [(n, "prod") for n in prods]:
            k = seeds.alias.get(norm(n), norm(n))
            if len(k) > 1 and k not in NOT_NAMES:
                keys.setdefault(k, kind)
                names.setdefault(k, n)
        for a in keys:
            for b, kind in keys.items():
                if a != b:
                    shared[(a, b)].add((r["track"], kind))
    out: dict[str, dict] = {}
    for (a, b), tracks in shared.items():
        w = seeds.weight.get(a, 0.0)
        if w <= 0:
            continue
        n = sum(1 if kind == "who" else prod_weight for _, kind in tracks)
        c = out.setdefault(b, {"name": names[b], "score": 0.0, "via": []})
        c["score"] += w * math.log1p(n)
        c["via"].append((seeds.name.get(a, a), round(w * math.log1p(n), 3)))
    for c in out.values():
        c["via"].sort(key=lambda v: -v[1])
    return out


_st = {"bladee", "yunglean", "ecco2k"}
assert track_credits("Bladee & Yung Lean", "Gotham (prod. Whitearmor)", _st) == (["Bladee", "Yung Lean"], ["Whitearmor"])
assert track_credits("Tyler, The Creator", "HOT WIND BLOWS (Ft. Lil Wayne)", _st) == (["Tyler, The Creator", "Lil Wayne"], [])
assert track_credits("Oklou", "Dance With Me", _st) == (["Oklou"], [])
assert track_credits("Oklou", "take me by the hand (feat. Bladee)", _st) == (["Oklou", "Bladee"], [])
assert track_credits("Yung Lean", "Hurt (feat. Ecco2k) [prod. Gud & Whitearmor]", _st) == (["Yung Lean", "Ecco2k"], ["Gud", "Whitearmor"])


def rym_recs(db, seeds: Seeds) -> dict:
    """artists of rym's own «Sonemic Recommends» list (collaborative filtering over rym users, which we can't do);
    rym's order is its ranking → weight 1/log2(position + 2). empty until the page has been imported"""
    out: dict[str, dict] = {}
    rows = db.execute("select data from rym_recs order by rowid").fetchall()
    for pos, r in enumerate(rows):
        d = json.loads(r["data"])
        w = 1 / math.log2(pos + 2)
        c = out.setdefault(norm(d["artist"]), {"name": d["artist"], "score": 0.0, "via": []})
        c["score"] += w
        c["via"].append(("rym", round(w, 3)))
    return out


def fuse(*fns, k=60, weights=None):
    """(weighted) reciprocal rank fusion of candidate sources; returns a source with the same contract"""
    weights = weights or [1.0] * len(fns)

    def fused(db, seeds):
        out: dict[str, dict] = {}
        for fn, wt in zip(fns, weights):
            ranked = sorted(fn(db, seeds).items(), key=lambda kv: -kv[1]["score"])
            for rank, (key, c) in enumerate(ranked):
                f = out.setdefault(key, {"name": c["name"], "score": 0.0, "via": [], "sources": []})
                f["score"] += wt / (k + rank)
                f["sources"].append(fn.__name__)
                f["via"] = sorted(f["via"] + c["via"], key=lambda v: -v[1])[:10]
        return out
    fused.__name__ = "+".join(fn.__name__ for fn in fns)
    return fused
