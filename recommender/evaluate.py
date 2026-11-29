"""offline evaluation of artist-level candidate sources.

hide a fold of artists the user loves (any album rated >= LIKED) from every seed (ratings and scrobbles),
run the source on the rest, and measure how many hidden artists show up in the top-k of *new* artists.
"""
import json
import random


LIKED = 4.0
FOLDS = 5
KS = (25, 50, 100, 200)


def loved_artists(db, seeds: sources.Seeds) -> list[str]:
    keys = set()
    for r in db.execute("select artists from ratings where rating >= ?", (LIKED,)):
        for a in json.loads(r["artists"]):
            keys.add(seeds.alias[sources.norm(a["latin"] or a["name"])])
    return sorted(keys)


def recall_at_k(source, db, folds=FOLDS, seed=0, **kw) -> dict[int, float]:
    full = sources.Seeds(db)
    loved = loved_artists(db, full)
    random.Random(seed).shuffle(loved)
    hits = {k: 0 for k in KS}
    for i in range(folds):
        held = frozenset(loved[i::folds])
        # every alias that points at a held-out key must be hidden too
        hidden = frozenset(a for a, k in full.alias.items() if k in held)
        s = sources.Seeds(db, exclude_keys=hidden, **kw)
        known = s.known() - hidden
        ranked = [k for k, _ in sorted(source(db, s).items(), key=lambda kv: -kv[1]["score"]) if k not in known]
        for k in KS:
            hits[k] += len(held & {full.alias.get(c, c) for c in ranked[:k]})
    return {k: round(hits[k] / len(loved), 3) for k in KS}




# ---- album level: does the full pipeline (pool + ranking) put held-out albums I liked above ones I didn't? ----
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from recommender import candidates, rank, sources, store, text
from recommender.clients.lastfm import LastFM
from recommender.paths import DATA

DISLIKED = 3.0
RAP = re.compile(r"rap|hip.?hop|trap|plugg|rage|drill|jerk|drain|sigilkore")
SC_RAP = re.compile(r"cloud rap|plugg|rage|jerk|drain|sigilkore|underground hip.?hop|soundcloud rap|hyperpop rap")


def _album_keys(artists, title):
    t = text.norm_title(title or "")
    return {(sources.norm(n), t) for a in artists for n in (a["latin"], a["name"]) if n}


def holdout_pools(db, folds=FOLDS, seed=0):
    """yield (held rows, pool built without them). each fold works on a copy of the db with the held-out
    albums deleted from ratings and their tracks deleted from scrobbles; api caches are copied back"""
    rows = [dict(r) for r in db.execute("select * from ratings where rating is not null and title is not null")]
    random.Random(seed).shuffle(rows)
    tmpdir = Path(tempfile.mkdtemp())
    try:
        for i in range(folds):
            held = rows[i::folds]
            path = tmpdir / f"fold{i}.db"
            dst = sqlite3.connect(path)
            db.backup(dst)
            dst.close()
            tmp = store.connect(path)
            keys = set().union(*(_album_keys(json.loads(r["artists"]), r["title"]) for r in held))
            gone = [(r["uts"], r["artist"], r["track"]) for r in tmp.execute("select uts, artist, album, track from scrobbles")
                    if (sources.norm(r["artist"]), text.norm_title(r["album"] or "")) in keys]
            with tmp:
                tmp.executemany("delete from ratings where album_id = ?", [(r["album_id"],) for r in held])
                tmp.executemany("delete from scrobbles where uts = ? and artist = ? and track = ?", gone)
                # a hidden album must not stay «любимое» either (it would count as an unrated favourite and lift its artist)
                tmp.executemany("delete from favorites where key = ?", [(f"{a}|{t}",) for a, t in keys])
            pool = candidates.build_pool(tmp)
            with db:
                for t in ("lastfm_cache", "api_cache"):
                    db.executemany(f"insert or ignore into {t} values (?, ?, ?)",
                                   tmp.execute(f"select * from {t}").fetchall())
            tmp.close()
            path.unlink()  # one ~265 MB copy at a time
            yield held, pool
    finally:
        shutil.rmtree(tmpdir)


def match_held(held, pool):
    """index of each held-out album in the pool (or None)"""
    where = {}
    for j, p in enumerate(pool):
        where.setdefault((p["artist_key"], text.norm_title(p["title"])), j)
        where.setdefault((sources.norm(p["artist"]), text.norm_title(p["title"])), j)
    out = []
    for r in held:
        j = next((where[k] for k in _album_keys(json.loads(r["artists"]), r["title"]) if k in where), None)
        out.append(j)
    return out


def segment(fm, artists) -> str:
    tags = " ".join(t for t, _ in fm.artist_tags((artists[0]["latin"] or artists[0]["name"]))[:6])
    return "sc rap" if SC_RAP.search(tags) else "rap" if RAP.search(tags) else "other"


BASELINES = {
    "random": lambda pool, rng: rng.random(len(pool)),
    "popular": lambda pool, rng: np.log1p([p["fans"] or 0 for p in pool]),  # most deezer fans first
}


def album_metrics(folds_data, fm, explore=0.5, niche=0.5, w=rank.FIT_WEIGHTS, baseline=None):
    """per segment: share of liked held-out albums that reach the pool; mean score percentile of liked vs disliked
    among all candidates; auc liked-vs-disliked; share of liked in the top 100"""
    acc = {}
    for held, pool, idx in folds_data:
        if baseline:
            s = BASELINES[baseline](pool, np.random.default_rng(0))
        else:
            f = rank.features(pool, explore, niche, w)
            s = np.where(f["keep"], f["score"], -np.inf)
        pct = rank._pct(s)
        top = set(np.argsort(-s)[:100])
        for r, j in zip(held, idx):
            liked, disliked = r["rating"] >= LIKED, r["rating"] <= DISLIKED
            if not (liked or disliked):
                continue
            for seg in ("all", segment(fm, json.loads(r["artists"]))):
                a = acc.setdefault(seg, {"liked": 0, "liked_in_pool": 0, "liked_top100": 0, "lp": [], "dp": []})
                if liked:
                    a["liked"] += 1
                if j is None:
                    continue
                if liked:
                    a["liked_in_pool"] += 1
                    a["liked_top100"] += j in top
                    a["lp"].append(pct[j])
                else:
                    a["dp"].append(pct[j])
    out = {}
    for seg, a in acc.items():
        lp, dp = np.array(a["lp"]), np.array(a["dp"])
        auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in lp for y in dp])) if len(lp) and len(dp) else float("nan")
        out[seg] = {"liked": a["liked"], "in_pool": round(a["liked_in_pool"] / max(a["liked"], 1), 2),
                    "top100": round(a["liked_top100"] / max(a["liked"], 1), 2),
                    "liked_pct": round(float(lp.mean()), 2) if len(lp) else None,
                    "disliked_pct": round(float(dp.mean()), 2) if len(dp) else None, "n_disliked": len(dp), "auc": round(auc, 2)}
    return out


def album_eval(db, cache=DATA / "eval_pools.json"):
    """pools per fold are slow to build; cached so ranking changes can be re-scored instantly (delete to rebuild)"""
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        data = [{"held": held, "pool": pool} for held, pool in holdout_pools(db)]
        cache.write_text(json.dumps(data, ensure_ascii=False))
    return [(d["held"], d["pool"], match_held(d["held"], d["pool"])) for d in data]


if __name__ == "__main__":
    import sys
    db = store.connect()
    if "albums" in sys.argv:
        fm = LastFM(db)
        data = album_eval(db)
        for ex in (0.0, 0.5, 1.0):
            print(f"explore {ex}:")
            for seg, m in sorted(album_metrics(data, fm, explore=ex).items()):
                print(f"  {seg:7} {m}")
        for b in BASELINES:
            print(f"baseline {b}:")
            for seg, m in sorted(album_metrics(data, fm, baseline=b).items()):
                print(f"  {seg:7} {m}")
    else:
        print(f"loved artists: {len(loved_artists(db, sources.Seeds(db)))}")
        from recommender.clients.deezer import deezer_similar
        for fn in (sources.scrobble_collabs, sources.fuse(sources.lastfm_similar, deezer_similar),
                   sources.fuse(sources.lastfm_similar, deezer_similar, sources.scrobble_collabs)):
            print(f"{fn.__name__} recall@k:", recall_at_k(fn, db), flush=True)


def robustness(db, noise=0.15, runs=3, top=50, seed=0, steps=(-1.0, -0.5, 0.5, 1.0)):
    """how much the top of the list moves when a share of my ratings is randomly nudged by ±0.5–1 star
    (stand-in for careless or outdated ratings). returns overlap of the top-`top` with the clean run per noisy run"""
    def top_keys(pool):
        f = rank.features(pool, 0.5, 0.5)
        order = [i for i in np.argsort(-f["score"]) if f["keep"][i]]
        return {text.album_key(pool[i]["artist_key"], pool[i]["title"]) for i in order[:top]}

    clean = top_keys(candidates.build_pool(db))
    rng = random.Random(seed)
    out = []
    tmpdir = Path(tempfile.mkdtemp())
    try:
        for i in range(runs):
            path = tmpdir / f"noisy{i}.db"
            dst = sqlite3.connect(path)
            db.backup(dst)
            dst.close()
            tmp = store.connect(path)
            rows = tmp.execute("select album_id, rating from ratings where rating is not null").fetchall()
            with tmp:
                for r in rng.sample(rows, int(noise * len(rows))):
                    new = min(5.0, max(0.5, r["rating"] + rng.choice(steps)))
                    tmp.execute("update ratings set rating = ? where album_id = ?", (new, r["album_id"]))
            out.append(round(len(clean & top_keys(candidates.build_pool(tmp))) / top, 2))
            tmp.close()
    finally:
        shutil.rmtree(tmpdir)
    return out
