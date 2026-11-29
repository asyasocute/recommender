"""data for the «карта» tab: taste map (t-sne 2d/3d of rated albums + current recs), artist graph, listening over time,
rating stats, cover wall. built once per rebuild (slow: t-sne, last.fm covers), the page only draws it.

uv run python -m recommender.viz
"""
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from recommender import candidates, rank, sources, store
from recommender.clients.lastfm import LastFM, cover
from recommender.text import clean_tags

N_RECS = 60
N_GRAPH_ARTISTS = 70
N_TIME_TAGS = 7
N_MODES = candidates.N_MODES
SAME_TAG = {"hip-hop": "hip hop", "rap": "hip hop", "hiphop": "hip hop", "electronica": "electronic", "indie rock": "indie", "alternative rock": "alternative"}


def _unit(Y: np.ndarray) -> np.ndarray:
    """each axis scaled to 0..1 between its 1st and 99th percentile (a lone far-off album would squash the rest), clipped"""
    lo, hi = np.percentile(Y, 1, axis=0), np.percentile(Y, 99, axis=0)
    return np.round(np.clip((Y - lo) / np.where(hi > lo, hi - lo, 1), 0, 1), 4)


def taste(db, fm, seeds, lib, pool) -> dict:
    rated = [(item, candidates.album_tags(fm, item["queries"], item["title"])) for item in sources.unique(lib)
             if item["rating"] is not None and item["title"]]
    rated = [(item, t) for item, t in rated if t]
    recs = [p for p in rank.rank(pool, 0.5, 0.5, N_RECS, rng_seed=0) if p["tags"]] if pool else []
    dv = DictVectorizer()
    X = normalize(TfidfTransformer().fit_transform(dv.fit_transform([t for _, t in rated] + [p["tags"] for p in recs])))
    D = X.toarray()
    xy = _unit(TSNE(2, perplexity=30, init="pca", metric="cosine", random_state=0).fit_transform(D))
    xyz = _unit(TSNE(3, perplexity=30, init="pca", metric="cosine", random_state=0).fit_transform(D))
    W = NMF(N_MODES, init="nndsvda", max_iter=500, random_state=0).fit(X)
    names = dv.get_feature_names_out()
    labels = [", ".join(names[np.argsort(-c)[:2]]) for c in W.components_]
    mode = W.transform(X).argmax(1)

    points = []
    for i, (item, tags) in enumerate(rated):
        info = fm.album_info(item["queries"][0], item["title"])
        points.append({"a": item["queries"][0], "t": item["title"], "r": item["rating"], "m": int(mode[i]),
                       "c": cover(info), "tags": [t for t, _ in sorted(tags.items(), key=lambda kv: -kv[1])[:4]]})
    for p in recs:
        points.append({"a": p["artist"], "t": p["title"], "r": None, "m": None, "c": p.get("cover"), "rec": True,
                       "tags": p.get("top_tags", [])[:4]})
    for p, a, b in zip(points, xy, xyz):
        p["xy"], p["xyz"] = a.tolist(), b.tolist()
    islands = []
    for m, label in enumerate(labels):
        idx = [i for i in range(len(rated)) if mode[i] == m]
        if len(idx) >= 5:
            r = [rated[i][0]["rating"] for i in idx]
            islands.append({"m": m, "label": label, "n": len(idx), "avg": round(float(np.mean(r)), 2),
                            "xy": np.median(xy[idx], 0).tolist(), "xyz": np.median(xyz[idx], 0).tolist()})
    return {"points": points, "islands": islands, "mean": round(float(np.mean([it["rating"] for it, _ in rated])), 2)}


def graph(db, fm, seeds, lib, pool) -> dict:
    """my top artists linked by last.fm similarity, plus the new artists of the current recs hung on the seeds they came via"""
    plays = Counter(sources.norm(r[0]) for r in db.execute("select artist from scrobbles"))
    ratings = defaultdict(list)
    for (k, _), item in lib.items():
        if item["rating"] is not None:
            ratings[k].append(item["rating"])
    nodes = {k: {"id": k, "name": seeds.name[k], "plays": plays.get(k, 0), "rating": round(float(np.mean(ratings[k])), 2) if k in ratings else None}
             for k, _ in seeds.top(N_GRAPH_ARTISTS)}
    edges = set()
    for k in list(nodes):
        for name, match in fm.similar_artists(nodes[k]["name"])[:50]:
            j = seeds.alias.get(sources.norm(name), sources.norm(name))
            if j in nodes and j != k and match >= 0.15:
                edges.add(tuple(sorted((k, j))))
    for p in rank.rank(pool, 0.5, 0.5, 30, rng_seed=0) if pool else []:
        if p["known_artist"]:
            continue
        k = p["artist_key"]
        links = [seeds.alias.get(sources.norm(n), sources.norm(n)) for n, _ in p.get("via", [])]
        links = [j for j in links if j in nodes]
        if links:
            nodes[k] = {"id": k, "name": p["artist"], "plays": 0, "rating": None, "rec": True, "album": p["title"]}
            edges.update(tuple(sorted((k, j))) for j in links)
    mean = np.mean([item["rating"] for item in sources.unique(lib) if item["rating"] is not None])
    return {"nodes": list(nodes.values()), "edges": [list(e) for e in edges], "mean": round(float(mean), 2)}


def listening(db, fm) -> dict:
    """scrobbles per day (calendar) and per month by the artist's main tag (top tags + «другое»)"""
    rows = db.execute("select uts, artist from scrobbles").fetchall()
    days = Counter(datetime.fromtimestamp(r[0], timezone.utc).date().isoformat() for r in rows)
    per_artist = Counter(r[1] for r in rows)
    tags_of = {}
    for artist, n in per_artist.items():
        if n >= 10:  # rarely played artists aren't worth a last.fm call each; they go to «другое»
            tags = clean_tags(fm.artist_tags(artist))
            tags_of[artist] = list(dict.fromkeys(SAME_TAG.get(t, t) for t in sorted(tags, key=lambda t: -tags[t])[:3]))
    totals = Counter()
    for artist, tags in tags_of.items():
        for t in tags:
            totals[t] += per_artist[artist]
    top = [t for t, _ in totals.most_common(N_TIME_TAGS)]
    # each artist goes to the first of its own top-3 tags that made the list
    main_tag = {a: next((t for t in tags if t in top), None) for a, tags in tags_of.items()}
    months = defaultdict(Counter)
    for uts, artist in rows:
        t = main_tag.get(artist)
        months[datetime.fromtimestamp(uts, timezone.utc).strftime("%Y-%m")][t if t in top else "другое"] += 1
    return {"days": dict(sorted(days.items())), "tags": top + ["другое"],
            "months": [{"m": m, **c} for m, c in sorted(months.items())], "discovery": discovery(rows)}


BREADTH_SAMPLE = 500
FRESH_DAYS = 90


def _rarefied(counts: list[int], n: int) -> float:
    """expected distinct artists in a random sample of n plays (rarefaction): breadth that doesn't grow with volume"""
    N = sum(counts)
    lc = lambda a, b: math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)
    return sum(1 - (math.exp(lc(N - c, n) - lc(N, n)) if N - c >= n else 0.0) for c in counts)


def discovery(rows) -> list[dict]:
    """per month: breadth (artists per BREADTH_SAMPLE plays) and share of plays by artists first heard in the last
    FRESH_DAYS. months inside the first FRESH_DAYS of the history are left out (everything looks fresh there)"""
    first, per = {}, defaultdict(Counter)
    fresh = Counter()
    rows = sorted((r[0], r[1]) for r in rows)  # (uts, artist), oldest first
    start = rows[0][0] if rows else 0
    for uts, artist in rows:
        first.setdefault(artist, uts)
        m = datetime.fromtimestamp(uts, timezone.utc).strftime("%Y-%m")
        per[m][artist] += 1
        fresh[m] += uts - first[artist] <= FRESH_DAYS * 86400
    out = []
    for m in sorted(per):
        if datetime.strptime(m, "%Y-%m").replace(tzinfo=timezone.utc).timestamp() < start + FRESH_DAYS * 86400:
            continue
        total = sum(per[m].values())
        if total >= BREADTH_SAMPLE:
            out.append({"m": m, "breadth": round(_rarefied(list(per[m].values()), BREADTH_SAMPLE), 1),
                        "fresh": round(fresh[m] / total, 3), "plays": total})
    return out


assert abs(_rarefied([1] * 10, 5) - 5) < 1e-9 and abs(_rarefied([10], 5) - 1) < 1e-9


def stats(db, taste_data) -> dict:
    rated = [p for p in taste_data["points"] if p["r"] is not None]
    hist = Counter(p["r"] for p in rated)
    titles = {r["album_id"]: (json.loads(r["artists"])[0]["name"], r["title"]) for r in db.execute("select album_id, artists, title from ratings")}
    changes, last = [], {}
    for r in db.execute("select album_id, rating, seen_at from rating_history order by seen_at"):
        prev = last.get(r["album_id"])
        if prev is not None and r["rating"] is not None and prev != r["rating"] and r["album_id"] in titles:
            changes.append({"a": titles[r["album_id"]][0], "t": titles[r["album_id"]][1], "from": prev, "to": r["rating"], "at": r["seen_at"][:10]})
        if r["rating"] is not None:
            last[r["album_id"]] = r["rating"]
    return {"hist": [[k, hist[k]] for k in sorted(hist)], "islands": sorted(taste_data["islands"], key=lambda i: -i["avg"]),
            "changes": changes[::-1], "n": len(rated), "mean": taste_data["mean"]}


def build(db) -> dict:
    fm, seeds = LastFM(db), sources.Seeds(db)
    lib, pool = sources.library(db, seeds), candidates.load_pool(db)
    t = taste(db, fm, seeds, lib, pool)
    return {"taste": t, "graph": graph(db, fm, seeds, lib, pool), "time": listening(db, fm), "stats": stats(db, t)}


def save(db, data):
    with db:
        db.execute("create table if not exists viz (built_at text, data json)")
        db.execute("delete from viz")
        db.execute("insert into viz values (?,?)", (datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(data, ensure_ascii=False)))


def load(db) -> tuple[str, dict] | None:
    try:
        row = db.execute("select built_at, data from viz").fetchone()
    except Exception:
        return None
    return (row[0], json.loads(row[1])) if row else None


if __name__ == "__main__":
    db = store.connect()
    data = build(db)
    save(db, data)
    print(f"points {len(data['taste']['points'])}, islands {len(data['taste']['islands'])}, "
          f"graph {len(data['graph']['nodes'])}/{len(data['graph']['edges'])}, days {len(data['time']['days'])}")
