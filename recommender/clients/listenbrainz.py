"""listenbrainz lb-radio similar artists (keyless, built from listening sessions) + musicbrainz ids. cached in api_cache.

listenbrainz_similar(db, seeds): candidate source, same contract as sources.lastfm_similar.
lb-radio returns an unranked set (keyed by mbid), so every similar artist gets the seed's weight / sqrt(set size).
the labs similar-artists dataset is empty for this scene (checked 2026-11-29), lb-radio is not.
"""
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone

import httpx

from recommender.sources import Seeds, norm

LB = "https://api.listenbrainz.org/1"
MB = "https://musicbrainz.org/ws/2"
N_SEEDS = 300
MODE = "easy"


class ListenBrainz:
    def __init__(self, db):
        self.db = db
        self.http = httpx.Client(timeout=30, headers={"User-Agent": "rym-personal-recommender/0.1"})
        self._last = {"lb": 0.0, "mb": 0.0}

    def _get(self, service: str, url: str, interval: float, **params):
        key = f"{service}:{url}?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        if row := self.db.execute("select response from api_cache where key = ?", (key,)).fetchone():
            return json.loads(row[0])
        for attempt in range(6):
            wait = self._last[service] + interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[service] = time.monotonic()
            try:
                r = self.http.get(url, params=params)
            except httpx.HTTPError:  # dropped connection / timeout: retry, never cache
                time.sleep(2 ** attempt + 2)
                continue
            if r.status_code in (429, 503) or r.status_code >= 500:  # musicbrainz says 503 when busy
                time.sleep(2 ** attempt + 2)
                continue
            break
        else:
            return {}  # gave up: unknown for now, not cached
        if r.status_code == 200:
            try:
                data = r.json()
            except ValueError:
                return {}  # empty 200 body happens under load: treat as unknown, don't cache
        else:
            data = {}  # 400/404 = unknown mbid: a real answer
        with self.db:
            self.db.execute("insert or replace into api_cache values (?,?,?)",
                            (key, json.dumps(data, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return data

    def mb_artist(self, name: str) -> str | None:
        hits = self._get("mb", f"{MB}/artist", 1.1, query=f'artist:"{name}"', fmt="json", limit=5).get("artists", [])
        exact = [a for a in hits if norm(a["name"]) == norm(name) or any(norm(x.get("name", "")) == norm(name) for x in a.get("aliases", []))]
        return max(exact, key=lambda a: a.get("score", 0))["id"] if exact else None

    def similar(self, mbid: str) -> list[tuple[str, int]]:
        d = self._get("lb", f"{LB}/lb-radio/artist/{mbid}", 0.5, mode=MODE, max_similar_artists=100,
                      max_recordings_per_artist=1, pop_begin=0, pop_end=100)
        out = []
        for amb, recs in (d.items() if isinstance(d, dict) else []):
            if amb != mbid and recs:
                out.append((recs[0]["similar_artist_name"], recs[0].get("total_listen_count", 0)))
        return out


def scrobble_mbids(db, seeds: Seeds) -> dict[str, str]:
    """artist key → most common last.fm artist mbid in my scrobbles"""
    votes: dict[str, Counter] = {}
    for r in db.execute("select artist, artist_mbid, count(*) n from scrobbles where artist_mbid is not null group by artist, artist_mbid"):
        k = seeds.alias.get(norm(r[0]), norm(r[0]))
        votes.setdefault(k, Counter())[r[1]] += r[2]
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}


def listenbrainz_similar(db, seeds: Seeds, n_pos=N_SEEDS) -> dict:
    lb = ListenBrainz(db)
    mbids = scrobble_mbids(db, seeds)
    out: dict[str, dict] = {}
    for key, w in seeds.top(n_pos):
        mbid = mbids.get(key) or next((m for q in dict.fromkeys(seeds.query_names[key]) if (m := lb.mb_artist(q))), None)
        if not mbid:
            continue
        sim = lb.similar(mbid)
        for name, _ in sim:
            c = out.setdefault(norm(name), {"name": name, "score": 0.0, "via": []})
            contrib = w / math.sqrt(len(sim))
            c["score"] += contrib
            c["via"].append((seeds.name[key], round(contrib, 3)))
    for c in out.values():
        c["via"].sort(key=lambda v: -v[1])
    return out


if __name__ == "__main__":
    from recommender import store
    db = store.connect()
    s = Seeds(db)
    known = s.known()
    res = listenbrainz_similar(db, s)
    new = sorted(((k, c) for k, c in res.items() if k not in known), key=lambda kv: -kv[1]["score"])
    print(len(res), "candidates,", len(new), "new")
    for k, c in new[:50]:
        print(f"{c['score']:6.2f}  {c['name']}  ← {[v[0] for v in c['via'][:3]]}")
