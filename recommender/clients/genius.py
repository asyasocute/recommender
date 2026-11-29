"""genius api (client access token in .env as GENIUS_TOKEN), cached in api_cache.

genius_graph(db, seeds): candidate source over the producer / feature graph
  hop 1: artists featured on my seed artists' popular songs, and their producers
  hop 2: other artists those producers made songs for (producers who work with everyone count less)
"""
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx

from recommender.clients.lastfm import env
from recommender.sources import Seeds, norm

API = "https://api.genius.com"
MIN_INTERVAL = 0.4
N_SEEDS = 150
SONGS_PER_SEED = 10
N_PRODUCERS = 120
PRODUCER_SONGS = 50


class Genius:
    def __init__(self, db):
        self.db = db
        self.http = httpx.Client(timeout=30, headers={"User-Agent": "rym-personal-recommender/0.1",
                                                      "Authorization": f"Bearer {env()['GENIUS_TOKEN']}"})
        self._last = 0.0

    def get(self, path: str, **params) -> dict:
        key = "genius:" + path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        if row := self.db.execute("select response from api_cache where key = ?", (key,)).fetchone():
            return json.loads(row[0])
        for attempt in range(5):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.http.get(API + path, params=params)
            except httpx.HTTPError:  # dropped connection / timeout
                time.sleep(2 ** attempt + 3)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt + 3)
                continue
            break
        else:
            return {}  # gave up for now; not cached
        if r.status_code == 404:
            data = {}
        else:
            r.raise_for_status()
            data = r.json()["response"]
        with self.db:
            self.db.execute("insert or replace into api_cache values (?,?,?)",
                            (key, json.dumps(data, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return data

    def find_artist(self, names: list[str]) -> dict | None:
        """exact normalized name match on a search hit's primary artist"""
        for name in names:
            for hit in self.get("/search", q=name).get("hits", []):
                a = hit["result"]["primary_artist"]
                if norm(a["name"]) == norm(name):
                    return {"id": a["id"], "name": a["name"]}
        return None

    def artist_songs(self, artist_id: int, n: int) -> list[dict]:
        return self.get(f"/artists/{artist_id}/songs", sort="popularity", per_page=n).get("songs", [])

    def song(self, song_id: int) -> dict:
        return self.get(f"/songs/{song_id}", text_format="plain").get("song", {})


def genius_graph(db, seeds: Seeds, n_seeds=N_SEEDS, verbose=False) -> dict:
    g = Genius(db)
    out: dict[str, dict] = {}

    def add(name, score, via):
        c = out.setdefault(norm(name), {"name": name, "score": 0.0, "via": []})
        c["score"] += score
        c["via"].append((via, round(score, 3)))

    producers: dict[int, dict] = {}  # id → name, score, via seeds
    for i, (key, w) in enumerate(seeds.top(n_seeds)):
        a = g.find_artist(list(dict.fromkeys(seeds.query_names[key])))
        if not a:
            continue
        feats, prods = defaultdict(int), defaultdict(int)
        names = {}
        for s in g.artist_songs(a["id"], SONGS_PER_SEED):
            if s["primary_artist"]["id"] != a["id"]:
                continue
            song = g.song(s["id"])
            for f in song.get("featured_artists", []):
                feats[f["id"]] += 1
                names[f["id"]] = f["name"]
            for p in song.get("producer_artists", []):
                if p["id"] != a["id"]:
                    prods[p["id"]] += 1
                    names[p["id"]] = p["name"]
        for fid, n in feats.items():
            add(names[fid], w * math.log1p(n), seeds.name[key])
        for pid, n in prods.items():
            p = producers.setdefault(pid, {"name": names[pid], "score": 0.0, "via": []})
            p["score"] += w * math.log1p(n)
            p["via"].append(seeds.name[key])
            add(names[pid], 0.5 * w * math.log1p(n), seeds.name[key])  # the producer as an artist in their own right
        if verbose and i % 25 == 0:
            print(f"genius seeds {i}/{n_seeds}", flush=True)

    for pid, p in sorted(producers.items(), key=lambda kv: -kv[1]["score"])[:N_PRODUCERS]:
        made_for = defaultdict(int)
        for s in g.artist_songs(pid, PRODUCER_SONGS):
            if s["primary_artist"]["id"] != pid:
                made_for[s["primary_artist"]["name"]] += 1
        spread = math.log2(2 + len(made_for))  # a producer who works with everyone says little about any one of them
        for name, n in made_for.items():
            add(name, p["score"] * math.log1p(n) / spread, f"{p['via'][0]} → prod. {p['name']}")
    for c in out.values():
        c["via"].sort(key=lambda v: -v[1])
    return out


if __name__ == "__main__":
    from recommender import store
    db = store.connect()
    s = Seeds(db)
    known = s.known()
    res = genius_graph(db, s, verbose=True)
    new = sorted(((k, c) for k, c in res.items() if k not in known), key=lambda kv: -kv[1]["score"])
    print(len(res), "candidates,", len(new), "new")
    for k, c in new[:50]:
        print(f"{c['score']:6.2f}  {c['name']}  ← {c['via'][:3]}")
