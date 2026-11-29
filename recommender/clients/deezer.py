"""deezer public api (no key): artist search, related artists, discography. responses cached in api_cache."""
import json
import math
import time
from datetime import datetime, timezone

import httpx

from recommender import store
from recommender.sources import COLLAB, Seeds, norm

API = "https://api.deezer.com"
MIN_INTERVAL = 0.15  # documented limit: 50 requests / 5 s
# discographies, related artists and search results change (new releases); album details don't
MAX_AGE_DAYS = {"/artist/": 30, "/search": 30}


class Deezer:
    def __init__(self, db):
        self.db = db
        self.http = httpx.Client(timeout=30, headers={"User-Agent": "rym-personal-recommender/0.1"})
        self._last = 0.0

    def get(self, path: str, max_age: float | None = None, **params) -> dict:
        """max_age (days) overrides MAX_AGE_DAYS for this call (new releases want yesterday's discography, not last month's)"""
        key = "deezer:" + path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        if max_age is None:
            max_age = next((d for prefix, d in MAX_AGE_DAYS.items() if path.startswith(prefix)), None)
        if (hit := store.cached(self.db, "api_cache", key, max_age)) is not None:
            return hit
        data = None
        for attempt in range(5):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                data = self.http.get(API + path, params=params).json()
            except (httpx.HTTPError, ValueError):  # dropped connection, timeout, html error page
                data = None
                time.sleep(2 ** attempt + 2)
                continue
            # code 4 = quota exceeded; back off and retry
            if isinstance(data, dict) and data.get("error", {}).get("code") == 4:
                time.sleep(2 ** attempt + 5)
                continue
            break
        if data is None or "error" in data and data["error"].get("code") != 800:  # 800 = no data: a real answer
            if (old := store.stale(self.db, "api_cache", key)) is not None:
                return old  # refresh failed: an old answer beats a crashed rebuild
            raise RuntimeError(f"deezer {path} {params}: {data}")
        with self.db:
            self.db.execute("insert or replace into api_cache values (?,?,?)",
                            (key, json.dumps(data, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return data

    def find_artist(self, names: list[str]) -> dict | None:
        """exact normalized name match only; among homonyms take the most-followed"""
        for name in names:
            hits = [a for a in self.get("/search/artist", q=name, limit=10).get("data", []) if norm(a["name"]) == norm(name)]
            if hits:
                return max(hits, key=lambda a: a["nb_fan"])
        return None

    def related(self, artist_id: int) -> list[dict]:
        return self.get(f"/artist/{artist_id}/related", limit=50).get("data", [])

    def albums(self, artist_id: int, max_age: float | None = None) -> list[dict]:
        return self.get(f"/artist/{artist_id}/albums", max_age=max_age, limit=100).get("data", [])


def rank_weight(rank: int) -> float:
    return 1 / math.log2(rank + 2)


def deezer_similar(db, seeds: Seeds, n_pos=300, n_neg=60) -> dict:
    dz = Deezer(db)
    out: dict[str, dict] = {}
    for key, w in seeds.top(n_pos) + seeds.top(n_neg, positive=False):
        artist = dz.find_artist(list(dict.fromkeys(seeds.query_names[key])))
        if not artist:
            continue
        for rank, a in enumerate(dz.related(artist["id"])):
            if COLLAB.search(a["name"]):
                continue
            c = out.setdefault(norm(a["name"]), {"name": a["name"], "score": 0.0, "via": [], "deezer_id": a["id"], "fans": a["nb_fan"]})
            c["score"] += w * rank_weight(rank)
            c["via"].append((seeds.name[key], round(w * rank_weight(rank), 3)))
    for c in out.values():
        c["via"].sort(key=lambda v: -v[1])
    return out


assert rank_weight(0) == 1.0 and rank_weight(2) == 0.5
