import json
import time
from datetime import datetime, timezone
from recommender import store
from recommender.paths import ENV, PROFILE_ENV

import httpx

API = "https://ws.audioscrobbler.com/2.0/"
MIN_INTERVAL = 0.25  # last.fm asks for no more than ~5 req/s
RETRYABLE = {8, 11, 16, 29}  # operation failed, service offline, temporary error, rate limit
MAX_AGE_DAYS = {"artist.getSimilar": 30, "artist.getTopAlbums": 30}  # change as artists release / scenes move


def env() -> dict[str, str]:
    """.env, then the profile's overrides (its RYM_USER / LASTFM_USER)"""
    out = {}
    for path in (ENV, PROFILE_ENV):
        if path and path.exists():
            out |= dict(l.split("=", 1) for l in path.read_text().split() if "=" in l)
    return out


class LastFM:
    def __init__(self, db):
        e = env()
        self.key, self.user, self.db = e["LASTFM_API_KEY"], e["LASTFM_USER"], db
        self.http = httpx.Client(timeout=30, headers={"User-Agent": "rym-personal-recommender/0.1"})
        self._last = 0.0

    def call(self, method: str, cache: bool = True, **params) -> dict:
        key = method + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        if cache and (hit := store.cached(self.db, "lastfm_cache", key, MAX_AGE_DAYS.get(method))) is not None:
            return hit
        data = {"error": "no response"}
        for attempt in range(5):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.http.get(API, params={"method": method, "api_key": self.key, "format": "json", **params})
                data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"error": -r.status_code}
            except (httpx.HTTPError, ValueError):  # dropped connection, timeout, broken body
                time.sleep(2 ** attempt + 2)
                continue
            if data.get("error") in RETRYABLE or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            break
        if "error" in data and data["error"] != 6:  # 6 = not found: a real answer, cache it
            if cache and (old := store.stale(self.db, "lastfm_cache", key)) is not None:
                return old  # refresh failed: an old answer beats a crashed rebuild
            raise RuntimeError(f"last.fm {method} {params}: {data}")
        if cache:
            with self.db:
                self.db.execute("insert or replace into lastfm_cache values (?,?,?)",
                                (key, json.dumps(data, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return data

    def recent_tracks(self, since_uts: int):
        """scrobbles after since_uts, oldest first; never cached (it's the live feed)"""
        page, pages = 1, 1
        out = []
        while page <= pages:
            d = self.call("user.getRecentTracks", cache=False, user=self.user, limit=200, page=page, **{"from": since_uts + 1})
            rt = d["recenttracks"]
            pages = int(rt["@attr"]["totalPages"])
            out += [t for t in rt["track"] if "date" in t]
            page += 1
        return out[::-1]

    def similar_artists(self, artist: str) -> list[tuple[str, float]]:
        d = self.call("artist.getSimilar", artist=artist, autocorrect=1, limit=100)
        return [(a["name"], float(a["match"])) for a in d.get("similarartists", {}).get("artist", [])]

    def artist_tags(self, artist: str) -> list[tuple[str, int]]:
        d = self.call("artist.getTopTags", artist=artist, autocorrect=1)
        return [(t["name"].lower(), int(t["count"])) for t in d.get("toptags", {}).get("tag", [])]

    def album_tags(self, artist: str, album: str) -> list[tuple[str, int]]:
        d = self.call("album.getTopTags", artist=artist, album=album, autocorrect=1)
        tags = d.get("toptags", {}).get("tag", [])
        return [(t["name"].lower(), int(t["count"])) for t in (tags if isinstance(tags, list) else [tags])]

    def top_albums(self, artist: str) -> list[tuple[str, int]]:
        d = self.call("artist.getTopAlbums", artist=artist, autocorrect=1, limit=100)
        return [(a["name"], int(a["playcount"])) for a in d.get("topalbums", {}).get("album", [])]

    def album_info(self, artist: str, album: str) -> dict:
        return self.call("album.getInfo", artist=artist, album=album, autocorrect=1).get("album", {})


def cover(info: dict) -> str | None:
    """largest image url of an album.getInfo answer"""
    return next((im["#text"] for im in reversed(info.get("image", [])) if im.get("#text")), None)
