"""her spotify playlists → «хочу послушать» (wishlist playlists) and rym recs (rym's own spotify exports).
read through spotify's public embed page (no key); it lists at most 100 tracks per playlist.
each track is resolved to its album on deezer (the album is what goes on the list).

uv run python -m recommender.spotify_import      # then rebuild: uv run python -m recommender.candidates --rebuild
"""
import json
import re
from datetime import datetime, timezone

import httpx

from recommender import candidates, sources, store, text
from recommender.clients.deezer import Deezer
from recommender.clients.lastfm import LastFM

# her «to listen» playlists (user, 2026-11-29)
WISHLIST = {
    "0uPYwwGqFmzj0Hus48TUxD": "срочный зашар", "5jrIyGgSf67fCR6x6lW7QS": "зашар", "6oD4ZMfn3xN1hzs8g3poEr": "надо будем посмотреть",
    "5Qd2cjMVPLKzuwn1zh7fVh": "будем посмотреть", "3lCqLsRXgKVrNyd0W3opV1": "будем посмотреть 2", "6eWpdesImx7Dhlu9duCQcr": "будем посмотреть",
}
# rym's playlists of its recommendations (one track per album); «Sonemic Challenge» left out like on the page
RYM = {"6XoCTVACPOxqoMF5uhH8yQ": "Sonemic Recommends", "78kFOYVJ4sQtrakGsf6Lb5": "Sonemic Listen"}
EMBED_LIMIT = 100


def playlist_tracks(db, playlist_id: str) -> list[tuple[str, str, str | None]]:
    """(first artist, track title, album or None) of a public playlist. a full copy saved from her browser
    (api_cache «spotify:full:<id>», playlists over 100 tracks) wins over the 100-track embed (cached a day)"""
    if full := store.cached(db, "api_cache", f"spotify:full:{playlist_id}"):
        return [(t["artists"][0], t["title"], t.get("album")) for t in full if t.get("artists")]
    key = f"spotify:embed:{playlist_id}"
    if (hit := store.cached(db, "api_cache", key, 1)) is None:
        r = httpx.get(f"https://open.spotify.com/embed/playlist/{playlist_id}", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', r.text, re.S)
        entity = json.loads(m.group(1))["props"]["pageProps"]["state"]["data"]["entity"]
        hit = [{"title": t["title"], "artists": t["subtitle"]} for t in entity.get("trackList", [])]
        with db:
            db.execute("insert or replace into api_cache values (?,?,?)",
                       (key, json.dumps(hit, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return [(t["artists"].replace("\xa0", " ").split(",")[0].strip(), t["title"], None) for t in hit]


def albums(db, ids: dict[str, str]) -> dict[str, dict]:
    """album key → resolved album, for every track of these playlists; notes which playlists hit the 100-track cap"""
    dz, fm, seeds = Deezer(db), LastFM(db), sources.Seeds(db)
    out, capped = {}, []
    for pid, name in ids.items():
        tracks = playlist_tracks(db, pid)
        if len(tracks) == EMBED_LIMIT:
            capped.append(name)
        for artist, title, album in tracks:
            a = candidates.resolve_album(dz, fm, artist, album or title)  # the album name when we have it
            k = sources.norm(a["artist"])
            out.setdefault(text.album_key(seeds.alias.get(k, k), a["title"]), a | {"playlist": name})
    if capped:
        print("only the first 100 tracks of:", ", ".join(capped), "(save a full copy from the browser, see NOTES.md)")
    return out


def main():
    db = store.connect()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lib = sources.library(db, sources.Seeds(db))
    rated_by_artist = [(ak, t) for (ak, t), item in lib.items() if item["rating"] is not None]
    rated_titles = {t for _, t in rated_by_artist if len(t) >= 8}
    # playlists hold tracks from albums i already rated: those aren't «to listen»
    wish = {k: a for k, a in albums(db, WISHLIST).items()
            if not candidates.is_rated(k.split("|", 1)[0], text.norm_title(a["title"]), rated_by_artist, rated_titles)}
    with db:
        db.executemany("insert or ignore into my_wishlist values (?,?,?,?,?,?)",
                       [(k, a["artist"], a["title"], a["cover"], a["url"], now) for k, a in wish.items()])
    recs = albums(db, RYM)
    with db:  # added next to the ones from the rym page; the page import replaces the whole table
        db.executemany("insert or ignore into rym_recs values (?,?,?)",
                       [(k, json.dumps({"artist": a["artist"], "title": a["title"], "cover": a["cover"], "url": a["url"]}, ensure_ascii=False), now)
                        for k, a in recs.items()])
    print(f"wishlist albums: {len(wish)}, rym rec albums: {len(recs)}")


if __name__ == "__main__":
    main()
