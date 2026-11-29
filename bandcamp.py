import csv
import hashlib
import html
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from sync import latest_export

ROOT = Path(__file__).parent
CACHE = ROOT / "cache" / "bandcamp"
OUT = ROOT / "data" / "bandcamp_candidates.json"
UA = "Mozilla/5.0 (compatible; personal-music-recommender/0.1; research prototype)"
DELAY = (2.0, 4.0)

_client = httpx.Client(headers={"User-Agent": UA}, follow_redirects=True, timeout=30)
_last = 0.0
requests_made = 0


class Blocked(Exception):
    pass


def fetch(url: str, body: dict | None = None) -> str:
    global _last, requests_made
    payload = json.dumps(body, sort_keys=True) if body is not None else ""
    path = CACHE / (hashlib.sha256(f"{url}\n{payload}".encode()).hexdigest() + ".txt")
    if path.exists():
        return path.read_text()
    wait = _last + random.uniform(*DELAY) - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    if body is None:
        r = _client.get(url)
    else:
        r = _client.post(url, content=payload, headers={"Content-Type": "application/json"})
    _last = time.monotonic()
    requests_made += 1
    # bandcamp.com/search serves a JS "Client Challenge" with status 200
    if r.status_code in (403, 429) or "<title>Client Challenge</title>" in r.text:
        raise Blocked(f"http {r.status_code}: {url}")
    if r.status_code != 404:
        r.raise_for_status()
    text = r.text if r.status_code == 200 else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", html.unescape(s).casefold()) if not unicodedata.combining(c))
    s = unicodedata.normalize("NFKC", s)  # recompose hangul jamo
    return re.sub(r"[\W_]+", "", s) or re.sub(r"\s+", "", s)  # keep symbol-only titles like '♡'



def variants(s: str) -> set[str]:
    """'공중도둑 (Mid-Air Thief)' -> full, outside and inside the parens."""
    s = html.unescape(s)
    out = {s, re.sub(r"\s*\([^)]*\)", "", s), *re.findall(r"\(([^)]*)\)", s)}
    return {n for n in map(norm, out) if n}


VERSION = re.compile(r"instrumental|slowed|sped.?up|bootleg|remix|chopped|screwed|reverb|nightcore|karaoke|tribute|acapella|a cappella|\b8d\b", re.I)


def official(url: str, artists: list[str]) -> bool:
    """Subdomain looks like the artist's own page (vs. a label, or a fan re-upload like moneystorearchive)."""
    sub = norm(url.split("//", 1)[1].split(".", 1)[0])
    return any(v in sub or sub in v for a in artists for v in variants(a))


def find_album(artist: str | list[str], title: str) -> str | None:
    names = [artist] if isinstance(artist, str) else artist
    text = f"{html.unescape(names[0])} {html.unescape(title)}"
    body = {"search_text": text, "search_filter": "a", "full_page": False, "fan_id": None}
    res = json.loads(fetch("https://bandcamp.com/api/bcsearch_public_api/1/autocomplete_elastic", body))
    want_artist = set().union(*map(variants, names))
    want_title = variants(title)
    for r in res["auto"]["results"]:
        if VERSION.search(r["name"]) and not VERSION.search(title):
            continue  # an instrumental/slowed/bootleg edition is a different, much smaller buyer pool
        if r["type"] == "a" and variants(r["band_name"]) & want_artist and variants(r["name"]) & want_title:
            return r["item_url_path"]
    return None


def supporters(album_url: str, limit: int = 15) -> list[dict]:
    """Fans who bought the album, newest first: [{'username', 'fan_id'}]."""
    page = fetch(album_url)
    if not page:
        return []
    s = BeautifulSoup(page, "html.parser")
    blob = next((json.loads(t["data-blob"]) for t in s.select("[data-blob]") if '"thumbs"' in t["data-blob"]), None)
    if blob is None:
        return []
    fans = blob["reviews"] + blob["thumbs"]
    more = blob["more_thumbs_available"]
    tralbum = json.loads(s.select_one("[data-tralbum]")["data-tralbum"])
    while more and len(fans) < limit:
        body = {"tralbum_type": tralbum["item_type"][0], "tralbum_id": tralbum["id"],
                "token": fans[-1]["token"], "count": 100}
        j = json.loads(fetch("https://bandcamp.com/api/tralbumcollectors/2/thumbs", body))
        fans += j["results"]
        more = j["more_available"]
    seen = {}
    for f in fans:
        seen.setdefault(f["fan_id"], {"username": f["username"], "fan_id": f["fan_id"]})
    return list(seen.values())[:limit]


def fan_collection(fan_id: int, max_pages: int = 2) -> tuple[list[dict], int]:
    """(albums [{'url','artist','title','also_collected'}], total items fetched incl. tracks)."""
    token, items = f"{int(time.time()) // 86400 * 86400}::a::", []  # day-rounded so the cache key is stable
    # shortcut: caps at max_pages*500 items, so huge collections undercount their size; fine since they score ~0 anyway
    for _ in range(max_pages):
        body = {"fan_id": fan_id, "older_than_token": token, "count": 500}
        j = json.loads(fetch("https://bandcamp.com/api/fancollection/1/collection_items", body) or "{}")
        items += j.get("items", [])
        if not j.get("more_available"):
            break
        token = j["last_token"]
    albums = [{"url": i["item_url"], "artist": i["band_name"], "title": i["item_title"],
               "also_collected": i.get("also_collected_count")}
              for i in items if i.get("tralbum_type") == "a" and i.get("item_url")]
    return albums, len(items)


def score(edges, exclude=frozenset()) -> list[dict]:
    """edges: (seed_url, seed_weight, supporter_id, collection_items, collection_size) per seed x supporter."""
    edges = list(edges)
    exclude = set(exclude) | {e[0] for e in edges}
    raw, seeds, fans, meta = defaultdict(float), defaultdict(set), defaultdict(set), {}
    for seed, w, fan, items, size in edges:
        for it in items:
            u = it["url"]
            if u in exclude:
                continue
            raw[u] += w / math.log(1 + size)
            seeds[u].add(seed)
            fans[u].add(fan)
            meta[u] = it
    out = [{**meta[u], "score": raw[u] / math.log(1 + len(fans[u])), "seeds": len(seeds[u]),
            "supporters": len(fans[u])} for u in raw]
    return sorted(out, key=lambda c: -c["score"])


def candidates(seed_albums: list[tuple[str, float]], fans_per_seed: int = 15, exclude=frozenset()) -> list[dict]:
    edges = []
    for url, w in seed_albums:
        for f in supporters(url, fans_per_seed):
            items, size = fan_collection(f["fan_id"])
            if size:
                edges.append((url, w, f["fan_id"], items, size))
        print(f"seed done {url}  ({requests_made} requests)", flush=True)
    return score(edges, exclude)


def load_export() -> list[dict]:
    rows = []
    with latest_export().open(newline="") as fh:
        for r in csv.DictReader(fh, skipinitialspace=True):
            native = f"{r['First Name']} {r['Last Name']}".strip()
            local = f"{r['First Name localized']} {r['Last Name localized']}".strip()
            rows.append({"artists": [n for n in (local, native) if n], "title": r["Title"], "rating": int(r["Rating"])})
    return rows


def _selfcheck():
    a = {"url": "a"}
    b = {"url": "b"}
    edges = [("s1", 2.0, 1, [a, b, {"url": "s2"}], 3), ("s2", 1.0, 2, [a, {"url": "s1"}], 3)]
    got = {c["url"]: c for c in score(edges)}
    assert set(got) == {"a", "b"}, got  # seeds excluded, both directions
    assert math.isclose(got["a"]["score"], 3.0 / math.log(4) / math.log(3))
    assert math.isclose(got["b"]["score"], 2.0 / math.log(4) / math.log(2))
    assert got["a"]["seeds"] == 2 and got["b"]["seeds"] == 1
    assert variants("공중도둑 (Mid-Air Thief)") >= {"공중도둑", "midairthief"}
    assert official("https://midairthief.bandcamp.com/album/crumbling", ["Mid-Air Thief"])
    assert not official("https://moneystorearchive.bandcamp.com/album/the-money-store", ["Death Grips"])
    assert VERSION.search("Eversince (Instrumental)") and not VERSION.search("Eversince")
    assert norm("Björk") == "bjork" and norm("♡") == "♡" and norm("공중도둑") == norm("공중도둑 ")
    assert norm("Bladee &amp; Ecco2k") == norm("bladee & ecco2K")


_selfcheck()


def main():
    rows = load_export()
    rated = [r["rating"] for r in rows if r["rating"]]
    mean = sum(rated) / len(rated)
    top = [r for r in rows if r["rating"] >= 8]
    found = []
    try:
        for r in top:
            url = find_album(r["artists"], r["title"])
            print(f"{'HIT ' if url else 'miss'} {r['rating']:>2} {r['artists'][0]} - {html.unescape(r['title'])}  {url or ''}", flush=True)
            if url:
                found.append((url, r["rating"] - mean, r["artists"][0], official(url, r["artists"])))
        n_off = sum(f[3] for f in found)
        print(f"\nhit rate: {len(found)}/{len(top)} ({n_off} on the artist's own page)  mean rating {mean:.2f}  requests {requests_made}\n")
        known = set()  # skip albums the user already has in the export, matched by normalized artist+title
        for r in rows:
            known |= {(a, t) for n in r["artists"] for a in variants(n) for t in variants(r["title"])}
        seeds, artists = {}, set()
        for url, w, artist, off in sorted(found, key=lambda f: -f[1]):  # best-rated official album per artist
            if off and w > 0 and norm(artist) not in artists and len(seeds) < 8:
                seeds[url] = w
                artists.add(norm(artist))
        cands = candidates(list(seeds.items()))
    except Blocked as e:
        sys.exit(f"stopped: {e} after {requests_made} requests")
    cands = [c for c in cands if not any((a, t) in known for a in variants(c["artist"]) for t in variants(c["title"]))]
    OUT.write_text(json.dumps(cands, ensure_ascii=False, indent=1))
    print(f"\n{len(cands)} candidates -> {OUT}  ({requests_made} requests)\n")
    for c in cands[:30]:
        print(f"{c['score']:6.2f}  seeds={c['seeds']} fans={c['supporters']}  {c['artist']} – {c['title']}")


if __name__ == "__main__":
    main()
