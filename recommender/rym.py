import re
from pathlib import Path

from bs4 import BeautifulSoup

from recommender.clients.lastfm import env
from recommender.paths import CACHE as CACHE_ROOT

USER = env().get("RYM_USER", "")  # rym username, from .env
CACHE = CACHE_ROOT / "html"


def cache_path(url: str) -> Path:
    return CACHE / (re.sub(r"[^\w.-]+", "_", url.split("://", 1)[-1]).strip("_") + ".html")
BASE = "https://rateyourmusic.com"
# bump when parse_release changes; sync re-parses cached html for rows with an older version
PARSER_VERSION = 2
ENTITY = re.compile(r"\[(Artist|Album|Genre|Rating)(\d+)\]")


def _id(tag) -> str | None:
    m = ENTITY.search(tag.get("title", "")) if tag else None
    return m.group(2) if m else None


def _genres(s, cls):
    return [a.get_text(strip=True) for a in s.select(f".{cls} a.genre")]


def parse_release(html: str) -> dict:
    s = BeautifulSoup(html, "html.parser")
    info = {tr.th.get_text(strip=True): tr.td for tr in s.select("table.album_info tr") if tr.th and tr.td}
    avg = s.select_one(".avg_rating")
    num = s.select_one(".num_ratings")
    released = info.get("Released")
    year = re.search(r"\b(1[89]\d\d|20\d\d)\b", released.get_text()) if released else None
    desc = s.select_one(".release_pri_descriptors")
    credits = []
    for li in s.select("ul.credits > li"):
        a = li.select_one(".credits_artist a.artist") or li.select_one("a.artist")
        roles = li.select_one(".credits_roles")
        if a:
            credits.append({
                "artist_id": _id(a),
                "name": a.get_text(" ", strip=True),
                "roles": [r.strip() for r in roles.get_text().split(",")] if roles else [],
            })
    artists = info["Artist"].select("a.artist") if "Artist" in info else []
    return {
        "title": next(s.select_one("div.album_title").stripped_strings, None) if s.select_one("div.album_title") else None,
        "artists": [{"artist_id": _id(a), "name": a.get_text(" ", strip=True)} for a in artists],
        "type": info["Type"].get_text(strip=True) if "Type" in info else None,
        "year": int(year.group(1)) if year else None,
        "avg_rating": float(avg.get_text(strip=True)) if avg and avg.get_text(strip=True) else None,
        "num_ratings": int(re.sub(r"\D", "", num.get_text()) or 0) if num else 0,
        "pri_genres": _genres(s, "release_pri_genres"),
        "sec_genres": _genres(s, "release_sec_genres"),
        # rym orders descriptors by vote weight, so position carries signal
        "descriptors": [d.strip() for d in desc.get_text().split(",") if d.strip()] if desc else [],
        "scenes": [a.get_text(strip=True) for a in info["Scenes"].select("a")] if "Scenes" in info else [],
        "language": info["Language"].get_text(" ", strip=True) if "Language" in info else None,
        "labels": sorted({a["href"].split("/")[2] for a in s.select('a[href^="/label/"]')} - {"_no-label"}),
        "credits": credits,
    }


