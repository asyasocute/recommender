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




# ---- «Sonemic Recommends» page text, copied by hand from rym (no requests to rym) ----
REC_TYPES = {"Album", "EP", "Mixtape", "DJ Mix", "Single", "Compilation", "Live Album", "Bootleg", "Video"}
COVER_SUFFIX = ", Cover art"
BRACKETED = re.compile(r"^(.*?)\s*\[(.+)\]$")  # "Валентин Стрыкало [Valentin Strykalo]" → native, latin


def _variants(name: str) -> list[str]:
    m = BRACKETED.match(name.strip())
    return [v for v in (m.group(2), m.group(1)) if v] if m else [name.strip()]


def parse_recs_text(text: str) -> list[dict]:
    """albums from the «Sonemic Recommends» block of a pasted rym recommendations page (the «Sonemic Challenge»
    block and everything after it is skipped). each: title, artist, name variants to search with, year, type,
    genres, rym average, number of ratings"""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    start = next((i for i, l in enumerate(lines) if l == "Sonemic Recommends"), 0)
    end = next((i for i, l in enumerate(lines) if i > start and l in ("Sonemic Challenge", "Playlists")), len(lines))
    out = []
    for i in range(start + 2, end - 4):
        if not (re.fullmatch(r"\d{4}", lines[i]) and lines[i + 1] in REC_TYPES):
            continue
        try:
            avg, n = float(lines[i + 3]), int(lines[i + 4].replace(",", ""))
        except ValueError:
            continue
        cover = next((lines[j] for j in (i - 2, i - 3) if lines[j].endswith(COVER_SUFFIX)), None)
        if lines[i - 2].endswith(COVER_SUFFIX) or lines[i - 2] == "Image blocked in settings":
            title, artist = lines[i - 1], None  # no artist line (various artists)
        else:
            title, artist = lines[i - 2], lines[i - 1]
        artists, titles = [artist] if artist else [], [title]
        if cover:
            c = cover[: -len(COVER_SUFFIX)]
            if " - " in c:
                a, t = c.split(" - ", 1)
                artists = _variants(a) + artists
                titles = _variants(t) + titles
        if not artists or artists[0] == "Various Artists":
            continue
        out.append({"title": titles[0], "artist": artists[0], "artists": list(dict.fromkeys(artists)), "titles": list(dict.fromkeys(titles)),
                    "year": lines[i], "type": lines[i + 1], "genres": re.sub(r"(?<=[a-z)])(?=[A-Z])", ", ", lines[i + 2]),
                    "avg": avg, "ratings": n})
    return out


_sample = """Sonemic Recommends
Avg
Ratings
Reviews
Cure - Wish, Cover art
Wish
Cure
1992
Album
Alternative Rock
3.80
17,946
173
Валентин Стрыкало [Valentin Strykalo] - Развлечение [Razvlechenie], Cover art
Razvlechenie Развлечение
Valentin Strykalo Валентин Стрыкало
2016
Album
Indie Rock
3.84
2,381
29
dohyo songs
Caseykrause2
2021
Album
Indietronica
3.70
103
Various Artists - Sonny Boy, Cover art
Sonny Boy
2021
Album
Indie RockTelevision Music
4.13
901
2
Sonemic Challenge
Dead Kennedys - Plastic Surgery Disasters, Cover art
Plastic Surgery Disasters
Dead Kennedys
1982
Album
Hardcore Punk
4.00
14,806
157"""
_recs = parse_recs_text(_sample)
assert [(r["artist"], r["title"]) for r in _recs] == [("Cure", "Wish"), ("Valentin Strykalo", "Razvlechenie"), ("Caseykrause2", "dohyo songs")], _recs
assert _recs[1]["artists"][:2] == ["Valentin Strykalo", "Валентин Стрыкало"] and _recs[0]["ratings"] == 17946 and _recs[0]["avg"] == 3.8


def parse_recs_html(html: str, section: str = "main") -> list[dict]:
    """same rows as parse_recs_text, from the saved recommendations page. section: main = «Sonemic Recommends»,
    non_affinity = «Sonemic Challenge»"""
    s = BeautifulSoup(html, "html.parser")
    out = []
    for li in s.select(f"#page_recommendations_list_{section} li.component_discography_item"):
        rel, art = li.select_one("a.component_discography_item_link.release"), li.select_one("a.artist")
        if not rel or not art:
            continue  # various artists
        def names(a):
            orig = a.select_one(".ui_name_locale_original")
            latin = a.select_one(".ui_name_locale_language")
            got = [x.get_text(" ", strip=True).strip("[]") for x in (latin, orig) if x]
            return got or [a.get_text(" ", strip=True)]
        det = [x.get_text(strip=True) for x in li.select(".component_discography_item_details > span") if x.get_text(strip=True)]
        avg = li.select_one(".component_discography_item_details_average")
        n = li.select_one(".component_discography_item_details_ratings .full")
        artists, titles = names(art), names(rel)
        out.append({"title": titles[0], "artist": artists[0], "artists": artists, "titles": titles,
                    "year": det[0] if det else "", "type": det[1] if len(det) > 1 else "",
                    "genres": ", ".join(g.get_text(strip=True) for g in li.select(".component_discography_item_genres .comma_separated")),
                    "avg": float(avg.get_text(strip=True)) if avg else None,
                    "ratings": int(n.get_text(strip=True).replace(",", "")) if n else None,
                    "url": rel["href"]})
    return out
