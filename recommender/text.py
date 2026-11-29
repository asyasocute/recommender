"""text normalization and filters shared by the pipeline: album titles, tag junk, non-albums, hand-typed lines"""
import re
import unicodedata
from difflib import SequenceMatcher

JUNK_TAGS = re.compile(r"^(\d{4}s?|\d0s|seen live|albums? i own|favou?rites?|favou?rite albums?|my .*|best .*|awesome|love|amazing|beautiful|good|"
                       r"spotify|soundcloud|bandcamp|vinyl|cd|lp|ep|album|mixtape|under \d+ listeners|.*\d+ listeners|"
                       # insult/troll tags (last.fm users tag what they hate)
                       r"govno|говно|кал|хуйня|shit|crap|trash|garbage|overrated|underrated|cringe|boring|meh|annoying|worst.*|pretentious|"
                       r"fake .*|not .*|.*sucks?|garbage .*|shit .*)$")


EDITION = r"(deluxe|edition|remaster|version|explicit|clean|bonus|expanded|anniversary|director.s cut|reissue)"


# shortcut: drops real acts named like this (the band Archive), switch to a deny-list if that matters
NOT_AN_ARTIST = re.compile(r"\b(archives?|leaks?|unreleased|type beats?|vault)\b", re.I)  # fan re-upload accounts


NOT_AN_ALBUM = re.compile(r"\b(live|remix(es)?|instrumentals?|karaoke|sped up|slowed|acapella|a cappella|"
                          r"greatest hits|best of|the essential|anthology|collection|complete edition)\b", re.I)


def album_key(artist_key: str, title: str) -> str:
    return f"{artist_key}|{norm_title(title)}"


def norm_title(t: str) -> str:
    """(...) / [...] are dropped whole: editions, "hosted by", soundtrack notes all differ between sources"""
    t = unicodedata.normalize("NFKC", t).casefold()
    t = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", t) or t
    t = re.sub(rf"\s*(:|-|–)\s*[^:–-]*{EDITION}.*$", "", t)
    return re.sub(r"[\W_]+", "", t) or t


def same_title(a: str, b: str) -> bool:
    """normalized titles that are the same album spelled differently («lift yr. skinny fists» / «lift your skinny fists»).
    numbers must match exactly, so sequels (pinkprint 2 / 3, vol. 4) stay apart"""
    if a == b:
        return True
    if re.findall(r"\d+", a) != re.findall(r"\d+", b) or min(len(a), len(b)) < 6:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.85


def clean_tags(tags: list[tuple[str, int]]) -> dict[str, float]:
    return {t: c / 100 for t, c in tags if c >= 5 and not JUNK_TAGS.match(t)}


NOT_A_RELEASE = re.compile(r"^(singles?|unreleased|leaks?|untitled)$|\b(leaks|unreleased|archive)\b", re.I)


SEPARATOR = re.compile(r"\s+[—–-]\s+")


def parse_line(line: str) -> tuple[str, str] | None:
    """«artist — album» (also – or -); None if there's no separator"""
    parts = SEPARATOR.split(line.strip(), maxsplit=1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 and all(parts) else None


assert parse_line("Bladee — Eversince") == ("Bladee", "Eversince") and parse_line("100 gecs - 1000 gecs") == ("100 gecs", "1000 gecs")


assert parse_line("just a title") is None and parse_line("Jay-Z — 4:44") == ("Jay-Z", "4:44")


assert norm_title("with 2 (hosted by d9lton)") == norm_title("With 2") and norm_title("(What's the Story) Morning Glory?") != ""


assert norm_title("Brat (Deluxe Edition)") == norm_title("BRAT") and norm_title("10,000 gecs") == "10000gecs"


assert norm_title("Silver Eye: Deluxe Edition") == norm_title("Silver Eye") and norm_title("Mellon Collie (Remastered)") == "melloncollie"


assert NOT_AN_ARTIST.search("RipSquaD Archive") and NOT_AN_ARTIST.search("Izaya Tiji Archive") and not NOT_AN_ARTIST.search("Bladee")


assert NOT_AN_ALBUM.search("Greatest Hits") and NOT_AN_ALBUM.search("TRON: Legacy - The Complete Edition")


assert NOT_AN_ALBUM.search("Live At Sin-é") and NOT_AN_ALBUM.search("You're Not The One (Remixes)") and not NOT_AN_ALBUM.search("Alive")


assert clean_tags([("2018", 50), ("dream pop", 100), ("seen live", 80), ("rare", 2), ("govno", 40), ("overrated", 30)]) == {"dream pop": 1.0}


assert same_title(norm_title("Lift Yr. Skinny Fists Like Antennas to Heaven!"), norm_title("Lift Your Skinny Fists Like Antennas to Heaven"))
assert not same_title(norm_title("pinkPrint 2"), norm_title("pinkPrint 3")) and not same_title(norm_title("Free Spirits, Vol. 4"), norm_title("Free Spirits, Vol. 3"))
assert not same_title("dg", "dgg") and not same_title(norm_title("Eversince"), norm_title("Exeter"))
