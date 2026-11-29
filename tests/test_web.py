"""every page renders and every button round-trips (hide → shows up in its tab → undo)"""
import re
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from recommender import candidates, store
from recommender.web.app import app

POST_FORM = {"content-type": "application/x-www-form-urlencoded"}


@pytest.fixture()
def client(db_copy, monkeypatch):
    # hand-add must not hit deezer / last.fm in tests
    monkeypatch.setattr(candidates, "resolve_album", lambda dz, fm, artist, title: {
        "artist": artist, "title": title, "cover": None, "url": None, "found": None})
    return TestClient(app)


def titles(html):
    return re.findall(r'<span class="t">([^<]+)</span>', html)


def first_action(html, path):
    return re.search(rf'action="({path}\?[^"]+)"', html).group(1).replace("&amp;", "&")


def test_pages_render(client):
    for url in ("/?seed=1", "/?seed=1&group=1", "/?seed=1&heard=1&nowant=1", "/wishlist", "/rate", "/hidden",
                "/static/style.css", "/static/app.js"):
        assert client.get(url).status_code == 200, url
    assert client.get("/", follow_redirects=False).status_code == 303  # pins a seed in the url


def test_skip_and_unskip(client):
    page = client.get("/?n=5&explore=0&seed=1").text
    first = titles(page)[0]
    client.post(first_action(page, "/skip"))
    assert first not in titles(client.get("/?n=5&explore=0&seed=1").text)
    hidden = client.get("/hidden").text
    assert first in hidden
    client.post(first_action(hidden, "/unskip"))
    assert first in titles(client.get("/?n=5&explore=0&seed=1").text)


def test_heard_then_relisten(client):
    page = client.get("/?n=5&explore=0&seed=1").text
    first = titles(page)[0]
    client.post(first_action(page, "/heard"))
    rate = client.get("/rate").text
    assert first in rate
    client.post(first_action(rate, "/relisten"))
    assert first not in client.get("/rate").text.split("дослушала по скробблам")[0]
    assert first in client.get("/wishlist").text


def test_hand_add(client):
    r = client.post("/add", content=urlencode({"lines": "Some Artist — Some Album\nno separator here"}), headers=POST_FORM)
    assert r.status_code == 200
    assert "Some Album" in r.text and "no separator here" in r.text  # added + reported as not understood
    key = store.connect().execute("select key from my_wishlist where title = 'Some Album'").fetchone()[0]
    assert key == "someartist|somealbum"


def test_foreign_site_cannot_post(client):
    assert client.post("/skip?key=x&artist=a&title=t", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/skip?key=x&artist=a&title=t&back=/%5Cevil.example", follow_redirects=False).headers["location"] == "/"


def test_rym_recs_paste(client, monkeypatch):
    import time
    from recommender import rym
    from recommender.web import app as web
    monkeypatch.setattr(candidates, "resolve_rym_rec", lambda dz, fm, seeds, rec: (f"test|{rec['title'].lower()}", rec | {"cover": None, "url": None}))
    monkeypatch.setattr(candidates, "build_pool", lambda db: candidates.load_pool(db) or [])
    client.post("/rymrecs", content=urlencode({"text": rym._sample}), headers=POST_FORM)
    for _ in range(50):
        if not web.state["busy"]:
            break
        time.sleep(0.1)
    rows = store.connect().execute("select key from rym_recs order by key").fetchall()
    assert [r[0] for r in rows] == ["test|dohyo songs", "test|razvlechenie", "test|wish"]
    client.post("/rymrecs", content=urlencode({"text": "nothing useful"}), headers=POST_FORM)
    assert "не нашла альбомов" in web.state["log"]
