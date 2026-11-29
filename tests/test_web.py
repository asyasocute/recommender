"""every page renders and every button round-trips (hide → shows up in its tab → undo)"""
import re
import pytest
from fastapi.testclient import TestClient

from recommender import store
from recommender.web.app import app

@pytest.fixture()
def client(db_copy):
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


def test_search_box(client, monkeypatch):
    from recommender.clients import deezer
    monkeypatch.setattr(deezer.Deezer, "get", lambda self, path, **params: {"data": [
        {"artist": {"name": "Some Artist"}, "title": "Some Album", "cover_medium": None, "link": "https://www.deezer.com/album/1", "record_type": "album"}]})
    page = client.get("/?n=1&explore=0&seed=1").text
    title = titles(page)[0]
    html = client.get("/find", params={"q": title}).text
    assert title in html and "Some Album" in html  # a pool hit and a deezer-only hit
    client.post(first_action(html.split("Some Album")[1], "/want"))
    assert store.connect().execute("select count(*) from my_wishlist where title = 'Some Album'").fetchone()[0] == 1
    assert client.get("/find", params={"q": "x"}).text == ""


def test_foreign_site_cannot_post(client):
    assert client.post("/skip?key=x&artist=a&title=t", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/skip?key=x&artist=a&title=t&back=/%5Cevil.example", follow_redirects=False).headers["location"] == "/"



def test_only_wishlist(client):
    page = client.get("/?seed=1&onlywish=1&n=30").text
    assert page.count('class="tag">в моём списке') + page.count('class="tag">в вишлисте rym') == len(titles(page)) > 0
