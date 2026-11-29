"""every page renders and every button round-trips (hide → shows up in its tab → undo)"""
import re
from html import unescape
from urllib.parse import unquote_plus
import pytest
from fastapi.testclient import TestClient

from recommender import store, viz
import recommender.web.app as web
from recommender.web.app import app

@pytest.fixture()
def client(db_copy, monkeypatch):
    monkeypatch.setattr(web, "NEW_RELEASES_STALE_H", float("inf"))  # «новинки» never starts a network check in tests
    return TestClient(app)


def titles(html):
    return re.findall(r'<span class="t">([^<]+)</span>', html)


def first_action(html, path):
    return re.search(rf'action="({path}\?[^"]+)"', html).group(1).replace("&amp;", "&")


def test_pages_render(client):
    for url in ("/?seed=1", "/?seed=1&group=1", "/?seed=1&heard=1&show=new", "/wishlist", "/rate", "/hidden",
                "/static/style.css", "/static/app.js", "/static/viz.js"):
        assert client.get(url).status_code == 200, url
    assert client.get("/", follow_redirects=False).status_code == 303  # pins a seed in the url
    for v in ("mine", "new", "rym", "forgotten", "todo", "bogus"):
        assert "забытые любимые" in client.get(f"/wishlist?v={v}").text, v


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
    assert first not in client.get("/rate").text.split("дослушано по скробблам")[0]
    assert first in client.get("/wishlist").text


def test_search_box(client, monkeypatch):
    from recommender.clients import deezer
    monkeypatch.setattr(deezer.Deezer, "get", lambda self, path, **params: {"data": [
        {"artist": {"name": "Some Artist"}, "title": "Some Album", "cover_medium": None, "link": "https://www.deezer.com/album/1", "record_type": "album"}]})
    page = client.get("/?n=1&explore=0&seed=1").text
    title = titles(page)[0]
    html = client.get("/find", params={"q": unescape(title)}).text  # titles() returns the escaped html text
    assert title in html and "Some Album" in html  # a pool hit and a deezer-only hit
    client.post(first_action(html.split("Some Album")[1], "/want"))
    assert store.connect().execute("select count(*) from my_wishlist where title = 'Some Album'").fetchone()[0] == 1
    assert client.get("/find", params={"q": "x"}).text == ""


def test_foreign_site_cannot_post(client):
    assert client.post("/skip?key=x&artist=a&title=t", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/skip?key=x&artist=a&title=t&back=/%5Cevil.example", follow_redirects=False).headers["location"] == "/"



def test_only_wishlist(client):
    page = client.get("/?seed=1&show=lists&n=30").text
    assert page.count('class="tag">в моём списке') + page.count('class="tag">в вишлисте rym') == len(titles(page)) > 0
    page = client.get("/?seed=1&show=new&n=30").text
    assert 'class="tag">в моём списке' not in page and 'class="tag">в вишлисте rym' not in page and titles(page)


def test_viz_views(client, db_copy):
    db = store.connect()
    with db:
        db.execute("drop table if exists viz")
    assert "ещё не собрано" in client.get("/viz").text
    # an album title with </script> must not end the embedded json early
    data = {"points": [{"a": "x", "t": "</script><b>", "r": 4.0, "m": 0, "c": None, "xy": [0, 0], "xyz": [0, 0, 0]}],
            "islands": [], "mean": 3.5}
    viz.save(db, {"taste": data, "graph": {"nodes": [], "edges": [], "mean": 3.5}, "time": {"days": {}, "tags": [], "months": []},
                  "stats": {"hist": [], "islands": [], "changes": [], "n": 0, "mean": 3.5}})
    for v in ("map", "3d", "graph", "time", "stats", "covers", "bogus"):
        page = client.get(f"/viz?v={v}").text
        assert 'id="viz-data"' in page and page.count("</script>") == 3, v


def test_rated_elsewhere(client):
    """«уже оценено»: the album leaves «оценить» and counts as rated (LP! on rym = OFFLINE! on streaming)"""
    page = client.get("/rate").text
    action = first_action(page, "/rated")
    title = re.search(r"title=([^&]+)", action).group(1)
    client.post(action)
    db = store.connect()
    key = re.search(r"key=([^&]+)", action).group(1)
    assert db.execute("select 1 from my_rated where key = ?", (unquote_plus(key),)).fetchone()
    assert f"action=\"/rated?{action.split('?', 1)[1]}" not in client.get("/rate").text.replace("&amp;", "&"), title


def test_favorites(client):
    """«в любимое» from search → on the list and weighted in the seeds; «✓ любимое» removes it"""
    from recommender import sources
    hits = client.get("/find_rated?q=the").text
    action = first_action(hits, "/fav")
    client.post(action)
    db = store.connect()
    key = unquote_plus(re.search(r"key=([^&]+)", action).group(1))
    assert key in sources.favorites(db)
    title = unquote_plus(re.search(r"title=([^&]+)", action).group(1))
    assert title in client.get("/favorites").text
    client.post(action.replace("/fav?", "/unfav?", 1))
    assert key not in sources.favorites(store.connect())
