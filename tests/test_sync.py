import pytest

from recommender import store, sync


def test_refuses_a_collection_that_shrank(db_copy):
    db = store.connect()
    rows = [dict(r) | {"artists": []} for r in db.execute("select album_id, title, rating, wishlist from ratings limit 10")]
    with pytest.raises(SystemExit):
        sync.sync_ratings(db, rows)  # a broken export must not delete most ratings
    assert db.execute("select count(*) from ratings").fetchone()[0] > 100


def test_rating_change_is_recorded(db_copy):
    db = store.connect()
    rows = [{"album_id": r["album_id"], "title": r["title"], "artists": [], "rating": r["rating"], "wishlist": bool(r["wishlist"])}
            for r in db.execute("select * from ratings")]
    target = next(r for r in rows if r["rating"] is not None)
    target["rating"] = 0.5 if target["rating"] != 0.5 else 1.0
    sync.sync_ratings(db, rows)
    assert db.execute("select rating from ratings where album_id = ?", (target["album_id"],)).fetchone()[0] == target["rating"]
    assert db.execute("select count(*) from rating_history where album_id = ? and rating = ?",
                      (target["album_id"], target["rating"])).fetchone()[0] == 1
