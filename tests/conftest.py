"""tests run against a copy of data/music.db (never the real one) and never call external apis"""
import sqlite3

import pytest

from recommender import store


@pytest.fixture()
def db_copy(tmp_path, monkeypatch):
    if not store.DB.exists():
        pytest.skip("needs data/music.db (personal data, not in the repo)")
    path = tmp_path / "music.db"
    src = sqlite3.connect(store.DB)
    dst = sqlite3.connect(path)
    src.backup(dst)
    src.close()
    dst.close()
    monkeypatch.setattr(store, "DB", path)
    return path
