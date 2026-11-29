# rym — personal album recommender

taste profile from rateyourmusic ratings + last.fm scrobbles → album recommendations, with a focus on niche music.
design decisions, findings, eval numbers and status live in [NOTES.md](NOTES.md).

## setup

```
uv sync
```

`.env` (chmod 600, see `.env.example`): `RYM_USER`, `LASTFM_API_KEY`, `LASTFM_USER`, `GENIUS_TOKEN` (genius client access token; the client secret is not needed).

## rym

no automated requests to rateyourmusic.com (account-ban risk, see NOTES.md). to update ratings: rate on rym → profile → export your data → csv lands in ~/Downloads → «обновить» on the site (or `uv run sync.py`).
the old CDP-based fetcher is kept locally only and is not part of this repo; 94 release pages it saved stay in `cache/html/` (not committed).

## everyday use

```
uv run web.py                  # http://127.0.0.1:8000
```

tabs: рекомендации (explore / niche knobs, taste-mode filter, «по группам», hover card «почему»), хочу послушать (my list, дослушать, rym wishlist), оценить (marked «слушала» or finished by scrobbles, not rated yet), скрыто («не хочу»).
buttons per album: хочу послушать / слушала / не хочу. none of them is a taste signal; only rym ratings train the model.
«обновить» = newest export + new scrobbles + candidate pool rebuild (a few minutes).

## pipeline (cli)

```
uv run sync.py                 # newest rym csv export → ratings (+history), cached release pages, scrobble dumps, new scrobbles via last.fm
uv run sync.py --offline       # same without last.fm
uv run recommend.py --rebuild  # rebuild candidate pool + heard list; without --rebuild just ranks (--explore 0.7 --niche 0.5 -n 30)
uv run evaluate.py             # artist-level holdout recall@k per candidate source
uv run evaluate.py albums      # album-level holdout: full pipeline on 5 folds (pools cached in data/eval_pools.json; delete after changing build_pool)
uv run genius.py               # genius producer/feature graph source (crawl + preview)
uv run listenbrainz.py         # listenbrainz lb-radio source (crawl + preview)
uv run taste.py                # analysis: nmf modes on rym descriptors
```

nothing is baked in: everything is recomputed from the db. scrobbles: drop last.fm export dumps as `data/scrobbles-*.json` and run sync; duplicates are ignored.

## layout

| path | what |
|---|---|
| `web.py` | fastapi, server-rendered pages + a little js (buttons without reload, remembered knobs) |
| `recommend.py` | candidate pool (fused artist sources → deezer albums → last.fm tags → tf-idf profile, stature, heard states, nmf modes, «почему» data) and ranking (fit weights, explore/niche, mmr diversity) |
| `sources.py` | taste seeds, last.fm similar artists, scrobble collab/producer graph, weighted rank fusion |
| `deezer.py` | deezer public api (search, related, albums) + deezer source |
| `genius.py` | genius api + producer/feature graph source |
| `listenbrainz.py` | listenbrainz lb-radio + musicbrainz ids source |
| `lastfm.py` | last.fm api client (similar, tags, top albums, album info, recent tracks) |
| `evaluate.py` | artist-level and album-level holdout evaluation |
| `sync.py` | export → `ratings` + `rating_history`; cached release pages → `releases`; dumps/api → `scrobbles` |
| `store.py` | sqlite schema (`data/music.db`) |
| `rym.py` | rym parsers (export-era: only the cached release pages are parsed) |
| `taste.py` | analysis (nmf modes on rym descriptors) |
| `bandcamp.py` | bandcamp buyer-overlap source (prototype, not in the pool) |
| `cache/html/` | raw rym pages; never delete |
| `data/` | db, archived rym exports (`exports/`), scrobble dumps, eval pools |

## db

- `ratings(album_id, url, artists, rating, wishlist, date, synced_at, title)`: current collection, rating in stars, null = unrated.
- `rating_history(album_id, rating, wishlist, seen_at)`: one row per new/changed/removed item per sync.
- `releases(album_id, url, data, parser_version, parsed_at)`: parsed rym pages (94).
- `scrobbles(uts, artist, album, track, *_mbid)`.
- `lastfm_cache`, `api_cache(key, response, fetched_at)`: raw api responses (api_cache key = `service:path?params`, services deezer / genius / lb / mb).
- `pool(built_at, data)`: candidate pool; `heard(data)`: scrobbled unrated albums with heard state.
- `my_wishlist`, `my_heard`, `my_skip`: the site's «хочу послушать» / «слушала» / «не хочу» (key = `artist_key|norm_title`).
