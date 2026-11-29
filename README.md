# rym — personal album recommender

taste profile from rateyourmusic ratings + last.fm scrobbles → album recommendations, with a focus on niche music.
design decisions, findings, eval numbers and status live in [NOTES.md](NOTES.md).

## setup

```
uv sync
cp .env.example .env   # fill in, chmod 600
```

`.env`: `RYM_USER`, `LASTFM_API_KEY`, `LASTFM_USER`, `GENIUS_TOKEN` (genius client access token; the client secret is not needed).

## rym

no automated requests to rateyourmusic.com (account-ban risk, see NOTES.md). to update ratings: rate on rym → profile → export your data → csv lands in ~/Downloads → «обновить данные» on the site.
94 release pages saved earlier stay in `cache/html/` (not committed; the old fetcher is not part of this repo).

## everyday use

```
uv run python -m recommender.web      # http://127.0.0.1:8000
```

tabs:
- **рекомендации**: sliders «знакомое ↔ новое» (url param explore) and «популярное ↔ малоизвестное» (niche), taste-mode filter, «по группам», hover card «почему», «перемешать», hide-my-list checkbox, feedback metric at the bottom.
- **хочу послушать**: my list (add by hand: «artist — album» per line), rym wishlist, дослушать (started albums the model thinks fit).
- **оценить**: marked «слушала» or finished by scrobbles, not rated yet; «хочу переслушать» moves an album back to my list.
- **скрыто**: «не хочу».

buttons per album: хочу послушать / слушала / не хочу. none of them is a taste signal; only rym ratings train the model.

## pipeline (cli)

```
uv run python -m recommender.sync [--offline]        # newest rym export → ratings (+history), cached release pages, scrobbles
uv run python -m recommender.candidates --rebuild    # rebuild the candidate pool + heard list (without --rebuild: just rank)
uv run python -m recommender.evaluate                # artist-level holdout recall@k per candidate source
uv run python -m recommender.evaluate albums         # album-level holdout of the full pipeline + random / popularity baselines
uv run python -m recommender.clients.genius          # genius producer/feature graph (crawl + preview; not in the fusion yet)
uv run python -m recommender.clients.listenbrainz    # listenbrainz lb-radio (crawl + preview)
```

tests (on a temp copy of the db, no network): `uv run pytest`.

nothing is baked in: everything is recomputed from the db. scrobbles: drop last.fm export dumps as `data/scrobbles-*.json` and run sync.

## layout

```
recommender/
  paths.py          repo-root paths (data/, cache/, .env)
  store.py          sqlite schema (data/music.db)
  sync.py           rym csv export → ratings; cached rym pages → releases; scrobbles
  rym.py            rym parsers (only the cached release pages are parsed now)
  text.py           title normalization, tag junk, non-album / non-artist filters, «artist — album» parsing
  sources.py        taste seeds, my library, last.fm similar, scrobble collab/producer graph, weighted rank fusion
  clients/          lastfm.py, deezer.py, listenbrainz.py, genius.py — api clients (+ their candidate sources)
  candidates.py     candidate pool: fused artists → deezer albums → tags → taste profile, stature, modes, «почему»
  heard.py          finished / started / on-repeat from scrobbles
  rank.py           fit, explore / niche, sampling, mmr diversity
  evaluate.py       artist-level and album-level holdout eval, robustness to rating noise
  web/              app.py (fastapi, server-rendered), static/style.css, static/app.js
experimental/       taste.py (nmf on rym descriptors), bandcamp.py (buyer-overlap prototype) — not used by the app
```

## db

- `ratings`, `rating_history`: current rym collection and every change seen across syncs.
- `releases`: parsed rym pages (94). `scrobbles`.
- `lastfm_cache`, `api_cache`: raw api responses (api_cache keys `deezer:` / `genius:` / `lb:` / `mb:`).
- `pool`, `heard`: candidate pool and scrobbled-unrated albums with heard state (rebuilt by «обновить данные»).
- `my_wishlist`, `my_heard`, `my_skip`, `my_unheard`: the site's «хочу» / «слушала» / «не хочу» / «не слушала» (key `artist_key|norm_title`).
- `seen`: albums the recs page showed (first time), for the feedback metric.

api caches expire for things that change: deezer artist/related/search and last.fm similar/top albums after 30 days, listenbrainz similar after 30 days; a failed refresh falls back to the old answer.
