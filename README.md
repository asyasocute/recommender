# recommender

a personal album recommender for one listener with niche taste: soundcloud / underground rap, hyperpop, korean indie and shoegaze, electronic, post-rock.
it learns from [rateyourmusic](https://rateyourmusic.com) ratings (the official csv export) and [last.fm](https://www.last.fm) scrobbles, pulls candidates from several
similar-artist graphs, ranks them against the taste profile and serves everything as a small local website.

no accounts, no cloud: one sqlite file, a fastapi app on `127.0.0.1`, a handful of free apis.
design decisions, experiments and every eval run are logged in [NOTES.md](NOTES.md).

## what it does

- **recommendations** with two sliders: «знакомое ↔ новое» (artists you know vs new ones) and «популярное ↔ малоизвестное» (big vs obscure),
  and a switch for what to include: everything / only new (nothing from your lists) / only your lists (what to play next out of them).
  «перемешать» draws a fresh set from the good part of the ranking; «по группам» lays it out by taste group.
  hovering an album shows **why** it's there: which of your artists it came through, your most similar rated albums, its tags.
- **wishlist**: your own list (search box to add albums), «новинки» (albums and eps from your top 150 artists released in the last 60 days, checked twice a day), the rym wishlist, «забытые любимые» (albums rated 4+ not played for half a year) and «дослушать» (albums you started that the model thinks are worth finishing).
- **to rate**: albums you marked as heard or finished according to scrobbles, but haven't rated on rym yet. ratings only happen on rym.
- **map**: a 2d and a rotating 3d taste map (t-sne over album tags, colored by your rating, current recs as rings), an artist graph,
  listening over time (scrobble calendar, genres per month, listening breadth and how much of it is newly discovered artists), rating stats, a cover wall, a year in review and «любимое» (all-time favourites, they weigh more than their rating).
- buttons on every album (plus «в любимое» on rated ones): хочу послушать / прослушано / не хочу / не слушано / переслушать / уже оценено. none of them is a taste signal; only ratings train the model.
- albums that aren't on streaming (soundcloud-only mixtapes) are covered through last.fm.

## how it works

```
rym csv export ─┐                       ┌─ last.fm similar artists
last.fm scrobbles ┴─► taste seeds ──────┼─ deezer related artists
                     (ratings, plays)   ├─ listenbrainz co-listening
                                        ├─ feats / producers in your own scrobbles
                                        └─ rym's own recommendations
                                                 │ weighted reciprocal rank fusion
                                                 ▼
                     candidate artists → their albums (deezer, + last.fm for off-streaming releases)
                                                 │ drop what you rated (fuzzy titles, other scripts, alias names)
                                                 ▼
                     rank: fit = artist affinity · tag similarity (tf-idf over last.fm tags) · stature
                           + explore / niche knobs, fit floor, gumbel sampling, mmr diversity, one album per artist
```

- **stature** = how big a release is within the artist's own discography (last.fm plays, log scale), so a main album beats a b-sides comp.
- **heard state** from scrobbles: finished (≥ 60% of tracks), started, or one track on repeat.
- api answers are cached in sqlite and refreshed after 30 days; a failed refresh falls back to the old answer.

## does it work

album-level holdout: hide a fifth of the rated albums (and their scrobbles), rebuild everything without them, check where the hidden ones land among ~2400 candidates. 5 folds.

| | liked albums in the top 100 | auc liked vs disliked |
|---|---|---|
| this model | **0.27** | 0.65 |
| most popular first | 0.09 | 0.61 |
| random | 0.01 | 0.52 |

(5 folds, 184 liked and 85 disliked albums held out, 2026-11-29.)

- soundcloud rap is the strongest segment (0.41 in the top 100); indie / electronic / everything else the weakest (0.16).
- 38% of liked albums never become candidates at all: the main limit (details in NOTES.md).
- robust to sloppy ratings: nudging 15% of them by ±1–1.5 stars keeps 76–92% of the top 50.
- this only measures re-finding albums you found yourself. the honest signal for new music is the feedback counter under the recs (what gets marked хочу / прослушано / не хочу).

## setup

needs [uv](https://docs.astral.sh/uv/) and python 3.12+.

```
uv sync
cp .env.example .env   # fill in, chmod 600
```

`.env`:
- `RYM_USER`: your rateyourmusic username (only used to find the export file).
- `LASTFM_API_KEY`, `LASTFM_USER`: [last.fm api account](https://www.last.fm/api/account/create).
- `GENIUS_TOKEN`: optional, genius client access token (experimental producer graph, not used in ranking).

first run:

1. rym → your profile → export your data → the csv lands in `~/Downloads`.
2. `uv run python -m recommender.sync` (imports ratings, fetches scrobbles).
3. `uv run python -m recommender.candidates --rebuild` (first build makes a few thousand cached api calls, give it a while).
4. `uv run python -m recommender.web` → http://127.0.0.1:8000

after that, «обновить данные» on the site does steps 2–3 (and the map) with the newest export.

the app never sends requests to rateyourmusic.com: scraping it risks the account, so ratings come only from the export.

## commands

```
uv run python -m recommender.web                     # the site
uv run python -m recommender.sync [--offline]        # newest rym export → ratings (+ history), scrobbles
uv run python -m recommender.candidates --rebuild    # rebuild the candidate pool (without --rebuild: print the top)
uv run python -m recommender.viz                     # rebuild the map data
uv run python -m recommender.new_releases            # check for new releases now
uv run python -m recommender.evaluate albums         # album-level holdout + baselines (~10 min, cached in data/eval_pools.json)
uv run python -m recommender.evaluate                # artist-level recall@k per candidate source
uv run python -m recommender.spotify_import          # spotify playlists → wishlist (ids in the file)
uv run pytest                                        # on a temp copy of the db, no network
```

## layout

```
recommender/
  paths.py, store.py   repo paths, sqlite schema (data/music.db)
  sync.py, rym.py      rym csv export → ratings; parsers for saved rym pages
  text.py              title normalization, junk tags, non-album filters
  sources.py           taste seeds, library, candidate sources, rank fusion
  clients/             last.fm, deezer, listenbrainz, genius (api clients + their sources)
  candidates.py        candidate pool, taste profile, stature, taste groups, «почему»
  heard.py             finished / started / on repeat from scrobbles
  rank.py              fit, knobs, sampling, diversity
  evaluate.py          holdout evals, robustness to rating noise
  viz.py               data for the map tab
  new_releases.py      new albums from your top artists
  web/                 fastapi app, static css / js
experimental/          prototypes not used by the app
```

`data/` (db, exports) and `cache/` are local and not in the repo.
