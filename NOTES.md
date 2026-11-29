# notes

working log: what the user wants, what was found, what is decided, what is next. keep it current.

## user requirements

- goal: find good music, including niche (underground/soundcloud rap, korean indie/shoegaze, hyperpop, electronic). **russian rap coverage not needed** (user, 2026-11-29). visualization is welcome later, not the focus now.
- use every source that helps (rym, last.fm, bandcamp, musicbrainz/listenbrainz, audio embeddings if needed).
- **wishlist stays in recommendations** (user forgets to listen), shown with a "в вишлисте" mark. wishlist is not used as positive signal in the profile. separate wishlist ranking = validation set.
- nothing baked: changed/new rym ratings → rerun sync → new recommendations.
- keep all data for reuse (raw html cache, rating history).
- write findings to md files, not only chat context.
- **web ui later**: minimalist, functional, no decoration. plan: fastapi + server-rendered html, explore/niche sliders, recommendation list, sync button. local only (localhost on the mac), decided 2026-11-28.

## accounts

- rym: `<rym user>` (https://rateyourmusic.com/~<rym user>)
- last.fm: `<last.fm user>`. api key in `.env` (`LASTFM_API_KEY`, `LASTFM_USER`). shared secret not stored (read-only use); it was pasted in chat, user may rotate it.

## data facts (2026-11-28)

- collection 569: 459 rated non-wishlist, 8 rated but still marked wishlist (treat as listened), 102 wishlist unrated.
- rating scale in stars 0.5–5 (csv export uses 0–10, 0 = unrated). mean rating 3.39 → center weights on 3.39, not 3.
- rating labels the user uses: 5 «дерьмо поколений», 4.5 🙏, 4 вайбит, 3.5 норм, 3 я доем, 2.5 мид, 2 на разок, 1.5–0.5 negative.
- scrobbles dump: 48,356 scrobbles, 2025-01-09 … 2026-11-28 (may not be full history; check account age). top artists: bladee, code80, xaviersobased, nettspend, playboi carti, kanye west, che, pinkpantheress, kai angel, fakemink.
- rym csv export exists (profile → export), file: `data/<rym user>-music-export.csv`. no genres/descriptors in it. superseded by collection crawl.

## rym findings

- no public api (user waited 2+ years for access). scraping only, via the user's own browser.
- playwright-launched chromium: cloudflare turnstile loops forever. CDP-attach to user-launched helium works. once uBO error appeared, then passed on reload.
- `/collection/<rym user>/` and `/collection/<rym user>/N` need login; 25 rows/page, 23 pages. row: `tr[id^=page_catalog_item_]`, `a.album[title=[AlbumN]]`, `a.artist[title=[ArtistN]]`, rating = `td.or_q_rating_date_s img[alt="X.XX stars"]`, ownership cell text `Wishlist`, `.date_element_{day,month,year}`, user tags `.or_q_tagcloud` (empty for this user). 3 rows have no cover image → match on `title="[Album…]"`, not the img id.
- release page: `table.album_info` rows (Artist, Type, Released, RYM Rating, Friends, Ranked, Genres, Descriptors, Language), `.release_pri_genres a.genre`, `.release_sec_genres`, `.release_pri_descriptors` (comma list, ordered by weight), `.avg_rating`, `.num_ratings`, `ul.credits > li` with `.credits_artist a.artist` + `.credits_roles`, `/label/` links, links to user lists `/list/<user>/<slug>/`.
- per-release user ratings list loads via js: `RYMmediaPage.navCatalog('l', <album_id>, true, 'ratings', '/<offset>')`. endpoint not yet inspected → needed for user-based cf.
- the release page also shows ~16 recent `catalog_line` entries (other users' ratings). also a `Scenes` row (e.g. Midwest Hip Hop) → parsed since PARSER_VERSION 2.
- 2026-11-28: cloudflare served a 403 whose page then loaded with real content (silent interstitial) → fetcher judges by content marker (`expect=`), not by status.
- 2026-11-28 23:45: http 503 after ~115 requests in ~25 min (cause unknown: rym overload or soft rate limit). it was rym's own anti-bot page ("requests from your computer might be coming from automated scripts... loading pages too quickly", human check form). ~115 requests in ~25 min at 6–10 s spacing triggered it. fetcher now stops immediately on that page (no retries).
- rym tos forbids automated scraping; community wiki says it can lead to a permanent account ban; ip blocks can last days (r/rateyourmusic wiki, rymscraper readme). no published threshold. **decision 2026-11-28 (user delegated, option a): no more automated rym requests.** ratings come from the official csv export (`sync.py` picks the newest `<rym user>-music-export*.csv` from ~/Downloads, archives it to `data/exports/`). rym descriptors exist only for the 94 cached albums; elsewhere use last.fm/deezer/musicbrainz. rym user-cf and rym charts are dropped. `fetch.py`/`rym.parse_collection` are kept but unused.

## method plan (priority for niche)

1. **rym descriptors/genres profile**: tf-idf over genres (pri 1.0, sec 0.5) + descriptors (dcg-discounted by position) → nmf taste modes. recommend per mode (averaging multi-modal taste into one vector is wrong). status: `taste.py` done, needs full data.
2. **eval harness**: hide 20% of rated albums, recall@k of 4.5–5 albums per method; spearman of predicted vs real rating. wishlist = second validation after listening.
3. **rym genre charts** with low rating-count threshold for the user's micro-genres → cheap niche candidate pool + new-release feed.
4. **rym user-based cf**: users who rated the user's 4.5–5 albums ≥4, idf-weight overlap by album popularity, top ~50 users' high ratings → candidates. ~600 pages.
5. **collab/credits graph** (rym credits + musicbrainz relations), personalized pagerank.
6. **last.fm** similar artists/tags; **bandcamp** buyer overlap (prototype by subagent, see below).
7. listenbrainz (needs mbids, weak for underground), audio embeddings (essentia discogs-effnet, cc by-nc-sa) only if needed.
- fusion: reciprocal rank fusion first, then logistic regression on features (467 ratings is too few for boosting).
- output: grouped by taste mode, provenance ("why"), niche slider, wishlist marked.
- **explore knob** (user request, 0..1), separate from niche (popularity) knob:
  - per candidate: `fit` (predicted liking) and `novelty` = new artist (not rated, few/no scrobbles) + sound distance (1 − max cosine to albums rated ≥3.5) + outside dominant nmf modes.
  - `score = fit + λ(explore)·novelty`, λ < 0 at 0 (familiar first), > 0 at 1.
  - fit floor lowers with explore but never to zero (explore ≠ random).
  - sampling: softmax(score/τ), τ grows with explore (0 = deterministic top-k).
  - mmr for diversity at any setting.
  - cli: `uv run recommend.py --explore 0.7 --niche 0.5`.
- rejected: spotify (recommendations/related artists closed to new apps since nov 2024, from memory, unverified), raw llm recs (hallucinate niche releases; ok for explaining a real candidate list).
- load on the user's rym account: total ~1500–2000 pages, batches of ~1 h, not all in one day.

## status

- [x] fetcher over CDP + cache, collection crawl, release parser, sqlite store, offline rebuild, scrobble import
- [~] release pages: ~94 in db; batch `sync.py --releases-only --max-new 300` running since 23:46. obsolete `collect.py`, `releases.py`, `release_urls.csv`, `releases.jsonl` removed (sync.py replaces them).
- [x] bandcamp prototype (`bandcamp.py`, cache `cache/bandcamp/`, `data/bandcamp_candidates.json`), 2026-11-28:
  - hit rate for albums rated ≥4: 69/178 (39%). hits: hyperpop/indie (underscores, jane remover, kero kero bonito), post-rock, some underground rap (matt proxy, 2slimey, jaydes, kmoe, sahbabii, heavensouls), mid-air thief. misses: most soundcloud rap (black kray, skaiwater, xaviersobased, slayr, nettspend, lucki, che, 2hollis), russian 0/12, mainstream.
  - endpoints (verified): search page is a js challenge → use `POST /api/bcsearch_public_api/1/autocomplete_elastic`; supporters in album page `[data-blob]` thumbs + `POST /api/tralbumcollectors/2/thumbs` (paging by token); collections `POST /api/fancollection/1/collection_items` (count 500 ok, items have `also_collected_count`). ~330 requests at 2–4 s, no 429/403.
  - verdict: secondary source for hyperpop/korean/indie/electronic. fix ranking: require ≥2 supporters, divide by log(also_collected_count), 50–100 supporters per seed. exclusion of rated albums needs fuzzy title matching ("lift yr. skinny fists" vs "lift your skinny fists").
- [ ] remaining ~119 release pages (second batch)
- [ ] taste.py on full data, eval harness
- [ ] rym ratings-list endpoint for cf
- [x] last.fm client `lastfm.py` (cached in `lastfm_cache`), live scrobble sync in `sync.py`
- [x] `sources.py`: `Seeds` (artist weights = Σ(rating − mean) + 0.3·log1p(decayed plays), half-life 180 d; native/latin aliases) and `lastfm_similar` (Σ seed_w · match, top 300 positive + 60 negative seeds). first run: ~10k candidate artists, plausible top (acid souljah, thouxanbanfauni, ruben slikk, saoirse dream, webcage, dltzk, a silver mt. zion).
- [x] `evaluate.py`: artist-level 5-fold holdout over 118 loved artists (any album ≥4), hidden from ratings and scrobbles. lastfm_similar recall@25/50/100/200 = 0.21 / 0.28 / 0.36 / 0.41 (2026-11-28). caveat: a held-out artist whose scrobble spelling matches neither rym name nor latin form leaks; no popularity baseline yet.
- [ ] last.fm candidates → albums (note: similar-artist lists contain collab-name noise like `Bladee&Thaiboy Digital` → filter `&`, `,`, ` x `, `feat`)
- [x] `recommend.py`: pool = fused new artists (top 250) + top 80 known liked + wishlist artists → deezer albums/eps (dedupe by normalized title, ≤3 per artist, wishlist always kept, rated excluded by (artist key, normalized title)) → last.fm album tags (fallback artist tags ×0.5) → tf-idf; tag_fit = cos(pos profile) − 0.5·cos(neg profile), closest_liked = max cos to albums rated above mean. rank: fit = 0.6·pct(artist) + 0.4·pct(tag_fit); novelty = 0.5·new artist + 0.5·(1 − pct(closest_liked)); obscurity = 1 − pct(log fans); score = fit + 1.2(explore−.5)·novelty + 0.8(niche−.5)·obscurity; fit floor quantile 0.6−0.5·explore; gumbel noise τ = 0.15·explore; 1 album per artist (wishlist exempt). weights are hand-picked, not tuned yet.
- fixed 2026-11-29: collabs registered under every participant (Trash Island/Psykos leaked before); dedupe by deezer album id; edition suffixes (`: Deluxe Edition`, director's cut, reissue); live/remix/instrumental/sped-up dropped; fan archive accounts dropped (`NOT_AN_ARTIST`).
- known gaps: titles in different scripts/romanizations (rym 무너지기 vs deezer "Crumbling") can slip past the rated-album filter; no album-level eval yet.
- [x] `deezer.py` (public api, no key, cached in `api_cache`): find_artist (exact normalized name, most fans), related (≤20, ranked, no match score → weight 1/log2(rank+2)), albums (record_type, fans). related lists fit the user's scene very well (xaviersobased → nettspend, ksuuvi, edward skeletrix, che, bleood, prettifun, osamason).
- [x] `sources.fuse` = reciprocal rank fusion (k=60).
- eval 2026-11-29 (recall@25/50/100/200, 118 loved artists): lastfm 0.21/0.28/0.36/0.41, deezer 0.24/0.29/0.37/0.43, **fused 0.31/0.35/0.42/0.47** → use the fusion.
- [ ] soundcloud: subagent launch was **denied by the auto-mode permission classifier** (extracting soundcloud's web client_id = unauthorized access). not attempted. needs explicit user decision; even then official api registration is closed.
- [x] `web.py` (fastapi, server-rendered, localhost:8000): explore/niche sliders, n, list with cover, links (deezer, rym search, last.fm), «через», wishlist/known marks, «обновить» button = export sync + scrobbles + pool rebuild in a background thread.

## early numbers (25 albums only, not meaningful yet)

- cv spearman: crowd avg alone 0.64, crowd+features ridge 0.54 → with 25 samples features overfit; recheck on full set.

## 2026-11-29 session 2 (user feedback → changes)

user said: soundcloud rap must show up well; wants grouping; sees releases she heard but never rated; wants a «хочу послушать» list on the site; **don't break recommendations — every change must be checked by eval**.

- "через: you" = album by an artist already in your seeds (renamed in ui to «твой артист (по оценкам и прослушиваниям)»).
- underscores — Free Spirits Vol. 4 (early, minor) ranked high: no album-quality signal for known artists. added `stature` = log-scale share of the release's last.fm playcount vs the artist's most played release (`artist.getTopAlbums`, `LastFM.top_albums`); 1 = main release, 0.5 = 1/10, 0 = ≤1/100 or missing from a known discography. fit = 0.5 artist + 0.25 tag + 0.25 stature (`FIT_WEIGHTS`), pending eval.
- deezer covers the candidates: 249/250 top new artists found (only OFWGKTA missing) → soundcloud-rap weakness is in ranking, not coverage.
- `heard` per pool album = distinct scrobbled tracks; ≥3 (`HEARD_MIN_TRACKS`) hidden by default (checkbox «показывать уже слушанное»).
- site: `/wishlist` page = my list (table `my_wishlist`, «хочу послушать» button per rec) + rym wishlist from export + «слушала, но не оценила» from scrobbles (≥3 tracks, no rating).
- taste modes: NMF (12) over the tf-idf tag space of rated + pool albums; each pool album gets `mode` (top-4 tags label) and `mode_affinity` (rating-weighted mean of my albums in it). ui: «вкус» filter + «по группам» view. not used in ranking. first run: shoegaze/dream pop +0.59, cloud rap/emo rap/plugg +0.32, ambient/drone +0.29, experimental hip hop +0.29, … trap/plugg/southern −0.22, russian hip-hop −0.45. note: generic trap/plugg mode has negative affinity → tag_fit pushes that cluster down.
- album-level eval (`uv run evaluate.py albums`): 5 folds over rated albums; each fold copies the db, deletes the held-out ratings and their scrobbles, builds a full pool; held-out albums found in the pool are scored by `recommend.features`. metrics per segment (all / rap / sc rap by artist last.fm tags): in_pool (liked held-out that reach the pool), top100, liked_pct vs disliked_pct (score percentile among all candidates), auc liked (≥4) vs disliked (≤3). pools cached in `data/eval_pools.json` (delete after changing build_pool) so ranking changes re-score instantly.
- «не хочу» button → table `my_skip`, album hidden from recs (also removed from my_wishlist); undo on /wishlist. not used as a negative taste signal yet (could later: small negative weight for the artist / tags).
- small inline js: want/unwant/skip without page reload; forms still work without js.
- troll tags (govno, overrated, …) added to `JUNK_TAGS`; via names deduped across fused sources.
- pool widened after first album eval (in_pool was 0.38; misses: 70 artist not in pool, 18 cut by per-artist cap, 9 title mismatch incl. html entities in export): N_KNOWN_ARTISTS 80→300, ALBUMS_PER_ARTIST 3→5, export text html-unescaped, norm_title drops every (...)/[...] part.
- **user rejected content-based signals (2026-11-29): cover art similarity, text embeddings of tags, audio embeddings — don't propose them again.** focus stays on behavioural/graph sources (similar artists, co-listening, collab/producer graph) + ranking on her ratings.
- **«хочу послушать» is not a taste signal** (user: she may listen and dislike it). only ratings train the model. «не хочу» = hide only; a weak negative for similar albums only if eval shows no harm, and tell the user first.
- user picked new sources: **listenbrainz, genius (producer/feature graph), collab graph from own scrobbles**. ranking is my call (tune weights on eval, diversity). bandcamp/labels/fresh releases: "хз" (not now). wants a better «почему» card on hover → done (similar liked/disliked rated albums by tag cosine, artist's ratings, tags, mode, stature).
- rym connections / other users: no automation. offered manual option: user saves high-compatibility users' rating pages via cmd+s, parsed offline. awaiting answer. aoty: no api; robots allows album/artist/user rating pages; ToS not yet found → research subagent checking.
- `sources.scrobble_collabs`: performers + producers credited in my own scrobbles (`feat./ft./featuring`, `(with …)`, `(prod. …)`, "A & B" split only if a part is a standalone artist; producers count 0.5). score = Σ seed_w · log1p(shared tracks). `fuse` now takes weights. artist eval: alone 0.14/0.18/0.25/0.31; fused lastfm+deezer+collabs at weight 0.7 → **0.305/0.381/0.441/0.508** vs 0.305/0.347/0.415/0.466 → in the pool (`CANDIDATE_SOURCES`, `SOURCE_WEIGHTS`). why-card shows «нашли через».
- album eval after widening pool (before collabs): explore 0 → in_pool 0.57 (was 0.38), top100 0.34 (0.30), auc 0.70; sc rap in_pool 0.69, top100 0.52.
- album eval with collabs in the pool: unchanged (explore 0: top100 0.34, sc rap 0.54, auc 0.69–0.73) → kept (collabs mostly add new artists; album eval is mostly known artists).
- rym wishlist page: 71/102 wishlist albums were already in the pool; the other 31 (not on deezer) now go into the pool with last.fm cover/tags (`LastFM.album_info`), deduped by title against wishlist albums already there (rym "Lazygod" = deezer "Cartier God"). page uses pool items → covers, tags, mode, «почему», sorted by score.
- genius token in `.env` (`GENIUS_TOKEN`, client access token; client secret not stored). `genius.py`: song fields `producer_artists`, `featured_artists`, `custom_performances` verified; `/artists/{id}/songs` of a producer lists songs made for others (verified on Nurse). `genius_graph`: top 150 seeds × 10 popular songs → feats + producers; top 120 producers × 50 songs → artists they produced for, / log2(2 + spread). crawl running, eval pending.
- `listenbrainz.py`: lb-radio `/1/lb-radio/artist/{mbid}?mode=easy` = unranked set (dict keyed by mbid, `similar_artist_name`, `total_listen_count`); mbids from scrobbles (181/300 top seeds) else musicbrainz search (1.1 s pacing, 503 = busy → backoff). contribution w/sqrt(set size). crawl running, eval pending.
- AOTY rejected: ToS (2026-02-25) forbids bots/scrapers and collecting ratings; cloudflare challenge on plain requests; community api broken.
- ranking: FIT_WEIGHTS grid on album-eval folds (split 0-2 / 3-4) → flat optimum, picked artist 0.5 / tag 0.2 / stature 0.3 (+0.01 top100 on both halves); mode affinity in fit = no gain. added MMR diversity over the top 200 (penalty 0.25 · max tag-cosine to already picked).
- «слушала» button → table `my_heard`: hidden from recs, listed on /wishlist under «отметила «слушала», оценить на rym» until the rating shows up in an export. not a taste signal by itself.
- «по группам» = the same top-n as the plain list laid out by mode (was: 5 per mode, n ignored); rows keep their overall rank number.
- scrobbles only start 2025-01-09 (last.fm account registered 2025-01-10) → anything heard earlier is invisible; that's why recs show liked-but-unrated releases. offered: quick rating on the site (local ratings as signal until the rym export has them) — awaiting answer. compilations dropped from candidates (greatest hits / best of / anthology / collection / complete edition).
- my «хочу послушать» list = like rym wishlist: stays in recs (flag wishlist, exempt from fit floor and per-artist cap; both wishlists now bypass the fit floor), and survives pool rebuilds (appended from `my_wishlist` if its artist dropped out).
- site tabs: рекомендации / хочу послушать (my list + rym wishlist) / оценить (marked «слушала» not yet rated + scrobbled-unrated) / скрыто («не хочу», with «вернуть»). counts in tabs, active tab underlined; freshness line (ratings count, export date, last scrobble, pool build time); page auto-refreshes while «обновить» runs; slider tooltips; recs tab remembers the last knob settings (localStorage, try/catch).
- listenbrainz: empty 200 bodies under load → not cached, treated as unknown.
- **no rating on the site** (user, 2026-11-29): she rates on rym only; ratings reach the model only via the csv export.
- heard states (`recommend.heard_state`): share of the album's tracks scrobbled (deezer `nb_tracks`, else last.fm album.getInfo track list) ≥ `FINISHED` 0.6 → finished (hidden from recs, «оценить» tab); less → started («начала: n/m тр.», stays in recs, passes the fit floor); one track ≥ `REPEAT_PLAYS` 8 with the rest barely heard → repeat («трек на репите»). `build_heard` covers every scrobbled unrated album (≥2 tracks or a repeat), saved in table `heard`, rebuilt with the pool; «хочу послушать» tab has a «дослушать» section (repeat first). example that triggered this: scrobbles store artist «friends&», album «folx» — 8 tracks heard of a long album → was wrongly in «оценить».
- **github: https://github.com/asyasocute/recommender (private)**, created 2026-11-29. not committed: `.env`, `data/`, `cache/`, `.chrome/`, `.venv/`, `fetch.py` (user: don't publish the rym scraper). usernames moved to `.env` (`RYM_USER`, `LASTFM_USER`), notes use `<rym user>` / `<last.fm user>`. `cache_path` moved from fetch.py to rym.py. commits without co-author lines (user's global rule).
- gotcha 2026-11-29: the user pressed «обновить» while web.py ran pre-change code → it overwrote the pool without heard states. **after changing recommend.py/web.py, restart web.py before anything else.**
- heard list drops singles (≤2 tracks, or title = the only track); «дослушать» shows the first 100 (repeat by plays, then by recency). counts after rebuild: finished 272, started 333, repeat 121.
- TODO (user, later): project structure is flat and messy → reorganize into a package (e.g. sources/, web/, eval/, data access) — after the current source work.
- recs page: «другие →» = next n of the same ordering (seed pinned in the url; wraps around), «перемешать» = new seed (min gumbel tau 0.08 so it changes even at explore 0). data rebuild moved to the bottom as «обновить данные» with an explanation.
- «дослушать» rule tightened (user: Ke$ha Animal 1/18 tr, «Tik Tok» 13× is not something to finish): one heard track counts only if on repeat (≥8) AND the artist has ≥5 distinct scrobbled tracks (`ARTIST_BREADTH`) AND the album has ≥4 tracks; otherwise ≥2 distinct tracks needed. track-vs-album listener ratio was tried for hit detection and rejected (editions on last.fm have tiny listener counts). «убрать» button on дослушать rows (→ my_skip). genius artist eval: alone 0.08/0.14/0.19/0.23; +genius at 0.5 → 0.28/0.41/0.46/0.48 vs 0.305/0.381/0.441/0.508 (mixed), at 1.0 worse.
- recs page: paging removed (user: pointless, page 2 was as good as page 1); one «перемешать» = new seed, sampling noise floor 0.10 (0.12 let fits below the pool median in; 0.10 keeps mean fit ~0.80). rym wishlist rows have no «хочу» button. «дослушать» moved to the bottom of its tab and now = started albums that pass the fit floor (model decides), started albums outside the pool are added to it for scoring. listenbrainz in the fusion at 1.0: artist recall 0.339/0.432/0.508/0.542 (vs 0.305/0.381/0.441/0.508); lb alone 0.24/0.31/0.33/0.41. genius not in (hurts @25). album eval gets random / popularity baselines.
- «оценить» tab, scrobble-finished rows: covers (last.fm album.getInfo image stored in the heard list, else pool), «слушала» (→ my_heard, moves to the top section) and «не слушала» (→ table `my_unheard`: overrides scrobble detection, the album counts as unheard in recs again).
- **album eval vs baselines (2026-11-29, pool with listenbrainz)**, 5 folds, 178 liked held-out, ~2400 candidates per fold:
  - model explore 0: top100 0.33, liked percentile 0.87, auc liked-vs-disliked 0.70; explore 0.5: 0.27 / 0.86 / 0.73.
  - popularity baseline (deezer fans): 0.07 / 0.70 / 0.59. random: 0.02 / 0.51 / 0.52.
  - segments: sc rap strongest (top100 0.52, auc 0.79), "other" (indie/electronic/etc.) weakest (in_pool 0.47, top100 0.18, auc 0.60).
  - ceiling: in_pool 0.57 — 43% of liked albums never become candidates. biggest lever left; second is ranking for non-rap.
  - caveat: eval = re-finding albums she found herself; real quality of unheard recs only via her feedback (button clicks).
- pool-miss diagnosis (album eval, liked held-out not in pool): main gap = artists i've heard a little of were excluded from similar-artist candidates (known) but weren't in the top-300 seeds either → mbv Loveless, Daft Punk RAM, Sade Love Deluxe, Yung Lean Warlord, Nettspend BAFK missing. fix: similar artists from all sources incl. known ones (only negative-weight seeds dropped), N_NEW_ARTISTS 250→400. other misses: 13 artists not on deezer (godspeed…), ~10 title mismatches across scripts (時間, Icedancer), singles.
- user on rating noise: opinions change "по-разному"; careless ratings can be off by ~1.5 stars either way (7/10 vs 4/10). → `Seeds.rating_weight`: optional halving of low ratings for "busy" artists (top 5% by decayed plays), `LOW_RATING_SHRINK` (1.0 = off until eval says otherwise); `evaluate.robustness`: nudge 15% of ratings by ±0.5–1 (and ±1–1.5), rebuild, top-50 overlap with the clean run.
- «хочу послушать» tab: textarea to add by hand, one «artist — album» per line (– or - too); `recommend.resolve_album`: deezer album search → deezer track search (→ its album) → last.fm → as typed. form parsed from the urlencoded body by hand (no python-multipart). light css polish (consistent buttons/inputs, row hover, rounded covers/tags), same minimal design.
- album eval after the candidate-gap fix: in_pool 0.57 → 0.61 (sc rap 0.69 → 0.75), but top100 0.33/0.27 → 0.28/0.25 (explore 0/0.5) because weakly-similar known artists ranked too high; `KNOWN_VIA_SIMILAR` 0.3 (artist_score factor for known artists that come only via similarity) → 0.31/0.29. auc not comparable across these runs (disliked set grew 67 → 79).
- robustness (15% of ratings nudged ±0.5–1 star, 3 runs): top-50 overlap with clean 0.78 / 0.88 / 0.84 → single careless ratings don't move the list much.
- recs page: checkbox «скрыть «хочу послушать»» (nowant=1). feedback metric under the list: of the albums shown in the last 30 days (table `shown`, logged per render), share marked хочу / слушала / не хочу — the only honest quality signal for unheard recs.
- robustness ±1–1.5 stars on 15% of ratings: top-50 overlap 0.76 / 0.80 / 0.92.
- low-rating shrink A/B (halve low ratings of busy artists): in_pool 0.61 → 0.63 (sc rap 0.75 → 0.82), top100 same, auc 0.65 → 0.62 — eval is biased against it (its labels are the ratings being distrusted). no clear win → `LOW_RATING_SHRINK` stays 1.0 (off); one-line switch in `recommender/sources.py`.
- **restructured 2026-11-29** (user asked): package `recommender/` (paths, store, sync, rym, text, sources, clients/{lastfm,deezer,listenbrainz,genius}, candidates, heard, rank, evaluate, web/{app.py, static/}), `experimental/` (taste, bandcamp). recommend.py split into text / heard / rank / candidates; library()/unique() moved to sources. run as `uv run python -m recommender.<module>`. css/js now static files. verified: sync --offline, candidates --rebuild, evaluate albums (cached), all pages + buttons.
- status: done — candidate sources lastfm + deezer + scrobble collabs + listenbrainz; ranking with tuned fit weights + mmr; heard states; site tabs/buttons/hand-add/feedback metric; evals (artist, album + baselines, robustness). open — genius not in fusion (hurts @25: filter mainstream producers first); cross-script title matching; 13 liked artists not on deezer (godspeed…) → candidate albums could come from last.fm/musicbrainz instead; bandcamp prototype unused.
- **audit 2026-11-29 (ponytail-audit, all 14 findings fixed):** hand-add crashed after the restructure (local `text` shadowed the module) → fixed + test; api caches had no expiry → new releases would never appear: deezer `/artist/*` + `/search`, last.fm getSimilar / getTopAlbums, lb similar now refresh after 30 days, failed refresh falls back to the stale answer (`store.cached` / `store.stale`); `_pct` gave ties arbitrary ranks and fans=0 extras looked "most obscure" → `rankdata` average + unknown fans = middle (eval: same top100/auc, niche=1 top100 0.07 → 0.10); network errors now retried in deezer / last.fm / genius; sync start guarded by a lock (double click); POSTs from other origins → 403, `_safe_back` blocks `/\\host`; most-played-track uses accumulated counts; dead code removed (scrobbled_albums, rym collection parser, playwright dep — the local fetch.py now needs `uv run --with playwright`); one `extra()` helper for added albums + `lastfm.cover()`; heard list built once per rebuild (inside build_pool); `shown` → `seen` (one row per album); index param `show_heard` (alias heard). tests: `tests/` (pytest, temp db copy, resolve_album stubbed) — pages, skip/unskip, heard → relisten, hand-add, foreign-origin post, sync refusal + rating history. 7 pass.
- «хочу переслушать» on the «оценить» tab (user): → my_wishlist (so back in recs), out of my_heard / the rate list.
- sliders renamed for the user (she found "niche" and the number unclear): «знакомое ↔ новое» (explore), «популярное ↔ малоизвестное» (niche), «сколько» (n); numbers hidden, url params unchanged.
- **rym's own recommendations** (user pasted the «Sonemic Recommends» page, 2026-11-29): she copies the page by hand (no requests to rym) into «вставить рекомендации rym» on the recs page → `rym.parse_recs_text` (only the Recommends block; «Sonemic Challenge» = metal/jazz/classical outside her genres, skipped unless she asks) → each album resolved on deezer trying latin/native spellings (`candidates.resolve_rym_rec`) → table `rym_recs` (latest paste replaces) → added to the pool as candidates (via "rym") and labelled «rym советует · avg» + why-card line with rym avg / ratings / genres. pool rebuilds in the background after a paste.
- rym affinities shown on that page (her taste per rym, for sanity-checking our modes): genres — alternative rock +89% (42), art rock +89% (14), indietronica +88% (15), cloud rap +87% (50), experimental hip hop +84% (61), art pop +81% (30), indie rock +79% (25), edm +74% (48), glitch pop +69%, industrial hip hop +67%, post-rock +67%, trap +63% (129), post-industrial +62%, electropop +61%, contemporary r&b +59%. descriptors — progressive, lush, bittersweet, melancholic, melodic, passionate, atmospheric, surreal, futuristic, sad, bright, ethereal, romantic, anxious, longing (all +90–100%). years: 2020s > 2010s > 2000s. rym recs lean alt/indie rock (cure, smashing pumpkins, built to spill, modest mouse) + cloud rap (lucki, black kray, gravity boys, metro zu) + indietronica — our pool is rap-heavier; worth comparing once imported.
- user doesn't want a paste box for rym recs on the site (removed). instead, on request, I open her rym recommendations page once via her helium (CDP, local fetch.py, `uv run --with playwright`) → saved in cache/html → `uv run python -m recommender.rym_import` (`rym.parse_recs_html`, «Sonemic Recommends» only) → `rym_recs` table.
- rym recs vs ours (2026-11-29, 99 rym recs): only 9 were in our pool (we ranked Smashing Pumpkins / Placebo top 10%, the rest mid/low); 90 we never proposed — mostly alt/indie rock, art pop, indietronica (built to spill, modest mouse, broken social scene, postal service, stereolab, sufjan, fiona apple, sheena ringo) + old cloud rap (metro zu, black kray, gravity boys, yung bruh, surf gang). that's exactly our weak segment ("other": in_pool 0.49). 28 of them by artists she knows.
- as album extras only, the model buried them (16/99 passed the fit floor, 0 in top 30: artist_score 0 because no similarity link) → `sources.rym_recs` is now a fused candidate source (weight 1.0, position weight 1/log2(pos+2)) → 83/99 pass the floor, 1 / 3 / 4 in top 30 at explore 0 / 0.5 / 1. can't be evaluated offline (rym saw all her ratings → leakage); judged online: the feedback line under the recs is split «наши» vs «от rym».

## handoff 2026-11-29 (end of session; next agent: read this section first)

**state:** everything committed and pushed to github.com/asyasocute/recommender (private). site: `uv run python -m recommender.web` → http://127.0.0.1:8000 (restart it after any code change). tests: `uv run pytest` (7, all green). a pool rebuild with the last changes may still have been running when the session ended — if the site looks stale, run `uv run python -m recommender.candidates --rebuild`.

**done this session (details above):** listenbrainz + scrobble-collab sources; candidate-gap fix (known low-weight artists); KNOWN_VIA_SIMILAR 0.3; heard states (finished / started / repeat, model decides «дослушать»); site tabs (рекомендации / хочу послушать / оценить / скрыто), buttons хочу / слушала / не хочу / не слушала / переслушать, hand-add «artist — album», reroll, clear slider names, why-card, feedback metric split «наши» vs «от rym»; restructure into `recommender/`; audit fixes (cache expiry 30 d, tie-aware percentiles, retries, lock, origin check, tests); rym recs as a fused source (`recommender/rym_import.py`, page fetched only when she asks).

**last changes (2026-11-29, after the audit), not yet covered by an album eval:**
- cross-script rated albums: `candidates._rated_aliases` (deezer search maps 무너지기 → Crumbling, ワールドイズユアーズ → World Is Yours; romanizations like ランプ幻想 = Lamp Genso still slip through).
- fuzzy title match `text.same_title` (lift yr. / lift your; numbers must match so pinkprint 2 ≠ 3) for rated detection.
- `_same_artist` prefix match (blackkraylilrari / blackkray) + any rated title of ≥ 8 chars counts as rated under any artist name (black kray = sickboyrari).
- artists not on deezer (godspeed is «Black Emperor» there) → albums from last.fm top albums (`_lastfm_albums`).
- **off-streaming releases** (user: many releases she cares about aren't on streaming): per artist up to `OFF_STREAMING_PER_ARTIST` 2 last.fm albums deezer lacks, stature ≥ 0.4, ≥ 4 tracks → ~73 albums (metro zu zuology, lil tracy, yung bruh, d. savage…). these rows link to soundcloud / youtube / bandcamp search instead of deezer.

**next steps, in order:**
1. `rm data/eval_pools.json && uv run python -m recommender.evaluate albums` (~20 min) — compare with: explore 0 → in_pool 0.61, top100 0.28–0.31, auc 0.65–0.66; popular baseline top100 0.08, random 0.02. if worse, look at the last changes above first. note: the rym_recs source leaks a bit in eval (rym saw every rating).
2. genius graph: not in the fusion; hurts @25 via mainstream producers (rick rubin → ed sheeran). filter producers by spread / popularity, re-run `uv run python -m recommender.evaluate` (artist recall) with it added to `CANDIDATE_SOURCES`.
3. kana / hangul romanization for rated-title matching (would need a small dependency, ask first).
4. after ~2 weeks of her button use: compare the feedback line «наши» vs «от rym»; raise / lower the rym_recs weight (`SOURCE_WEIGHTS`, last entry).
5. visualization — she said "later".

**user rules to keep (also in CLAUDE.md):** answer in russian, terse, lowercase-ish, no filler; ask before non-trivial architecture; commits without co-author lines; don't automate rym except the recommendations page on request; «хочу послушать» is not a taste signal; no rating on the site; no audio / cover / text-embedding ideas; russian rap coverage not needed; don't overfit weights to her ratings (noise ±1.5 stars).
