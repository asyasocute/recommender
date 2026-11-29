"""local web ui. uv run python -m recommender.web → http://127.0.0.1:8000 (css/js in static/)"""
import json
import random
import threading
import traceback
from datetime import datetime, timezone
from html import escape
from urllib.parse import quote, urlencode

from pathlib import Path
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from recommender import candidates, heard, new_releases, rank, rym, sources, store, sync, text, viz
from recommender.clients import deezer
from recommender.clients.lastfm import LastFM, cover as lastfm_cover
from recommender.paths import PORT, PROFILE

app = FastAPI()
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
state = {"busy": False, "log": ""}
sync_lock = threading.Lock()  # check-then-set on a dict flag races when two POSTs land together



SOURCE_LABELS = {"lastfm_similar": "похожие на last.fm", "deezer_similar": "похожие на deezer",
                 "scrobble_collabs": "фиты/продюсеры в твоих скробблах", "listenbrainz_similar": "слушают вместе (listenbrainz)", "rym_recs": "рекомендации rym"}
# sampling noise floor: big enough that «перемешать» draws a fresh n from the whole good part of the ranking
# (the top ~100 are close in score), small enough that weak fits stay rare. explore adds more on top.
REROLL_TAU = 0.10
VIA_LABELS = {"you": "твой артист (по оценкам и прослушиваниям)", "wishlist": "артист из вишлиста", "rym": "рекомендации rym"}


TABS = (("/", "рекомендации"), ("/wishlist", "хочу послушать"), ("/rate", "оценить"), ("/hidden", "скрыто"), ("/viz", "карта"))


def _counts(db) -> dict[str, int]:
    rated = _rated(db)
    return {
        "/wishlist": sum(not rated(r[0]) for r in db.execute("select key from my_wishlist"))  # same as «мой список»
                     + db.execute("select count(*) from ratings where wishlist = 1 and rating is null").fetchone()[0],
        "/rate": sum(not rated(r[0]) for r in db.execute("select key from my_heard")),
        "/hidden": db.execute("select count(*) from my_skip").fetchone()[0],
    }


def _page(db, path, title, body):
    counts = _counts(db)
    tabs = "".join(f'<a href="{href}" class="{"on" if href == path else ""}" {"id=recs-tab" if href == "/" else ""}>'
                   f'{label}{f" <span class=m>{counts[href]}</span>" if counts.get(href) else ""}</a>' for href, label in TABS)
    refresh = '<meta http-equiv="refresh" content="5">' if state["busy"] else ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>{title}{f" · {PROFILE}" if PROFILE else ""}</title><link rel="stylesheet" href="/static/style.css"></head><body>
<nav>{tabs}{f'<span class="status">профиль {escape(PROFILE)}</span>' if PROFILE else ""}</nav>
{body}<script src="/static/app.js"></script></body></html>"""


LINK_LABELS = (("deezer.com", "deezer"), ("last.fm", "last.fm"), ("rateyourmusic.com", "rym"), ("spotify.com", "spotify"))


def _links(*urls) -> str:
    """only links that open the release itself (user: search links were useless)"""
    out = []
    for u in dict.fromkeys(u for u in urls if u):
        label = next((lab for dom, lab in LINK_LABELS if dom in u), None)
        if label:
            out.append(f'<a href="{escape(u)}">{label}</a>')
    return " · ".join(out)


def _item_links(r) -> str:
    rym_url = (r.get("rym") or {}).get("rym_url")
    return _links(r.get("deezer_url"), r.get("lastfm_url"), rym_url and rym.BASE + rym_url)


def _mine(db) -> set[str]:
    return {r[0] for r in db.execute("select key from my_wishlist")}


def _rated(db):
    """key → already rated? the pool's rule (spelling variants, rym vs streaming artist names, long titles under any
    artist), so «оценить» doesn't list albums the recs already treat as rated"""
    by_artist, titles = candidates.rated_index(db, sources.library(db, sources.Seeds(db)))
    exact = {text.album_key(ak, t) for ak, t in by_artist}
    return lambda key: key in exact or candidates.is_rated(*key.split("|", 1), by_artist, titles)


def _unheard(db) -> set[str]:
    return {r[0] for r in db.execute("select key from my_unheard")}


def _skipped(db) -> set[str]:
    """hidden from recs: «не хочу» and «прослушано»"""
    return {r[0] for r in db.execute("select key from my_skip union select key from my_heard")}


def _pairs(items):
    return ", ".join(f"{escape(t)} — {escape(a)} ({r:g})" for t, a, r, _ in items)


def _why(r):
    lines = []
    if r["known_artist"]:
        rated = ", ".join(f"{escape(t)} {x:g}" for t, x in r.get("artist_ratings") or [])
        lines.append(f"<b>твой артист.</b> {'твои оценки: ' + rated if rated else 'по прослушиваниям, альбомов не оценено'}")
    elif r["via"] and r["via"][0][0] not in VIA_LABELS:
        lines.append("<b>похож на твоих:</b> " + ", ".join(f"{escape(str(n))} ({w:.2f})" for n, w in r["via"]))
        if r.get("sources"):
            lines.append("<b>нашли через:</b> " + ", ".join(SOURCE_LABELS.get(x, x) for x in r["sources"]))
    if rym := r.get("rym"):
        if rym.get("avg"):  # albums from rym's spotify playlists come without rym's numbers
            n = f"{rym['ratings']:,}".replace(",", " ")
            lines.append(f"<b>rym советует:</b> средняя {rym['avg']:.2f} из {n} оценок · {escape(rym['genres'] or '')}")
        else:
            lines.append("<b>rym советует</b> (из его плейлиста в spotify)")
    if r.get("similar_liked"):
        lines.append(f"<b>по тегам близко к:</b> {_pairs(r['similar_liked'])}")
    if r.get("similar_disliked"):
        lines.append(f"<b>но похоже и на то, что не зашло:</b> {_pairs(r['similar_disliked'])}")
    if r.get("top_tags"):
        lines.append(f"<b>теги:</b> {escape(', '.join(r['top_tags']))}")
    if r.get("mode"):
        lines.append(f"<b>вкус:</b> {escape(r['mode'])} (твоё отношение {r['mode_affinity']:+.2f})")
    st = r["stature"]
    lines.append(f"<b>в дискографии:</b> {'главный релиз' if st >= 0.8 else 'заметный релиз' if st >= 0.5 else 'второстепенный релиз'}"
                 f" ({st:.2f}) · fit {r['fit']:.2f} · новизна {r['novelty']:.2f} · нишевость {r['obscurity']:.2f}")
    if r.get("heard"):
        lines.append(f"<b>скробблы:</b> прослушано {r['heard']} тр. с этого альбома")
    return '<div class="why">' + "".join(f"<div>{x}</div>" for x in lines) + "</div>"


def _heard_tag(r) -> str:
    st, n, total = r.get("heard_state"), r.get("heard", 0), r.get("album_tracks")
    frac = f"{n}/{total}" if total else str(n)
    if st == "repeat":
        t, plays = r["top_track"]
        return f'<span class="tag">«{escape(t)}» на репите ({plays}×), остальное {frac} тр.</span>'
    if st == "started":
        return f'<span class="tag">начато: {frac} тр.</span>'
    if st == "finished" or n:
        return f'<span class="tag">прослушано {frac} тр.</span>'
    return ""


def _rows(recs, mine, back, numbered=True):
    out = []
    for i, r in enumerate(recs, 1):
        key = text.album_key(r["artist_key"], r["title"])
        wish = ('<span class="tag">в моём списке</span>' if key in mine else
                '<span class="tag">в вишлисте rym</span>' if r["wishlist"] else "")
        known = '<span class="tag">знакомый артист</span>' if r["known_artist"] else ""
        if rym := r.get("rym"):
            avg = f" · {rym['avg']:.2f}" if rym.get("avg") else ""
            known += f'<span class="tag">rym советует{avg}</span>'
        heard = _heard_tag(r)
        via = ", ".join(VIA_LABELS.get(v[0], escape(str(v[0]))) for v in r["via"])
        img = f'<img src="{escape(r["cover"])}" alt="">' if r.get("cover") else ""
        want_qs = "?" + urlencode({"key": key, "artist": r["artist"], "title": r["title"], "cover": r.get("cover") or "",
                                   "url": r["deezer_url"] or r.get("lastfm_url") or "", "back": back})
        if key in mine:
            action, label = f"/unwant?key={quote(key)}&back={quote(back)}", "✓ в списке"
        else:
            action, label = "/want" + want_qs, "хочу послушать"
        # already on the rym wishlist: no point in a second «хочу»
        act = "" if r["wishlist"] and key not in mine else (
            f'<form class="inline" method="post" action="{escape(action)}" data-want="{escape(want_qs)}"><button class="small">{label}</button></form>')
        skip_qs = urlencode({"key": key, "artist": r["artist"], "title": r["title"], "back": back})
        act += f'<form class="inline" method="post" action="/heard?{escape(skip_qs)}"><button class="small">прослушано</button></form>'
        act += f'<form class="inline" method="post" action="/skip?{escape(skip_qs)}"><button class="small">не хочу</button></form>'
        meta = " · ".join(escape(x) for x in (r["year"], r["type"], f"{r['fans']} fans" if r["deezer_url"] else "") if x)
        out.append(
            f'<tr><td class="n">{r.get("rank", i) if numbered else ""}</td><td>{img}</td>'
            f'<td class="info"><div><span class="t">{escape(r["title"])}</span> — {escape(r["artist"])}{wish}{known}{heard}</div>'
            f'<div class="m">{" · ".join(x for x in (meta, _item_links(r)) if x)}</div>'
            f'<div class="via">через: {via}</div>{_why(r)}</td><td class="act">{act}</td></tr>'
        )
    return "".join(out)


SHOW = (("all", "всё", "рекомендации вместе с твоими списками"),
        ("new", "только новое", "без альбомов из «хочу послушать» и вишлиста rym"),
        ("lists", "из моих списков", "только «хочу послушать» и вишлист rym: что из них включить сейчас"))


@app.get("/", response_class=HTMLResponse)
def index(request: Request, explore: float = 0.5, niche: float = 0.5, n: int = 30, seed: int | None = None,
          show_heard: int = Query(0, alias="heard"), group: int = 0, show: str = "all"):
    explore, niche, n = min(max(explore, 0), 1), min(max(niche, 0), 1), min(max(n, 1), 200)
    show = show if show in {k for k, _, _ in SHOW} else "all"
    nowant, onlywish = show == "new", show == "lists"
    if seed is None:  # the seed lives in the url so a page reload shows the same list
        return RedirectResponse(f"/?{urlencode(dict(request.query_params) | {'seed': random.randrange(10**6)})}", status_code=303)
    db = store.connect()
    pool = candidates.load_pool(db) or []
    back = str(request.url.path) + (f"?{request.url.query}" if request.url.query else "")
    mine = _mine(db)  # read before filtering the pool
    # rank the whole pool once so mode filters/groups don't shift the percentile features
    skipped = _skipped(db)
    # my «хочу послушать» list behaves like the rym wishlist: stays in recs, exempt from the fit floor and per-artist cap
    unheard = _unheard(db)
    hidden = skipped | (mine if nowant else set())
    pool = [p | ({"wishlist": True} if k in mine else {}) | ({"heard_state": None, "heard": 0} if k in unheard else {})
            for p in pool if (k := text.album_key(p["artist_key"], p["title"])) not in hidden]
    if onlywish or nowant:  # lists only (what to play next out of them) / nothing from them (mine is gone already, drop rym's)
        pool = [p for p in pool if p["wishlist"] == onlywish]
    ranked = rank.rank(pool, explore, niche, len(pool), seed, hide_heard=not show_heard, min_tau=REROLL_TAU,
                       exempt_wishlist=not onlywish) if pool else []
    modes = sorted({(p.get("mode_affinity") or 0, p["mode"]) for p in pool if p.get("mode")}, reverse=True)
    items = [r | {"rank": i} for i, r in enumerate(ranked, 1)][:n]
    reroll = "/?" + urlencode({k: v for k, v in request.query_params.items() if k != "page"} | {"seed": random.randrange(10**6)})
    if group:
        # the same top-n as the plain list, just laid out by taste mode (modes i like most first)
        body = ""
        for aff, m in modes + [(0, None)]:
            part = [r for r in items if r.get("mode") == m]
            if part:
                title = escape(m) if m else "без тегов"
                body += f'<h2>{title} <span class="m">· {len(part)} · твоё отношение {aff:+.2f}</span></h2><table>{_rows(part, mine, back)}</table>'
    else:
        body = f"<table>{_rows(items, mine, back)}</table>"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with db:
        db.executemany("insert or ignore into seen values (?,?)", [(text.album_key(r["artist_key"], r["title"]), now) for r in items])
    seg = "".join(f'<label title="{t}"><input type="radio" name="show" value="{k}" {"checked" if k == show else ""}><span>{label}</span></label>'
                  for k, label, t in SHOW)
    status = "обновляется… (страница обновится сама)" if state["busy"] else escape(state["log"])
    empty = "" if pool else "<p>пула кандидатов нет — нажми «обновить».</p>"
    return _page(db, "/", "рекомендации", f"""
<form class="knobs" method="get">
  <label class="slider" title="влево — неуслышанные альбомы твоих артистов; вправо — новые артисты и то, что не похоже на уже любимое">
    <span class="end">знакомое</span><input type="range" name="explore" min="0" max="1" step="0.05" value="{explore}"><span class="end">новое</span></label>
  <label class="slider" title="влево — известные альбомы (много слушателей); вправо — малоизвестные (мало слушателей на deezer)">
    <span class="end">популярное</span><input type="range" name="niche" min="0" max="1" step="0.05" value="{niche}"><span class="end">малоизвестное</span></label>
  <a class="btn" href="{escape(reroll)}" title="заново выбрать {n} из всех хорошо подходящих">перемешать</a>
  <div class="seg">{seg}</div>
  <label title="альбомы, дослушанные по скробблам, обычно скрыты"><input type="checkbox" name="heard" value="1" {"checked" if show_heard else ""}> дослушанное</label>
  <label title="та же подборка, разложенная по группам вкуса"><input type="checkbox" name="group" value="1" {"checked" if group else ""}> по группам</label>
  {f'<input type="hidden" name="n" value="{n}">' if n != 30 else ""}<input type="hidden" name="seed" value="{seed}">
</form>
{empty}{body}
<div class="bar foot"><form method="post" action="/sync" class="inline"><button>обновить данные</button></form>
  <span class="hint">свежий экспорт rym из ~/Downloads + новые скробблы с last.fm → пересобрать кандидатов (несколько минут). {status}</span></div>
<div class="fresh">{_freshness(db)}</div>
<div class="fresh">{_feedback(db)}</div>""")


def _feedback(db, days=30) -> str:
    """of the albums the recs page showed in the last `days`, how many i then marked — split into albums rym itself
    recommends and the rest. the honest quality number: the offline eval only re-finds albums i already found myself"""
    lines = []
    for label, cond in (("наши", "key not in (select key from rym_recs)"), ("от rym", "key in (select key from rym_recs)")):
        row = db.execute(f"""
            with s as (select key, first_shown_at from seen
                       where datetime(first_shown_at) >= datetime('now', '-{days} days') and {cond}
                         and not exists (select 1 from my_wishlist w where w.key = seen.key and w.added_at < seen.first_shown_at))
            select count(*),
                   sum(exists (select 1 from my_wishlist w where w.key = s.key and w.added_at >= s.first_shown_at)),
                   sum(exists (select 1 from my_heard h where h.key = s.key and h.added_at >= s.first_shown_at)),
                   sum(exists (select 1 from my_skip k where k.key = s.key and k.added_at >= s.first_shown_at))
            from s""").fetchone()
        # only marks made after the album was shown, and not albums already on my list: those were never discoveries
        n, want, heard, skip = (x or 0 for x in row)
        if not n:
            continue
        pct = lambda x: f"{100 * x / n:.0f}%"
        marked = want + heard + skip
        hit = f" · из отмеченных «не хочу» {100 * skip / marked:.0f}%" if marked else ""
        lines.append(f"{label}: показано {n}, хочу {want} ({pct(want)}), прослушано {heard} ({pct(heard)}), не хочу {skip} ({pct(skip)}){hit}")
    return f"за {days} дней — " + " · ".join(lines) if lines else ""


def _freshness(db) -> str:
    n = db.execute("select count(*) from ratings where rating is not null").fetchone()[0]
    synced = db.execute("select max(synced_at) from ratings").fetchone()[0] or ""
    last = db.execute("select max(uts) from scrobbles").fetchone()[0]
    try:
        built = db.execute("select built_at from pool").fetchone()[0]
    except Exception:
        built = None
    parts = [f"оценок {n}", f"экспорт rym загружен {synced[:10]}"]
    if last:
        parts.append(f"скробблы до {datetime.fromtimestamp(last, timezone.utc):%Y-%m-%d}")
    if built:
        parts.append(f"кандидаты собраны {built[:16].replace('T', ' ')} utc")
    return " · ".join(parts)


def _scored(pool):
    """every pool item with its ranking features (no floor, no noise, no per-artist cap)"""
    if not pool:
        return []
    f = rank.features(pool)
    return [p | {k: round(float(f[k][i]), 3) for k in ("fit", "novelty", "obscurity", "stature", "score")} | {"keep": bool(f["keep"][i])}
            for i, p in enumerate(pool)]


def _pool_index(db):
    scored = _scored(candidates.load_pool(db) or [])
    return scored, {text.album_key(p["artist_key"], p["title"]): p for p in scored}


def _relisten_btn(r, back):
    qs = escape(urlencode({"key": r["key"], "artist": r["artist"], "title": r["title"], "back": back}))
    return (f'<form class="inline" method="post" action="/relisten?{qs}"><button class="small">переслушать</button></form>'
            f'<form class="inline" method="post" action="/rated?{qs}"><button class="small">уже оценено</button></form>')


def _plain_row(r, note, action, label, back, relisten=False):
    r = dict(r)
    img = f'<img src="{escape(r["cover"])}" alt="">' if "cover" in r.keys() and r["cover"] else ""
    return (f'<tr><td class="n"></td><td>{img}</td><td><div><span class="t">{escape(r["title"])}</span> — {escape(r["artist"])}</div>'
            f'<div class="m">{" · ".join(x for x in (note, _links(r.get("url"))) if x)}</div></td><td class="act">'
            f'{_relisten_btn(r, back) if relisten else ""}'
            f'<form class="inline" method="post" action="{action}?key={quote(r["key"])}&back={back}"><button class="small">{label}</button></form></td></tr>')


TODO_SHOWN = 100
TODO_FIT_SHARE = 0.25
FORGOTTEN_DAYS = 180   # a 4+ album not scrobbled for this long (or never) counts as forgotten
FORGOTTEN_SHOWN = 20


def _forgotten(db) -> list[tuple[dict, int | None]]:
    """albums rated 4+ with no scrobble in FORGOTTEN_DAYS: (item, last play uts or None). a different FORGOTTEN_SHOWN
    each day (seeded by the date), shown best-rated first"""
    seeds = sources.Seeds(db)
    lib = sources.library(db, seeds)
    last, last_title = {}, {}
    for r in db.execute("select artist, album, max(uts) as uts from scrobbles where album is not null group by artist, album"):
        k, t = seeds.alias.get(sources.norm(r["artist"]), sources.norm(r["artist"])), text.norm_title(r["album"])
        last[(k, t)] = max(last.get((k, t), 0), r["uts"])
        last_title[t] = max(last_title.get(t, 0), r["uts"])
    # native-script titles rated on rym (무너지기) are scrobbled under their latin alias (crumbling), found by the rebuild
    aliases = {}
    for r in db.execute("select artist_key, title from rated_alias"):
        aliases.setdefault(r["artist_key"], []).append(r["title"])
    by_item = {}  # a collab sits in lib under each artist: its last play is the latest over all of them
    for key, item in lib.items():
        if item["rating"] is not None and item["rating"] >= 4 and item["title"]:
            # a long title counts under any artist name, as in the rated check (капуста хаус: rym and last.fm credit different acts)
            plays = (by_item.get(id(item), (item, None))[1], last.get(key), last_title.get(key[1]) if len(key[1]) >= 8 else None,
                     *(last.get((key[0], a)) for a in aliases.get(key[0], []) if candidates.NON_LATIN.search(item["title"])))
            by_item[id(item)] = (item, max(filter(None, plays), default=None))
    cutoff = datetime.now(timezone.utc).timestamp() - FORGOTTEN_DAYS * 86400
    pool = [(item, uts) for item, uts in by_item.values() if not uts or uts < cutoff]
    picked = random.Random(datetime.now().date().isoformat()).sample(pool, min(FORGOTTEN_SHOWN, len(pool)))
    return sorted(picked, key=lambda x: -x[0]["rating"])


def _forgotten_rows(db) -> str:
    fm, fav = LastFM(db), sources.favorites(db)
    rows = []
    for item, uts in _forgotten(db):
        when = f"последний раз {datetime.fromtimestamp(uts, timezone.utc):%Y-%m-%d}" if uts else "в скробблах нет"
        rows.append(_rated_row(item, fm, f"твоя оценка {item['rating']:g} · {when}", "/wishlist?v=forgotten", _fav_key(item) in fav))
    return "".join(rows)


WISH_VIEWS = (("mine", "мой список"), ("new", "новинки"), ("rym", "вишлист rym"), ("forgotten", "забытые любимые"), ("todo", "дослушать"))


@app.get("/wishlist", response_class=HTMLResponse)
def wishlist(v: str = "mine"):
    db = store.connect()
    v = v if v in dict(WISH_VIEWS) else "mine"
    back = f"/wishlist?v={v}"
    scored, by_key = _pool_index(db)
    rated, skipped = _rated(db), _skipped(db)
    # best fit first; albums the pool doesn't have (yet) at the end, newest first. rated ones drop out (rows stay in the table)
    mine = sorted((r for r in db.execute("select * from my_wishlist order by added_at desc") if not rated(r["key"])),
                  key=lambda r: -by_key[r["key"]]["score"] if r["key"] in by_key else 9)
    mine_keys = {r["key"] for r in mine}
    # best fit first; a collab can sit in the pool under each artist → one row per album key
    rym = {}
    for p in sorted((p for p in scored if p["wishlist"]), key=lambda p: -p["score"]):
        k = text.album_key(p["artist_key"], p["title"])
        if k not in mine_keys and k not in skipped:
            rym.setdefault(k, p)
    started = {}
    for p in sorted(scored, key=lambda p: -p["score"]):
        k = text.album_key(p["artist_key"], p["title"])
        if p.get("heard_state") in ("started", "repeat") and k not in skipped and not rated(k):
            started.setdefault(k, p)
    # only the ones the model thinks fit me well: top TODO_FIT_SHARE of the whole pool by fit (the fit floor alone let 400+ in)
    cutoff = sorted(p["fit"] for p in scored)[int(len(scored) * (1 - TODO_FIT_SHARE))] if scored else 0
    todo = [p for p in started.values() if p["fit"] >= cutoff]
    counts = {"mine": len(mine), "rym": len(rym), "todo": len(todo)}
    sub = " · ".join(f'<a href="/wishlist?v={k}" class="{"on" if k == v else ""}">{label}'
                     f'{f" <span class=m>{counts[k]}</span>" if counts.get(k) else ""}</a>' for k, label in WISH_VIEWS)
    if v == "mine":
        rows = [_rows([by_key[r["key"]]], mine_keys, back, numbered=False) if r["key"] in by_key else
                _plain_row(r, f"добавлено {r['added_at'][:10]}", "/unwant", "убрать", back) for r in mine]
        body = f"""<div class="m">сверху то, что лучше подходит по вкусу; выбрать, что слушать сейчас, — галочка «только из вишлиста» в рекомендациях</div>
<input type="search" id="find" class="find" placeholder="найти альбом или артиста, чтобы добавить" autocomplete="off">
<table id="found"></table>
<table>{"".join(rows) or '<tr><td class="m">пусто — жми «хочу послушать» в рекомендациях</td></tr>'}</table>"""
    elif v == "new":
        status, rows = _new_rows(db, mine_keys, back)
        body = f"""<div class="m">альбомы и ep за {new_releases.WINDOW_DAYS} дней от твоих {new_releases.N_ARTISTS} главных артистов (по оценкам и прослушиваниям),
 из дискографий deezer; уже оценённое и скрытое не показано. релизов только на soundcloud здесь нет. {status}</div>
<table>{rows or '<tr><td class="m">пусто</td></tr>'}</table>"""
    elif v == "rym":
        rym_n = db.execute("select count(*) from ratings where wishlist = 1 and rating is null").fetchone()[0]
        body = f"""<div class="m">{len(rym)} из {rym_n} из последнего экспорта, меняется на самом rym; сверху то, что лучше подходит по вкусу</div>
<table>{_rows(list(rym.values()), mine_keys, back, numbered=False)}</table>"""
    elif v == "forgotten":
        body = f"""<div class="m">оценены на 4+, но не звучали полгода или вообще не попадали в скробблы; каждый день другие {FORGOTTEN_SHOWN}</div>
<table>{_forgotten_rows(db)}</table>"""
    else:
        body = f"""<div class="m">начато (меньше {int(heard.FINISHED * 100)}% треков по скробблам) и альбом в верхней {int(TODO_FIT_SHARE * 100)}% всех кандидатов по совпадению со вкусом; сверху то, что подходит лучше.
 ещё {len(started) - len(todo)} начатых не подходят — не показаны</div>
<table>{_rows(todo[:TODO_SHOWN], mine_keys, back, numbered=False)}</table>"""
    return _page(db, "/wishlist", "хочу послушать", f'<div class="sub">{sub}</div>{body}')


def _heard_row(h, cover=None, confirm=False):
    frac = f"{h['tracks']}/{h['total']}" if h["total"] else str(h["tracks"])
    rep = f" · «{escape(h['top'][0])}» {h['top'][1]}×" if h["top"][1] >= heard.REPEAT_PLAYS else ""
    img = f'<img src="{escape(cover)}" alt="">' if cover else ""
    return (f'<tr><td class="n"></td><td>{img}</td><td><span class="t">{escape(h["title"])}</span> — {escape(h["artist"])}'
            f'<div class="m">{frac} тр.{rep} · последний раз {datetime.fromtimestamp(h["last"], timezone.utc):%Y-%m-%d}'
            f'{" · " + _links(h.get("url")) if h.get("url") else ""}</div></td>{_confirm_btns(h) if confirm else ""}</tr>')


def _confirm_btns(h):
    qs = escape(urlencode({"key": h["key"], "artist": h["artist"], "title": h["title"], "back": "/rate"}))
    return (f'<td class="act"><form class="inline" method="post" action="/heard?{qs}"><button class="small">прослушано</button></form>'
            f'<form class="inline" method="post" action="/relisten?{qs}"><button class="small">переслушать</button></form>'
            f'<form class="inline" method="post" action="/notheard?{qs}"><button class="small">не слушано</button></form>'
            f'<form class="inline" method="post" action="/rated?{qs}"><button class="small">уже оценено</button></form></td>')


@app.get("/rate", response_class=HTMLResponse)
def rate():
    db = store.connect()
    rated = _rated(db)
    _, by_key = _pool_index(db)
    marked = [r for r in db.execute("select * from my_heard order by added_at desc") if not rated(r["key"])]
    marked_rows = []
    for r in marked:
        p = by_key.get(r["key"])
        r = dict(r) | {"cover": p.get("cover") if p else None}
        marked_rows.append(_plain_row(r, f"отмечено {r['added_at'][:10]}", "/unheard", "не слушано", "/rate", relisten=True))
    marked_keys = {r["key"] for r in marked}
    finished = [h for h in heard.load_heard(db)
                if h["state"] == "finished" and h["key"] not in marked_keys | _unheard(db) | _skipped(db) | _mine(db) and not rated(h["key"])]
    # a collab is scrobbled under each artist credit (D&G by bladee / ecco2k / thaiboy): one row per title
    finished = list({text.norm_title(h["title"]): h for h in reversed(finished)}.values())[::-1]  # first one per title wins
    heard_rows = [_heard_row(h, h.get("cover") or (by_key.get(h["key"]) or {}).get("cover"), confirm=True) for h in finished]
    return _page(db, "/rate", "оценить", f"""
<p class="hint">оцени на rym (ссылка «rym» у каждого альбома), потом скачай экспорт и нажми «обновить» в рекомендациях — оценённое отсюда уйдёт само и попадёт в модель.</p>
<h2>отмечено «прослушано» ({len(marked)})</h2>
<table>{"".join(marked_rows) or '<tr><td class="m">пусто — жми «прослушано» в рекомендациях</td></tr>'}</table>
<h2>дослушано по скробблам, но не оценено ({len(finished)})</h2><div class="m">от {int(heard.FINISHED * 100)}% треков альбома, оценки на rym нет</div>
<table>{"".join(heard_rows)}</table>""")


@app.get("/hidden", response_class=HTMLResponse)
def hidden():
    db = store.connect()
    _, by_key = _pool_index(db)
    rows = []
    for r in db.execute("select * from my_skip order by added_at desc"):
        p = by_key.get(r["key"])
        rows.append(_plain_row(dict(r) | {"cover": p.get("cover") if p else None}, f"скрыто {r['added_at'][:10]}", "/unskip", "вернуть", "/hidden"))
    return _page(db, "/hidden", "скрыто", f"""
<h2>не хочу слушать ({len(rows)})</h2><div class="m">скрыто из рекомендаций; «вернуть» — снова показывать</div>
<table>{"".join(rows) or '<tr><td class="m">пусто</td></tr>'}</table>""")


VIEWS = (("map", "карта вкуса"), ("3d", "3d"), ("graph", "артисты"), ("time", "слушание"), ("stats", "оценки"), ("covers", "обложки"),
         ("year", "итоги года"))
VIEW_DATA = {"map": "taste", "3d": "taste", "covers": "taste", "graph": "graph", "time": "time", "stats": "stats", "year": "years"}


@app.get("/viz", response_class=HTMLResponse)
def viz_page(v: str = "map"):
    db = store.connect()
    v = v if v in VIEW_DATA else "map"
    sub = " · ".join(f'<a href="/viz?v={k}" class="{"on" if k == v else ""}">{label}</a>' for k, label in VIEWS) + ' · <a href="/favorites">любимое</a>'
    built = viz.load(db)
    if not built:
        body = '<div class="m">ещё не собрано: «обновить данные» на рекомендациях или <code>uv run python -m recommender.viz</code></div>'
    else:
        at, data = built
        payload = json.dumps(data.get(VIEW_DATA[v], {}), ensure_ascii=False).replace("</", "<\\/")  # older builds lack «years»
        body = (f'<div class="viz" id="viz" data-view="{v}"></div><div class="tip" id="tip"></div>'
                f'<script type="application/json" id="viz-data">{payload}</script>'
                f'<div class="fresh">собрано {at[:16].replace("T", " ")} utc</div><script src="/static/viz.js"></script>')
    return _page(db, "/viz", "карта", f'<div class="sub">{sub}</div>{body}')


def _safe_back(back: str) -> str:
    # "//x" and "/\\x" are both read by browsers as another host
    return back if back.startswith("/") and not back.startswith(("//", "/\\")) else "/"


LOCAL_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


@app.middleware("http")
async def same_origin_posts(request: Request, call_next):
    """any page open in the browser can post to localhost; only accept posts from this site (or no browser at all)"""
    origin = request.headers.get("origin")
    if request.method == "POST" and origin is not None and origin not in LOCAL_ORIGINS:
        return HTMLResponse("forbidden", status_code=403)
    return await call_next(request)


@app.post("/fav")
def fav(key: str, artist: str, title: str, back: str = "/favorites"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into favorites values (?,?,?,?)", (key, artist, title, datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/unfav")
def unfav(key: str, back: str = "/favorites"):
    db = store.connect()
    with db:
        db.execute("delete from favorites where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


def _fav_key(item) -> str:
    """favourites are keyed by the rym artist name, like sources.favorite_key matches them"""
    return f"{sources.norm(item['queries'][0])}|{text.norm_title(item['title'])}"


def _fav_btn(item, on: bool, back: str) -> str:
    qs = escape(urlencode({"key": _fav_key(item), "artist": item["queries"][0], "title": item["title"], "back": back}))
    return (f'<form class="inline" method="post" action="/unfav?{qs}" data-fav="?{qs}"><button class="small">✓ любимое</button></form>' if on else
            f'<form class="inline" method="post" action="/fav?{qs}"><button class="small">в любимое</button></form>')


def _rated_row(item, fm, note, back, fav_on) -> str:
    info = fm.album_info(item["queries"][0], item["title"])
    img = f'<img src="{escape(c)}" alt="">' if (c := lastfm_cover(info)) else ""
    links = f' · {_links(info.get("url"))}' if info.get("url") else ""
    return (f'<tr><td class="n"></td><td>{img}</td><td><span class="t">{escape(item["title"])}</span> — {escape(item["queries"][0])}'
            f'<div class="m">{note}{links}</div></td><td class="act">{_fav_btn(item, fav_on, back)}</td></tr>')


@app.get("/favorites", response_class=HTMLResponse)
def favorites_page():
    db = store.connect()
    seeds = sources.Seeds(db)
    fav, fm = sources.favorites(db), LastFM(db)
    items = {_fav_key(i): i for i in sources.unique(sources.library(db, seeds)) if i["rating"] is not None and i["title"]}
    rows = []
    for k, (artist, title) in fav.items():
        if k in items:
            rows.append(_rated_row(items[k], fm, f"твоя оценка {items[k]['rating']:g}", "/favorites", True))
        else:  # a favourite that isn't rated on rym (yet)
            rows.append(_rated_row({"queries": [artist], "title": title}, fm, "не оценено на rym — считается пятёркой", "/favorites", True))
    sub = " · ".join(f'<a href="/viz?v={k}">{label}</a>' for k, label in VIEWS) + ' · <a href="/favorites" class="on">любимое</a>'
    return _page(db, "/viz", "любимое", f"""<div class="sub">{sub}</div>
<div class="m">альбомы на все времена: в модели весят как оценка на {sources.FAVORITE_BONUS:g} выше настоящей (неоценённые — как пятёрка + {sources.FAVORITE_BONUS:g}).
 добавить — поиск по оценённому ниже или «в любимое» в «забытых любимых».</div>
<input type="search" id="find" class="find" data-src="/find_rated" placeholder="найти оценённый альбом" autocomplete="off">
<table id="found"></table>
<h2>любимое <span class="m">{len(rows)}</span></h2>
<table>{"".join(rows) or '<tr><td class="m">пусто</td></tr>'}</table>""")


@app.get("/find_rated", response_class=HTMLResponse)
def find_rated(q: str = ""):
    """search box on «любимое»: my rated albums"""
    words = q.casefold().split()
    if len(q.strip()) < 2:
        return ""
    db = store.connect()
    fav, fm = sources.favorites(db), LastFM(db)
    items = [i for i in sources.unique(sources.library(db, sources.Seeds(db))) if i["rating"] is not None and i["title"]
             and all(w in f"{i['queries'][0]} {i['title']}".casefold() for w in words)]
    rows = [_rated_row(i, fm, f"твоя оценка {i['rating']:g}", "/favorites", _fav_key(i) in fav)
            for i in sorted(items, key=lambda i: -i["rating"])[:10]]
    return "".join(rows) or '<tr><td class="m">ничего не найдено</td></tr>'


@app.post("/want")
def want(key: str, artist: str, title: str, cover: str = "", url: str = "", back: str = "/"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_wishlist values (?,?,?,?,?,?)",
                   (key, artist, title, cover or None, url or None, datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return RedirectResponse(_safe_back(back), status_code=303)


def _outside_row(r, note, in_list, back, skip=False):
    """an album that isn't (necessarily) in the pool: search hits, new releases. «хочу послушать» carries cover and url"""
    qs = escape(urlencode({"key": r["key"], "artist": r["artist"], "title": r["title"], "cover": r["cover"] or "", "url": r["url"], "back": back}))
    btn = ('<span class="m">✓ в списке</span>' if in_list else
           f'<form class="inline" method="post" action="/want?{qs}" data-want="?{qs}"><button class="small">хочу послушать</button></form>')
    if skip:
        btn += f'<form class="inline" method="post" action="/skip?{qs}"><button class="small">не хочу</button></form>'
    img = f'<img src="{escape(r["cover"])}" alt="">' if r["cover"] else ""
    return (f'<tr><td class="n"></td><td>{img}</td><td><div><span class="t">{escape(r["title"])}</span> — {escape(r["artist"])}</div>'
            f'<div class="m">{note}</div></td><td class="act">{btn}</td></tr>')


NEW_RELEASES_STALE_H = 12
new_lock = threading.Lock()


def _new_releases_job():
    try:
        db = store.connect()
        new_releases.save(db, new_releases.build(db))
    except Exception:
        traceback.print_exc()
    finally:
        new_lock.release()


def _new_rows(db, mine, back) -> tuple[str, str]:
    """(status line, rows). starts a background check when the last one is older than NEW_RELEASES_STALE_H"""
    built = new_releases.load(db)
    stale = not built or (datetime.now(timezone.utc) - datetime.fromisoformat(built[0])).total_seconds() > NEW_RELEASES_STALE_H * 3600
    if stale and new_lock.acquire(blocking=False):
        threading.Thread(target=_new_releases_job, daemon=True).start()
    checking = " · проверяю сейчас, обнови страницу через минуту" if new_lock.locked() else ""
    if not built:
        return f"ещё не проверялось{checking}", ""
    skipped = _skipped(db)
    rows = [_outside_row(r, f'{r["date"]} · {r["type"]} · {_links(r["url"])}', r["key"] in mine, back, skip=True)
            for r in built[1] if r["key"] not in skipped]
    return f"проверено {built[0][:16].replace('T', ' ')} utc{checking}", "".join(rows)


@app.get("/find", response_class=HTMLResponse)
def find(q: str = ""):
    """search box on «хочу послушать»: my candidate pool first (with the usual buttons and «почему»),
    then deezer's catalogue for anything else"""
    q = q.strip()
    if len(q) < 2:
        return ""
    db = store.connect()
    mine = _mine(db)
    words = q.casefold().split()
    scored, _ = _pool_index(db)
    hits, keys = [], set()
    for p in sorted(scored, key=lambda p: -p["score"]):
        k = text.album_key(p["artist_key"], p["title"])
        if k not in keys and all(w in f"{p['artist']} {p['title']}".casefold() for w in words):
            hits.append(p)
            keys.add(k)
        if len(hits) == 8:
            break
    seeds = sources.Seeds(db)
    more = []
    for al in deezer.Deezer(db).get("/search/album", q=q, limit=15).get("data", []):
        a = sources.norm(al["artist"]["name"])
        k = text.album_key(seeds.alias.get(a, a), al["title"])
        if k in keys or al.get("record_type") == "single":
            continue
        keys.add(k)
        r = {"key": k, "artist": al["artist"]["name"], "title": al["title"], "cover": al.get("cover_medium"), "url": al["link"]}
        more.append(_outside_row(r, f'{escape(al.get("record_type", ""))} · {_links(r["url"])} · нет в кандидатах', k in mine, "/wishlist"))
    out = _rows(hits, mine, "/wishlist", numbered=False) + "".join(more)
    return out or '<tr><td class="m">ничего не найдено</td></tr>'


@app.post("/unwant")
def unwant(key: str, back: str = "/"):
    db = store.connect()
    with db:
        db.execute("delete from my_wishlist where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/skip")
def skip(key: str, artist: str, title: str, back: str = "/"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_skip values (?,?,?,?)", (key, artist, title, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        db.execute("delete from my_wishlist where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/heard")
def mark_heard(key: str, artist: str, title: str, back: str = "/"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_heard values (?,?,?,?)", (key, artist, title, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        db.execute("delete from my_wishlist where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/unheard")
def unmark_heard(key: str, back: str = "/"):
    db = store.connect()
    with db:
        db.execute("delete from my_heard where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/rated")
def rated_elsewhere(key: str, artist: str = "", title: str = "", back: str = "/"):
    """rated on rym under a title we can't match (LP! = OFFLINE!): counts as rated from now on"""
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_rated values (?,?,?,?)", (key, artist, title, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        db.execute("delete from my_heard where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/notheard")
def not_heard(key: str, artist: str = "", title: str = "", back: str = "/"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_unheard values (?,?)", (key, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        db.execute("delete from my_heard where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/relisten")
def relisten(key: str, artist: str, title: str, back: str = "/rate"):
    """heard it, want to hear it again: back into my list (and so into recs), out of «оценить»"""
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_wishlist values (?,?,?,?,?,?)",
                   (key, artist, title, None, None, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        db.execute("delete from my_heard where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/unskip")
def unskip(key: str, back: str = "/"):
    db = store.connect()
    with db:
        db.execute("delete from my_skip where key = ?", (key,))
    return RedirectResponse(_safe_back(back), status_code=303)


def _sync_job():
    try:
        db = store.connect()
        sync.sync_ratings(db, sync.parse_export(sync.latest_export()))
        sync.sync_releases(db)
        sync.import_scrobbles(db, online=True)
        candidates.save_pool(db, candidates.build_pool(db))
        viz.save(db, viz.build(db))
        new_releases.save(db, new_releases.build(db))
        state["log"] = "обновлено"
    except BaseException as e:  # SystemExit from sync carries a user-facing message
        state["log"] = f"ошибка: {e}"
        traceback.print_exc()
    finally:
        state["busy"] = False
        sync_lock.release()


@app.post("/sync")
def run_sync():
    if sync_lock.acquire(blocking=False):
        state["busy"] = True
        threading.Thread(target=_sync_job, daemon=True).start()
    return RedirectResponse("/", status_code=303)

