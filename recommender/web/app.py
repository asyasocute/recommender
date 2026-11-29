"""local web ui. uv run python -m recommender.web → http://127.0.0.1:8000 (css/js in static/)"""
import json
import random
import threading
import traceback
from datetime import datetime, timezone
from html import escape
from urllib.parse import quote, quote_plus, urlencode

from pathlib import Path
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from recommender import candidates, heard, rank, sources, store, sync, text
from recommender.clients import deezer, lastfm

app = FastAPI()
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
state = {"busy": False, "log": ""}
sync_lock = threading.Lock()  # check-then-set on a dict flag races when two POSTs land together



SOURCE_LABELS = {"lastfm_similar": "похожие на last.fm", "deezer_similar": "похожие на deezer",
                 "scrobble_collabs": "фиты/продюсеры в твоих скробблах", "listenbrainz_similar": "слушают вместе (listenbrainz)"}
# sampling noise floor: big enough that «перемешать» draws a fresh n from the whole good part of the ranking
# (the top ~100 are close in score), small enough that weak fits stay rare. explore adds more on top.
REROLL_TAU = 0.10
VIA_LABELS = {"you": "твой артист (по оценкам и прослушиваниям)", "wishlist": "артист из вишлиста", "rym": "рекомендации rym"}


TABS = (("/", "рекомендации"), ("/wishlist", "хочу послушать"), ("/rate", "оценить"), ("/hidden", "скрыто"))


def _counts(db) -> dict[str, int]:
    rated = _rated_keys(db)
    return {
        "/wishlist": db.execute("select count(*) from my_wishlist").fetchone()[0]
                     + db.execute("select count(*) from ratings where wishlist = 1 and rating is null").fetchone()[0],
        "/rate": sum(r[0] not in rated for r in db.execute("select key from my_heard")),
        "/hidden": db.execute("select count(*) from my_skip").fetchone()[0],
    }


def _page(db, path, title, body):
    counts = _counts(db)
    tabs = "".join(f'<a href="{href}" class="{"on" if href == path else ""}" {"id=recs-tab" if href == "/" else ""}>'
                   f'{label}{f" <span class=m>{counts[href]}</span>" if counts.get(href) else ""}</a>' for href, label in TABS)
    refresh = '<meta http-equiv="refresh" content="5">' if state["busy"] else ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>{title}</title><link rel="stylesheet" href="/static/style.css"></head><body>
<nav>{tabs}</nav>
{body}<script src="/static/app.js"></script></body></html>"""


def _links(artist, title, deezer_url=None):
    q = quote_plus(f"{artist} {title}")
    dz = f'<a href="{escape(deezer_url)}">deezer</a> · ' if deezer_url else ""
    return (f'{dz}<a href="https://rateyourmusic.com/search?searchterm={q}&searchtype=l">rym</a>'
            f' · <a href="https://www.last.fm/search/albums?q={q}">last.fm</a>')


def _mine(db) -> set[str]:
    return {r[0] for r in db.execute("select key from my_wishlist")}


def _rated_keys(db) -> set[str]:
    lib = sources.library(db, sources.Seeds(db))
    return {text.album_key(ak, t) for (ak, t), item in lib.items() if item["rating"] is not None}


def _unheard(db) -> set[str]:
    return {r[0] for r in db.execute("select key from my_unheard")}


def _skipped(db) -> set[str]:
    """hidden from recs: «не хочу» and «слушала»"""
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
        n = f"{rym['ratings']:,}".replace(",", " ")
        lines.append(f"<b>rym советует:</b> средняя {rym['avg']:.2f} из {n} оценок · {escape(rym['genres'])}")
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
        lines.append(f"<b>скробблы:</b> слушала {r['heard']} тр. с этого альбома")
    return '<div class="why">' + "".join(f"<div>{x}</div>" for x in lines) + "</div>"


def _heard_tag(r) -> str:
    st, n, total = r.get("heard_state"), r.get("heard", 0), r.get("album_tracks")
    frac = f"{n}/{total}" if total else str(n)
    if st == "repeat":
        t, plays = r["top_track"]
        return f'<span class="tag">«{escape(t)}» на репите ({plays}×), остальное {frac} тр.</span>'
    if st == "started":
        return f'<span class="tag">начала: {frac} тр.</span>'
    if st == "finished" or n:
        return f'<span class="tag">слушала {frac} тр.</span>'
    return ""


def _rows(recs, mine, back):
    out = []
    for i, r in enumerate(recs, 1):
        key = text.album_key(r["artist_key"], r["title"])
        wish = ('<span class="tag">в моём списке</span>' if key in mine else
                '<span class="tag">в вишлисте rym</span>' if r["wishlist"] else "")
        known = '<span class="tag">знакомый артист</span>' if r["known_artist"] else ""
        if rym := r.get("rym"):
            known += f'<span class="tag">rym советует · {rym["avg"]:.2f}</span>'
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
        act += f'<form class="inline" method="post" action="/heard?{escape(skip_qs)}"><button class="small">слушала</button></form>'
        act += f'<form class="inline" method="post" action="/skip?{escape(skip_qs)}"><button class="small">не хочу</button></form>'
        meta = " · ".join(escape(x) for x in (r["year"], r["type"], f"{r['fans']} fans" if r["deezer_url"] else "") if x)
        out.append(
            f'<tr><td class="n">{r.get("rank", i)}</td><td>{img}</td>'
            f'<td class="info"><div><span class="t">{escape(r["title"])}</span> — {escape(r["artist"])}{wish}{known}{heard}</div>'
            f'<div class="m">{meta}'
            f' · {_links(r["artist"], r["title"], r["deezer_url"])}</div>'
            f'<div class="via">через: {via}</div>{_why(r)}</td><td class="act">{act}</td></tr>'
        )
    return "".join(out)


@app.get("/", response_class=HTMLResponse)
def index(request: Request, explore: float = 0.5, niche: float = 0.5, n: int = 30, seed: int | None = None,
          show_heard: int = Query(0, alias="heard"), mode: str = "", group: int = 0, nowant: int = 0):
    explore, niche, n = min(max(explore, 0), 1), min(max(niche, 0), 1), min(max(n, 1), 200)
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
    ranked = rank.rank(pool, explore, niche, len(pool), seed, hide_heard=not show_heard, min_tau=REROLL_TAU) if pool else []
    modes = sorted({(p.get("mode_affinity") or 0, p["mode"]) for p in pool if p.get("mode")}, reverse=True)
    items = [r | {"rank": i} for i, r in enumerate((r for r in ranked if not mode or r.get("mode") == mode), 1)][:n]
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
    opts = "".join(f'<option value="{escape(m)}" {"selected" if m == mode else ""}>{escape(m)} ({aff:+.2f})</option>' for aff, m in modes)
    status = "обновляется… (страница обновится сама)" if state["busy"] else escape(state["log"])
    empty = "" if pool else "<p>пула кандидатов нет — нажми «обновить».</p>"
    return _page(db, "/", "рекомендации", f"""
<form class="knobs" method="get">
  <label class="slider" title="влево — неуслышанные альбомы твоих артистов; вправо — новые артисты и то, что не похоже на уже любимое">
    <span class="end">знакомое</span><input type="range" name="explore" min="0" max="1" step="0.05" value="{explore}"><span class="end">новое</span></label>
  <label class="slider" title="влево — известные альбомы (много слушателей); вправо — малоизвестные (мало слушателей на deezer)">
    <span class="end">популярное</span><input type="range" name="niche" min="0" max="1" step="0.05" value="{niche}"><span class="end">малоизвестное</span></label>
  <label>сколько <input type="number" name="n" min="1" max="200" value="{n}" style="width:4em"></label>
  <label>вкус <select name="mode"><option value="">все</option>{opts}</select></label>
  <label><input type="checkbox" name="group" value="1" {"checked" if group else ""}> по группам</label>
  <label><input type="checkbox" name="heard" value="1" {"checked" if show_heard else ""}> показывать уже слушанное</label>
  <label><input type="checkbox" name="nowant" value="1" {"checked" if nowant else ""}> скрыть «хочу послушать»</label>
  <input type="hidden" name="seed" value="{seed}">
  <button>показать</button>
</form>
<div class="bar"><a class="btn" href="{escape(reroll)}" title="заново выбрать {n} из всех хорошо подходящих">перемешать</a></div>
{empty}{body}
<div class="bar foot"><form method="post" action="/sync" class="inline"><button>обновить данные</button></form>
  <span class="hint">свежий экспорт rym из ~/Downloads + новые скробблы с last.fm → пересобрать кандидатов (несколько минут). {status}</span></div>
<details class="rymrecs"><summary>вставить рекомендации rym</summary>
  <form method="post" action="/rymrecs" class="add">
    <textarea name="text" rows="4" placeholder="открой на rym свои рекомендации (Sonemic Recommends), выдели всю страницу, скопируй и вставь сюда"></textarea>
    <button>загрузить</button>
  </form>
  <div class="hint">сейчас загружено: {db.execute("select count(*) from rym_recs").fetchone()[0]}. блок «Sonemic Challenge» не берётся. после загрузки кандидаты пересоберутся сами (пара минут).</div>
</details>
<div class="fresh">{_freshness(db)}</div>
<div class="fresh">{_feedback(db)}</div>""")


def _feedback(db, days=30) -> str:
    """of the albums the recs page showed in the last `days`, how many i then marked. the honest quality number:
    the offline eval only measures re-finding albums i already found myself"""
    row = db.execute(f"""
        with s as (select key from seen where datetime(first_shown_at) >= datetime('now', '-{days} days'))
        select count(*),
               sum(key in (select key from my_wishlist)), sum(key in (select key from my_heard)), sum(key in (select key from my_skip))
        from s""").fetchone()
    n, want, heard, skip = (x or 0 for x in row)
    if not n:
        return ""
    pct = lambda x: f"{100 * x / n:.0f}%"
    marked = want + heard + skip
    hit = f" · из отмеченных «не хочу» {100 * skip / marked:.0f}%" if marked else ""
    return (f"за {days} дней показано {n} альбомов: хочу {want} ({pct(want)}), слушала {heard} ({pct(heard)}), "
            f"не хочу {skip} ({pct(skip)}){hit}")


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
    return f'<form class="inline" method="post" action="/relisten?{qs}"><button class="small">хочу переслушать</button></form>'


def _plain_row(r, note, action, label, back, relisten=False):
    img = f'<img src="{escape(r["cover"])}" alt="">' if "cover" in r.keys() and r["cover"] else ""
    return (f'<tr><td>{img}</td><td><div><span class="t">{escape(r["title"])}</span> — {escape(r["artist"])}</div>'
            f'<div class="m">{note} · {_links(r["artist"], r["title"])}</div></td><td class="act">'
            f'{_relisten_btn(r, back) if relisten else ""}'
            f'<form class="inline" method="post" action="{action}?key={quote(r["key"])}&back={back}"><button class="small">{label}</button></form></td></tr>')


TODO_SHOWN = 100


def _added_note(added: str) -> str:
    return f'<div class="m">{escape(added)}</div>' if added else ""


@app.get("/wishlist", response_class=HTMLResponse)
def wishlist(added: str = ""):
    db = store.connect()
    mine = db.execute("select * from my_wishlist order by added_at desc").fetchall()
    scored, by_key = _pool_index(db)
    mine_keys = {r["key"] for r in mine}
    hidden = _skipped(db)
    rows = [_rows([by_key[r["key"]]], mine_keys, "/wishlist") if r["key"] in by_key else
            _plain_row(r, f"добавлено {r['added_at'][:10]}", "/unwant", "убрать", "/wishlist") for r in mine]
    rym_n = db.execute("select count(*) from ratings where wishlist = 1 and rating is null").fetchone()[0]
    # best fit first; a collab can sit in the pool under each artist → one row per album key
    rym = {}
    for p in sorted((p for p in scored if p["wishlist"]), key=lambda p: -p["score"]):
        k = text.album_key(p["artist_key"], p["title"])
        if k not in mine_keys and k not in hidden:
            rym.setdefault(k, p)
    rated, skipped = _rated_keys(db), _skipped(db)
    started = {}
    for p in sorted(scored, key=lambda p: -p["score"]):
        k = text.album_key(p["artist_key"], p["title"])
        if p.get("heard_state") in ("started", "repeat") and k not in rated | skipped:
            started.setdefault(k, p)
    todo = [p for p in started.values() if p["keep"]]  # only the ones the model thinks fit me
    todo_rows = _rows(todo[:TODO_SHOWN], mine_keys, "/wishlist")
    return _page(db, "/wishlist", "хочу послушать", f"""

<h2>мой список ({len(mine)})</h2><div class="m">то, что ты отметила «хочу послушать»; эти альбомы остаются и в рекомендациях</div>
<form method="post" action="/add" class="add">
  <textarea name="lines" rows="3" placeholder="добавить руками: по строке «артист — альбом» (можно трек, найду его альбом)"></textarea>
  <button>добавить</button>
</form>{_added_note(added)}
<table>{"".join(rows) or '<tr><td class="m">пусто — жми «хочу послушать» в рекомендациях</td></tr>'}</table>
<h2>вишлист на rym ({len(rym)} из {rym_n})</h2><div class="m">из последнего экспорта, меняется на самом rym; сверху то, что лучше подходит по вкусу</div>
<table>{_rows(list(rym.values()), mine_keys, "/wishlist")}</table>
<h2>дослушать ({len(todo)})</h2><div class="m">начала (меньше {int(heard.FINISHED * 100)}% треков по скробблам) и альбом подходит тебе по модели; сверху то, что подходит лучше.
 ещё {len(started) - len(todo)} начатых не подходят — не показаны</div>
<table>{todo_rows}</table>""")


def _heard_row(h, cover=None, remove=False, confirm=False):
    frac = f"{h['tracks']}/{h['total']}" if h["total"] else str(h["tracks"])
    rep = f" · «{escape(h['top'][0])}» {h['top'][1]}×" if h["top"][1] >= heard.REPEAT_PLAYS else ""
    img = f'<img src="{escape(cover)}" alt="">' if cover else ""
    return (f'<tr><td>{img}</td><td><span class="t">{escape(h["title"])}</span> — {escape(h["artist"])}'
            f'<div class="m">{frac} тр.{rep} · последний раз {datetime.fromtimestamp(h["last"], timezone.utc):%Y-%m-%d}'
            f' · {_links(h["artist"], h["title"])}</div></td>{_remove_btn(h) if remove else _confirm_btns(h) if confirm else ""}</tr>')


def _confirm_btns(h):
    qs = escape(urlencode({"key": h["key"], "artist": h["artist"], "title": h["title"], "back": "/rate"}))
    return (f'<td class="act"><form class="inline" method="post" action="/heard?{qs}"><button class="small">слушала</button></form>'
            f'<form class="inline" method="post" action="/relisten?{qs}"><button class="small">хочу переслушать</button></form>'
            f'<form class="inline" method="post" action="/notheard?{qs}"><button class="small">не слушала</button></form></td>')


def _remove_btn(h):
    qs = urlencode({"key": h["key"], "artist": h["artist"], "title": h["title"], "back": "/wishlist"})
    return f'<td class="act"><form class="inline" method="post" action="/skip?{escape(qs)}"><button class="small">убрать</button></form></td>'


@app.get("/rate", response_class=HTMLResponse)
def rate():
    db = store.connect()
    rated = _rated_keys(db)
    _, by_key = _pool_index(db)
    marked = [r for r in db.execute("select * from my_heard order by added_at desc") if r["key"] not in rated]
    marked_rows = []
    for r in marked:
        p = by_key.get(r["key"])
        r = dict(r) | {"cover": p.get("cover") if p else None}
        marked_rows.append(_plain_row(r, f"отметила {r['added_at'][:10]}", "/unheard", "не слушала", "/rate", relisten=True))
    marked_keys = {r["key"] for r in marked}
    finished = [h for h in heard.load_heard(db)
                if h["state"] == "finished" and h["key"] not in rated | marked_keys | _unheard(db) | _skipped(db) | _mine(db)]
    heard_rows = [_heard_row(h, h.get("cover") or (by_key.get(h["key"]) or {}).get("cover"), confirm=True) for h in finished]
    return _page(db, "/rate", "оценить", f"""
<p class="hint">оцени на rym (ссылка «rym» у каждого альбома), потом скачай экспорт и нажми «обновить» в рекомендациях — оценённое отсюда уйдёт само и попадёт в модель.</p>
<h2>отметила «слушала» ({len(marked)})</h2>
<table>{"".join(marked_rows) or '<tr><td class="m">пусто — жми «слушала» в рекомендациях</td></tr>'}</table>
<h2>дослушала по скробблам, но не оценила ({len(finished)})</h2><div class="m">от {int(heard.FINISHED * 100)}% треков альбома, оценки на rym нет</div>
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


def _safe_back(back: str) -> str:
    # "//x" and "/\\x" are both read by browsers as another host
    return back if back.startswith("/") and not back.startswith(("//", "/\\")) else "/"


LOCAL_ORIGINS = {"http://127.0.0.1:8000", "http://localhost:8000"}


@app.middleware("http")
async def same_origin_posts(request: Request, call_next):
    """any page open in the browser can post to localhost; only accept posts from this site (or no browser at all)"""
    origin = request.headers.get("origin")
    if request.method == "POST" and origin is not None and origin not in LOCAL_ORIGINS:
        return HTMLResponse("forbidden", status_code=403)
    return await call_next(request)


@app.post("/want")
def want(key: str, artist: str, title: str, cover: str = "", url: str = "", back: str = "/"):
    db = store.connect()
    with db:
        db.execute("insert or ignore into my_wishlist values (?,?,?,?,?,?)",
                   (key, artist, title, cover or None, url or None, datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return RedirectResponse(_safe_back(back), status_code=303)


@app.post("/add")
async def add(request: Request):
    """hand-typed «artist — album» lines → my_wishlist (form posted urlencoded; parsed by hand, no multipart dependency)"""
    from urllib.parse import parse_qs
    typed = parse_qs((await request.body()).decode()).get("lines", [""])[0]
    db = store.connect()
    dz, fm, seeds = deezer.Deezer(db), lastfm.LastFM(db), sources.Seeds(db)
    ok, bad = [], []
    for line in filter(str.strip, typed.splitlines()):
        parsed = text.parse_line(line)
        if not parsed:
            bad.append(line.strip())
            continue
        a = candidates.resolve_album(dz, fm, *parsed)
        k = sources.norm(a["artist"])
        key = text.album_key(seeds.alias.get(k, k), a["title"])
        with db:
            db.execute("insert or ignore into my_wishlist values (?,?,?,?,?,?)",
                       (key, a["artist"], a["title"], a["cover"], a["url"], datetime.now(timezone.utc).isoformat(timespec="seconds")))
        ok.append(f"{a['artist']} — {a['title']}" + (f" ({a['found']})" if a["found"] else " (не нашла, добавлено как написано)"))
    note = (f"добавлено {len(ok)}: " + "; ".join(ok) if ok else "") + (f" · не поняла строки (нужно «артист — альбом»): {'; '.join(bad)}" if bad else "")
    return RedirectResponse("/wishlist?" + urlencode({"added": note}), status_code=303)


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
        state["log"] = "обновлено"
    except BaseException as e:  # SystemExit from sync carries a user-facing message
        state["log"] = f"ошибка: {e}"
        traceback.print_exc()
    finally:
        state["busy"] = False
        sync_lock.release()


def _rymrecs_job(recs: list[dict]):
    try:
        db = store.connect()
        dz, fm, seeds = deezer.Deezer(db), lastfm.LastFM(db), sources.Seeds(db)
        rows = dict(candidates.resolve_rym_rec(dz, fm, seeds, r) for r in recs)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with db:
            db.execute("delete from rym_recs")  # the latest paste replaces the previous one
            db.executemany("insert into rym_recs values (?,?,?)", [(k, json.dumps(v, ensure_ascii=False), now) for k, v in rows.items()])
        candidates.save_pool(db, candidates.build_pool(db))
        state["log"] = f"рекомендации rym загружены: {len(rows)}"
    except BaseException as e:
        state["log"] = f"ошибка: {e}"
        traceback.print_exc()
    finally:
        state["busy"] = False
        sync_lock.release()


@app.post("/rymrecs")
async def rymrecs(request: Request):
    """pasted text of the rym recommendations page → resolve on deezer + rebuild the pool in the background"""
    from urllib.parse import parse_qs
    from recommender import rym
    recs = rym.parse_recs_text(parse_qs((await request.body()).decode()).get("text", [""])[0])
    if not recs:
        state["log"] = "не нашла альбомов в тексте — нужно скопировать страницу рекомендаций rym целиком"
    elif sync_lock.acquire(blocking=False):
        state["busy"], state["log"] = True, f"загружаю {len(recs)} рекомендаций rym…"
        threading.Thread(target=_rymrecs_job, args=(recs,), daemon=True).start()
    return RedirectResponse("/", status_code=303)


@app.post("/sync")
def run_sync():
    if sync_lock.acquire(blocking=False):
        state["busy"] = True
        threading.Thread(target=_sync_job, daemon=True).start()
    return RedirectResponse("/", status_code=303)

