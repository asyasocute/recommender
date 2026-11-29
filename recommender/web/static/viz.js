// «карта» tab: draws the data recommender/viz.py built. plain svg / canvas, no libraries
const root = document.getElementById('viz'), tipEl = document.getElementById('tip');
const D = JSON.parse(document.getElementById('viz-data').textContent);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const W = () => root.clientWidth;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const NS = 'http://www.w3.org/2000/svg';
const svg = (w, h) => { const s = document.createElementNS(NS, 'svg'); s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.style.height = h + 'px'; return s; };
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; };

function tip(e, html) {
  if (!html) { tipEl.style.display = 'none'; return; }
  tipEl.innerHTML = html; tipEl.style.display = 'block';
  const x = e.clientX + 14, y = e.clientY + 14, r = tipEl.getBoundingClientRect();
  tipEl.style.left = Math.min(x, innerWidth - r.width - 8) + 'px';
  tipEl.style.top = Math.min(y, innerHeight - r.height - 8) + 'px';
}
const albumTip = p => `${p.c ? `<img src="${esc(p.c)}" onerror="this.remove()">` : ''}<b>${esc(p.t)}</b><span class="m">${esc(p.a)}</span>` +
  `<span class="m">${p.rec ? 'сейчас в рекомендациях' : 'твоя оценка ' + p.r}</span><span class="m">${esc((p.tags || []).join(', '))}</span>`;

// rating colour: red below my mean, gray at it, blue above (diverging)
function hex(h) { const n = parseInt(h.slice(1), 16); return [n >> 16, n >> 8 & 255, n & 255]; }
function mix(a, b, t) { const A = hex(a), B = hex(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',')})`; }
function ratingColor(r, mean) {
  if (r == null) return css('--mid');
  return r >= mean ? mix(css('--mid'), css('--pos'), Math.min((r - mean) / (5 - mean), 1)) : mix(css('--mid'), css('--neg'), Math.min((mean - r) / (mean - 0.5), 1));
}
const legend = items => { const d = document.createElement('div'); d.className = 'legend'; d.innerHTML = items.join(''); root.appendChild(d); return d; };
const ratingLegend = mean => `<span>оценка 0.5<span class="ramp"></span>5 <span class="m">(серый = твоя средняя ${mean})</span></span>`;
function toggle(label, on, fn) {
  const l = document.createElement('label'); l.innerHTML = `<input type="checkbox" ${on ? 'checked' : ''}> ${label}`;
  l.querySelector('input').addEventListener('change', e => fn(e.target.checked)); return l;
}
function nearest(e, box, pts, maxd = 14) {
  const r = box.getBoundingClientRect(), sx = r.width / (box.viewBox ? box.viewBox.baseVal.width : box.width) , mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = maxd * maxd;
  for (const p of pts) { const dx = p.sx * sx - mx, dy = p.sy * sx - my, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = p; } }
  return best;
}

// ---- taste map, shared by 2d and 3d: colour = taste island (my 7 best-rated islands get a hue, the rest gray), size = my rating ----
const byLove = () => [...D.islands].sort((a, b) => b.avg - a.avg);
function islandStyle() {
  const big = byLove(), hue = {};
  big.forEach((isl, i) => { hue[isl.m] = i < 7 ? css('--s' + (i + 1)) : css('--s8'); });
  return {hue, color: (p, byRating) => byRating ? ratingColor(p.r, D.mean) : (hue[p.m] ?? css('--s8')),
          radius: p => p.rec ? 5 : 2.5 + 4.5 * Math.max(0, (p.r - 0.5) / 4.5)};
}
function mapLegend(extra) {
  const st = islandStyle(), big = byLove();
  const lg = legend([...big.slice(0, 7).map(i => `<span title="средняя оценка ${i.avg}, ${i.n} альбомов"><i style="background:${st.hue[i.m]}"></i>${esc(i.label)}</span>`),
                     big.length > 7 ? `<span title="острова с оценками пониже"><i style="background:${css('--s8')}"></i>остальное</span>` : '',
                     '<span>размер — твоя оценка</span>', '<span><i class="ring"></i>текущие рекомендации</span>', ...(extra || [])]);
  return lg;
}

function hull(pts) {  // convex hull (monotone chain) of [x, y] pairs
  pts = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), lo = [], up = [];
  for (const p of pts) { while (lo.length > 1 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of pts.reverse()) { while (up.length > 1 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function map() {
  const pts = D.points, w = W(), h = Math.round(w * 0.75), pad = 22, st = islandStyle();
  let showRecs = true, byRating = false, hot = null;
  const lg = mapLegend();
  lg.append(toggle('рекомендации', true, v => { showRecs = v; draw(); }), toggle('цвет по оценке', false, v => { byRating = v; draw(); }));
  const s = svg(w, h); root.appendChild(s);
  for (const p of pts) { p.sx = pad + p.xy[0] * (w - 2 * pad); p.sy = pad + p.xy[1] * (h - 2 * pad); }
  // island shapes: hull of the core of each island (points within 1.6× the median distance to its centre)
  const shapes = D.islands.map(isl => {
    const own = pts.filter(p => p.m === isl.m && !p.rec);
    const cx = own.reduce((a, p) => a + p.sx, 0) / own.length, cy = own.reduce((a, p) => a + p.sy, 0) / own.length;
    const d = own.map(p => Math.hypot(p.sx - cx, p.sy - cy)), med = [...d].sort((a, b) => a - b)[Math.floor(d.length / 2)];
    const core = own.filter((p, i) => d[i] <= 1.6 * med).map(p => [p.sx, p.sy]);
    return {isl, cx, cy, hull: core.length >= 3 ? hull(core) : null};
  });
  function draw() {
    s.replaceChildren();
    const focus = hot ? hot.m : null;
    for (const sh of shapes) if (sh.hull) {
      const on = focus === sh.isl.m;
      el('path', {d: 'M' + sh.hull.map(q => q.join(',')).join('L') + 'Z', fill: st.hue[sh.isl.m], 'fill-opacity': on ? 0.16 : 0.07,
                  stroke: st.hue[sh.isl.m], 'stroke-opacity': on ? 0.5 : 0.2, 'stroke-width': 18, 'stroke-linejoin': 'round'}, s);
    }
    for (const p of pts) {
      if (p.rec && !showRecs) continue;
      const dim = focus != null && p.m !== focus ? 0.25 : 1, r = st.radius(p) + (p === hot ? 2 : 0);
      if (p.rec) el('circle', {cx: p.sx, cy: p.sy, r, fill: 'none', stroke: css('--fg'), 'stroke-width': 1.5, opacity: dim}, s);
      else el('circle', {cx: p.sx, cy: p.sy, r, fill: st.color(p, byRating), stroke: css('--bg'), 'stroke-width': 1, opacity: dim}, s);
    }
    const placed = [];
    for (const sh of [...shapes].sort((a, b) => b.isl.n - a.isl.n)) {
      let y = sh.cy;
      while (placed.some(([px, py]) => Math.abs(px - sh.cx) < 120 && Math.abs(py - y) < 15)) y += 15;
      placed.push([sh.cx, y]);
      const t = el('text', {x: sh.cx, y, 'text-anchor': 'middle', 'font-weight': 600, 'paint-order': 'stroke', stroke: css('--bg'), 'stroke-width': 4,
                            opacity: focus != null && focus !== sh.isl.m ? 0.35 : 1}, s);
      t.textContent = sh.isl.label;
    }
  }
  draw();
  s.addEventListener('mousemove', e => {
    const p = nearest(e, s, pts.filter(p => showRecs || !p.rec));
    if (p !== hot) { hot = p; draw(); }
    const isl = p && D.islands.find(i => i.m === p.m);
    tip(e, p && albumTip(p) + (isl ? `<span class="m">остров «${esc(isl.label)}»: ${isl.n} альбомов, средняя ${isl.avg}</span>` : ''));
  });
  s.addEventListener('mouseleave', e => { hot = null; draw(); tip(e); });
}

// ---- 3d: drag to rotate, wheel to zoom; far points fade so depth reads ----
function cloud() {
  const pts = D.points, w = W(), h = Math.round(w * 0.75), dpr = devicePixelRatio || 1, st = islandStyle();
  let showRecs = true, byRating = false, ax = -0.35, ay = 0.6, zoom = 1, drag = null, hot = null, idle = true;
  const lg = mapLegend(['<span>тяни мышкой — вращать, колесо — масштаб</span>']);
  lg.append(toggle('рекомендации', true, v => showRecs = v), toggle('цвет по оценке', false, v => byRating = v));
  const c = document.createElement('canvas'); c.width = w * dpr; c.height = h * dpr; c.style.height = h + 'px'; c.style.cursor = 'grab'; root.appendChild(c);
  const g = c.getContext('2d'); g.scale(dpr, dpr);
  const fg = css('--fg'), bg = css('--bg');
  function project(v) {
    let [x, y, z] = [v[0] - 0.5, v[1] - 0.5, v[2] - 0.5];
    [x, z] = [x * Math.cos(ay) + z * Math.sin(ay), -x * Math.sin(ay) + z * Math.cos(ay)];
    [y, z] = [y * Math.cos(ax) - z * Math.sin(ax), y * Math.sin(ax) + z * Math.cos(ax)];
    const f = 2.2 / (2.2 + z), k = Math.min(w, h) * 0.95 * zoom;
    return [w / 2 + x * f * k, h / 2 + y * f * k, z, f];
  }
  function frame() {
    if (idle && !drag) ay += 0.002;
    g.clearRect(0, 0, w, h);
    const order = pts.map((p, i) => { const [sx, sy, z, f] = project(p.xyz); p.sx = sx; p.sy = sy; return [z, i, f]; }).sort((a, b) => b[0] - a[0]);
    const focus = hot ? hot.m : null;
    for (const [z, i, f] of order) {
      const p = pts[i];
      if (p.rec && !showRecs) continue;
      g.globalAlpha = (0.35 + 0.65 * Math.min(1, Math.max(0, 0.5 - z))) * (focus != null && p.m !== focus ? 0.25 : 1);  // near = solid, far = faint
      g.beginPath(); g.arc(p.sx, p.sy, (st.radius(p) + (p === hot ? 2.5 : 0)) * f, 0, 7);
      if (p.rec) { g.strokeStyle = fg; g.lineWidth = 1.5; g.stroke(); }
      else { g.fillStyle = st.color(p, byRating); g.fill(); }
    }
    g.globalAlpha = 1;
    g.font = '600 11px -apple-system, system-ui, sans-serif'; g.textAlign = 'center'; g.lineWidth = 4; g.strokeStyle = bg;
    for (const isl of D.islands) {
      const [x, y] = project(isl.xyz);
      g.globalAlpha = focus != null && focus !== isl.m ? 0.3 : 1; g.fillStyle = st.hue[isl.m];
      g.strokeText(isl.label, x, y); g.fillText(isl.label, x, y);
    }
    g.globalAlpha = 1;
    requestAnimationFrame(frame);
  }
  c.addEventListener('mousedown', e => { drag = [e.clientX, e.clientY]; c.style.cursor = 'grabbing'; });
  addEventListener('mouseup', () => { drag = null; c.style.cursor = 'grab'; });
  c.addEventListener('mousemove', e => {
    if (drag) { ay += (e.clientX - drag[0]) * 0.008; ax += (e.clientY - drag[1]) * 0.008; drag = [e.clientX, e.clientY]; tip(e); return; }
    const r = c.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 144;
    for (const p of pts) { if (p.rec && !showRecs) continue; const d = (p.sx - mx) ** 2 + (p.sy - my) ** 2; if (d < bd) { bd = d; best = p; } }
    hot = best; idle = !best; tip(e, best && albumTip(best));
  });
  c.addEventListener('mouseleave', e => { hot = null; idle = true; tip(e); });
  c.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.min(4, Math.max(0.4, zoom * Math.exp(-e.deltaY * 0.001))); }, {passive: false});
  frame();
}

// ---- artist graph: force layout computed once, then drawn ----
function graph() {
  const nodes = D.nodes, w = W(), h = Math.round(w * 0.8);
  const mean = D.mean;
  legend([ratingLegend(mean), '<span><i class="ring"></i>новые артисты из рекомендаций</span>', '<span>размер — сколько прослушиваний</span>']);
  const idx = Object.fromEntries(nodes.map((n, i) => [n.id, i])), E = D.edges.map(([a, b]) => [idx[a], idx[b]]).filter(([a, b]) => a != null && b != null);
  const maxPlays = Math.max(1, ...nodes.map(n => n.plays));
  let seed = 1; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  nodes.forEach(n => { n.x = w / 2 + (rnd() - 0.5) * w * 0.6; n.y = h / 2 + (rnd() - 0.5) * h * 0.6; n.rad = n.rec ? 5 : 4 + 12 * Math.sqrt(n.plays / maxPlays); });
  const nb = nodes.map(() => new Set()); E.forEach(([a, b]) => { nb[a].add(b); nb[b].add(a); });
  // fruchterman–reingold: repulsion k²/d, attraction d²/k, step capped by a cooling temperature, weak pull to the centre
  const k = 0.55 * Math.sqrt(w * h / nodes.length);
  for (let it = 0, T = w / 8; it < 400; it++, T *= 0.985) {
    const fx = nodes.map(() => 0), fy = nodes.map(() => 0);
    for (let i = 0; i < nodes.length; i++) for (let j = i + 1; j < nodes.length; j++) {
      const dx = nodes[i].x - nodes[j].x, dy = nodes[i].y - nodes[j].y, d = Math.hypot(dx, dy) + 0.01;
      if (d > 3 * k) continue;  // only neighbours push: unlimited repulsion flings small clusters onto the walls
      const f = k * k / d / d;
      fx[i] += dx * f; fy[i] += dy * f; fx[j] -= dx * f; fy[j] -= dy * f;
    }
    for (const [a, b] of E) {
      const dx = nodes[b].x - nodes[a].x, dy = nodes[b].y - nodes[a].y, d = Math.hypot(dx, dy) + 0.01, f = d / k;
      fx[a] += dx * f; fy[a] += dy * f; fx[b] -= dx * f; fy[b] -= dy * f;
    }
    nodes.forEach((n, i) => {
      fx[i] += (w / 2 - n.x) * 0.06; fy[i] += (h / 2 - n.y) * 0.06;
      const m = Math.hypot(fx[i], fy[i]) + 0.01, step = Math.min(m, T);
      n.x = Math.min(w - 20, Math.max(20, n.x + fx[i] / m * step)); n.y = Math.min(h - 14, Math.max(24, n.y + fy[i] / m * step));
    });
  }
  const s = svg(w, h); root.appendChild(s);
  const labelled = new Set([...nodes].sort((a, b) => b.plays - a.plays).slice(0, 25).map(n => n.id));
  let hot = null;
  function draw() {
    s.replaceChildren();
    const near = hot == null ? null : nb[hot];
    for (const [a, b] of E) {
      const on = hot != null && (a === hot || b === hot);
      el('line', {x1: nodes[a].x, y1: nodes[a].y, x2: nodes[b].x, y2: nodes[b].y, stroke: on ? css('--fg') : css('--muted'),
                  'stroke-opacity': on ? 0.9 : hot == null ? 0.25 : 0.08, 'stroke-width': on ? 1.5 : 1}, s);
    }
    nodes.forEach((n, i) => {
      const dim = near && i !== hot && !near.has(i) ? 0.25 : 1;
      if (n.rec) el('circle', {cx: n.x, cy: n.y, r: n.rad, fill: css('--bg'), stroke: css('--fg'), 'stroke-width': 1.5, opacity: dim}, s);
      else el('circle', {cx: n.x, cy: n.y, r: n.rad, fill: ratingColor(n.rating, mean), stroke: css('--bg'), 'stroke-width': 2, opacity: dim}, s);
    });
    const placed = [];  // biggest first; a label that would overlap one already drawn is skipped (hover still shows it)
    [...nodes.keys()].sort((a, b) => (b === hot) - (a === hot) || nodes[b].plays - nodes[a].plays).forEach(i => {
      const n = nodes[i], focus = i === hot || (near && near.has(i));
      if (!(labelled.has(n.id) || focus)) return;
      const lx = n.x, ly = n.y - n.rad - 3, half = n.name.length * 3.2;
      if (!focus && placed.some(([x, y, hw]) => Math.abs(x - lx) < hw + half && Math.abs(y - ly) < 12)) return;
      placed.push([lx, ly, half]);
      const t = el('text', {x: n.x, y: n.y - n.rad - 3, 'text-anchor': 'middle', 'paint-order': 'stroke', stroke: css('--bg'), 'stroke-width': 3,
                            'font-weight': i === hot ? 600 : 400}, s);
      t.textContent = n.name;
    });
  }
  draw();
  nodes.forEach(n => { n.sx = n.x; n.sy = n.y; });
  s.addEventListener('mousemove', e => {
    const n = nearest(e, s, nodes, 18), i = n ? nodes.indexOf(n) : null;
    if (i !== hot) { hot = i; draw(); }
    tip(e, n && `<b>${esc(n.name)}</b><span class="m">${n.rec ? 'новый: ' + esc(n.album) : `скробблов ${n.plays}` + (n.rating != null ? ` · средняя оценка ${n.rating}` : '')}</span>` +
               `<span class="m">связей: ${nb[i].size}</span>`);
  });
  s.addEventListener('mouseleave', e => { hot = null; draw(); tip(e); });
}

// ---- listening over time: calendar + monthly bars by tag ----
function time() {
  const days = D.days, keys = Object.keys(days), w = W();
  if (!keys.length) { root.textContent = 'скробблов нет'; return; }
  const first = new Date(keys[0] + 'T00:00:00Z'), last = new Date(keys[keys.length - 1] + 'T00:00:00Z');
  first.setUTCDate(first.getUTCDate() - (first.getUTCDay() + 6) % 7);  // weeks start on monday
  const weeks = Math.ceil((last - first) / 864e5 / 7) + 1, step = Math.floor((w - 30) / weeks), cell = step - 2, h = 7 * step + 22;
  const vals = Object.values(days).sort((a, b) => a - b), q = f => vals[Math.floor(f * (vals.length - 1))];
  const cuts = [q(0.25), q(0.5), q(0.75), q(0.93)], heat = ['--h1', '--h2', '--h3', '--h4', '--h5'].map(css);
  const h2 = document.createElement('h2'); h2.textContent = 'скробблы по дням'; root.appendChild(h2);
  legend([`<span>меньше</span>${heat.map(c => `<i style="background:${c}"></i>`).join('')}<span>больше</span>`, `<span>всего ${vals.reduce((a, b) => a + b, 0)} за ${vals.length} дней</span>`]);
  const s = svg(w, h); root.appendChild(s);
  const cells = []; let lastLabel = -99;
  for (let d = new Date(first), i = 0; d <= last; d.setUTCDate(d.getUTCDate() + 1), i++) {
    const k = d.toISOString().slice(0, 10), n = days[k] || 0, x = 30 + Math.floor(i / 7) * step, y = 16 + (i % 7) * step;
    if (d.getUTCDate() === 1 && x - lastLabel > 34) {  // january shows the year instead of the month
      lastLabel = x; const t = el('text', {x, y: 10, class: 'muted'}, s);
      t.textContent = d.getUTCMonth() === 0 ? d.getUTCFullYear() : d.toLocaleDateString('ru', {month: 'short', timeZone: 'UTC'}).replace('.', '');
    }
    el('rect', {x, y, width: cell, height: cell, rx: 2, fill: n ? heat[cuts.filter(c => n > c).length] : css('--line')}, s);
    cells.push({sx: x + cell / 2, sy: y + cell / 2, k, n});
  }
  ['пн', 'ср', 'пт'].forEach((t, i) => { const e = el('text', {x: 0, y: 16 + i * 2 * step + cell, class: 'muted'}, s); e.textContent = t; });
  s.addEventListener('mousemove', e => { const c = nearest(e, s, cells, step); tip(e, c && `<b>${c.k}</b><span class="m">${c.n} скробблов</span>`); });
  s.addEventListener('mouseleave', e => tip(e));

  // stacked bars per month, one colour per tag in fixed order, «другое» last in gray
  const tags = D.tags, months = D.months, colors = tags.map((_, i) => css('--s' + (i === tags.length - 1 ? 8 : i + 1)));
  const h3 = document.createElement('h2'); h3.textContent = 'жанры по месяцам (главный тег артиста)'; root.appendChild(h3);
  legend(tags.map((t, i) => `<span><i style="background:${colors[i]}"></i>${esc(t)}</span>`));
  const bh = 260, b = svg(w, bh + 24); root.appendChild(b);
  const max = Math.max(...months.map(m => tags.reduce((a, t) => a + (m[t] || 0), 0)));
  const bw = (w - 40) / months.length, nice = 10 ** Math.floor(Math.log10(max)), stepY = max / nice > 5 ? nice * 2 : nice;
  for (let v = 0; v <= max; v += stepY) {
    const y = bh - v / max * (bh - 10);
    el('line', {x1: 36, x2: w, y1: y, y2: y, stroke: css('--line')}, b);
    const t = el('text', {x: 32, y: y + 4, 'text-anchor': 'end', class: 'muted'}, b); t.textContent = v;
  }
  const segs = [];
  months.forEach((m, i) => {
    let y = bh; const x = 40 + i * bw + 2, total = tags.reduce((a, t) => a + (m[t] || 0), 0);
    tags.forEach((t, j) => {
      const n = m[t] || 0; if (!n) return;
      const hh = n / max * (bh - 10);
      el('rect', {x, y: y - hh, width: Math.max(1, bw - 4), height: Math.max(0, hh - 2), fill: colors[j]}, b);  // 2px surface gap between segments
      segs.push({x, y: y - hh, w: bw - 4, h: hh, html: `<b>${m.m}</b><span class="m">${esc(t)}: ${n} (${Math.round(n / total * 100)}%)</span><span class="m">всего ${total}</span>`});
      y -= hh;
    });
    if (i % Math.ceil(months.length / 12) === 0) { const t = el('text', {x: x + bw / 2 - 2, y: bh + 16, 'text-anchor': 'middle', class: 'muted'}, b); t.textContent = m.m.slice(2).replace('-', '.'); }
  });
  b.addEventListener('mousemove', e => {
    const r = b.getBoundingClientRect(), k = r.width / w, mx = (e.clientX - r.left) / k, my = (e.clientY - r.top) / k;
    const sg = segs.find(s => mx >= s.x - 2 && mx <= s.x + s.w + 2 && my >= s.y && my <= s.y + s.h);
    tip(e, sg && sg.html);
  });
  b.addEventListener('mouseleave', e => tip(e));
  discovery(root, D.discovery, D.fresh_inflated_until);
}

// one small single-series line chart (no legend: the title names it), hover = crosshair + value
function lineChart(parent, title, note, pts, fmt, w) {
  const box = document.createElement('div'); box.style.flex = '1 1 360px'; box.style.minWidth = '0';
  box.innerHTML = `<h2>${esc(title)}</h2><div class="m">${esc(note)}</div>`; parent.appendChild(box);
  const h = 170, padL = 34, padB = 20, s = svg(w, h + padB); box.appendChild(s);
  const max = Math.max(...pts.map(p => p.v)) * 1.1, x = i => padL + i * (w - padL - 8) / Math.max(1, pts.length - 1), y = v => h - v / max * (h - 8);
  for (const f of [0, 0.5, 1]) {
    const v = max * f, t = el('text', {x: padL - 4, y: y(v) + 4, 'text-anchor': 'end', class: 'muted'}, s); t.textContent = fmt(v);
    el('line', {x1: padL, x2: w, y1: y(v), y2: y(v), stroke: css('--line')}, s);
  }
  el('path', {d: pts.map((p, i) => `${i ? 'L' : 'M'}${x(i)},${y(p.v)}`).join(''), fill: 'none', stroke: css('--s1'), 'stroke-width': 2, 'stroke-linejoin': 'round'}, s);
  pts.forEach((p, i) => { if (i % Math.ceil(pts.length / 6) === 0) { const t = el('text', {x: x(i), y: h + 15, 'text-anchor': 'middle', class: 'muted'}, s); t.textContent = p.m.slice(2).replace('-', '.'); } });
  const cross = el('line', {y1: 0, y2: h, stroke: css('--muted'), visibility: 'hidden'}, s), dot = el('circle', {r: 4, fill: css('--s1'), stroke: css('--bg'), 'stroke-width': 2, visibility: 'hidden'}, s);
  s.addEventListener('mousemove', e => {
    const r = s.getBoundingClientRect(), mx = (e.clientX - r.left) * w / r.width;
    const i = Math.max(0, Math.min(pts.length - 1, Math.round((mx - padL) / ((w - padL - 8) / Math.max(1, pts.length - 1)))));
    for (const [n, v] of [[cross, {x1: x(i), x2: x(i)}], [dot, {cx: x(i), cy: y(pts[i].v)}]]) { for (const k in v) n.setAttribute(k, v[k]); n.setAttribute('visibility', 'visible'); }
    tip(e, `<b>${pts[i].m}</b><span class="m">${fmt(pts[i].v)} · ${pts[i].plays} прослушиваний</span>`);
  });
  s.addEventListener('mouseleave', e => { cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); tip(e); });
}

function discovery(parent, rows, until) {
  if (!rows || !rows.length) return;
  const row = document.createElement('div'); row.style.cssText = 'display:flex;gap:24px;flex-wrap:wrap'; parent.appendChild(row);
  const w = Math.max(320, Math.floor((W() - 24) / 2));
  lineChart(row, 'ширина', 'разных артистов на 500 прослушиваний месяца (не зависит от объёма прослушиваний)',
            rows.map(r => ({m: r.m, v: r.breadth, plays: r.plays})), v => Math.round(v), w);
  lineChart(row, 'свежесть', `доля прослушиваний у артистов, впервые услышанных за 90 дней${until ? ` (до ${until} завышена: первый год истории)` : ''}`,
            rows.map(r => ({m: r.m, v: r.fresh, plays: r.plays})), v => Math.round(v * 100) + '%', w);
}

// ---- rating stats ----
function stats() {
  const w = W(), h = 200, hist = D.hist, max = Math.max(...hist.map(x => x[1]));
  const h2 = document.createElement('h2'); h2.textContent = `распределение оценок (${D.n} альбомов, средняя ${D.mean})`; root.appendChild(h2);
  const s = svg(w, h + 24); root.appendChild(s);
  const all = []; for (let r = 0.5; r <= 5; r += 0.5) all.push(r);
  const bw = (w - 20) / all.length, bars = [];
  all.forEach((r, i) => {
    const n = (hist.find(x => x[0] === r) || [r, 0])[1], bh = n / max * (h - 16), x = 10 + i * bw + 2;
    el('path', {d: `M${x},${h} v${-Math.max(0, bh - 4)} q0,-4 4,-4 h${bw - 12} q4,0 4,4 v${Math.max(0, bh - 4)} z`, fill: ratingColor(r, D.mean)}, s);
    const t = el('text', {x: x + bw / 2 - 2, y: h + 16, 'text-anchor': 'middle', class: 'muted'}, s); t.textContent = r;
    const c = el('text', {x: x + bw / 2 - 2, y: h - bh - 4, 'text-anchor': 'middle'}, s); c.textContent = n || '';
    bars.push({x, w: bw - 4, html: `<b>${r}</b><span class="m">${n} альбомов</span>`});
  });
  s.addEventListener('mousemove', e => { const r = s.getBoundingClientRect(), mx = (e.clientX - r.left) * w / r.width; const b = bars.find(b => mx >= b.x && mx <= b.x + b.w); tip(e, b && b.html); });
  s.addEventListener('mouseleave', e => tip(e));

  const h3 = document.createElement('h2'); h3.textContent = 'средняя оценка по островам вкуса'; root.appendChild(h3);
  const t = document.createElement('table');
  t.innerHTML = D.islands.map(i => `<tr><td>${esc(i.label)}</td><td class="m" style="width:4em">${i.n} шт</td><td style="width:45%">` +
    `<span style="display:inline-block;height:10px;border-radius:0 2px 2px 0;width:${(i.avg / 5 * 100).toFixed(1)}%;background:${ratingColor(i.avg, D.mean)}"></span> ${i.avg}</td></tr>`).join('');
  root.appendChild(t);

  const h4 = document.createElement('h2'); h4.textContent = 'как менялись оценки'; root.appendChild(h4);
  const c = document.createElement('div');
  c.innerHTML = D.changes.length ? '<table>' + D.changes.map(x => `<tr><td>${esc(x.a)} — ${esc(x.t)}</td><td>${x.from} → <b>${x.to}</b></td><td class="m">${x.at}</td></tr>`).join('') + '</table>'
    : '<div class="m">пока ни одной: изменения появятся, когда поменяешь оценку на rym и обновишь данные</div>';
  root.appendChild(c);
}

// ---- cover wall: albums i rated 4+ by taste island ----
function covers() {
  const liked = D.points.filter(p => p.r != null && p.r >= 4).sort((a, b) => b.r - a.r);
  const groups = [...D.islands].sort((a, b) => b.avg - a.avg).map(i => [i.label, liked.filter(p => p.m === i.m)]);
  const known = new Set(D.islands.map(i => i.m)), rest = liked.filter(p => !known.has(p.m));
  if (rest.length) groups.push(['разное', rest]);
  for (const [label, ps] of groups) {
    if (!ps.length) continue;
    const h = document.createElement('h2'); h.innerHTML = `${esc(label)} <span class="m">${ps.length}</span>`; root.appendChild(h);
    const d = document.createElement('div'); d.className = 'covers';
    d.innerHTML = ps.map((p, i) => p.c ? `<img loading="lazy" src="${esc(p.c)}" data-i="${i}" onerror="this.style.visibility='hidden'">` : `<span class="no" data-i="${i}">${esc(p.t)}</span>`).join('');
    d.addEventListener('mousemove', e => { const i = e.target.dataset.i; tip(e, i != null && albumTip(ps[i])); });
    d.addEventListener('mouseleave', e => tip(e));
    root.appendChild(d);
  }
}

// ---- year in review ----
function year() {
  const ys = Object.keys(D).sort();
  if (!ys.length) { root.textContent = 'нет данных — пересобери карту'; return; }
  const want = new URLSearchParams(location.search).get('y'), y = ys.includes(want) ? want : ys[ys.length - 1], Y = D[y];
  const nav = document.createElement('div'); nav.className = 'sub';
  nav.innerHTML = ys.map(k => `<a href="/viz?v=year&y=${k}" class="${k === y ? 'on' : ''}">${k}</a>`).join(' · ') +
    (Y.partial ? ' <span class="m">· год ещё идёт</span>' : '');
  root.appendChild(nav);
  const tiles = [[Y.plays, 'прослушиваний'], [Y.artists, 'артистов'], [Y.albums, 'альбомов'], [Y.n_new, 'новых артистов'],
                 [Y.breadth ?? '—', 'ширина (на 500)'], [Y.fresh != null ? Math.round(Y.fresh * 100) + '%' : '—', 'свежесть']];
  const t = document.createElement('div'); t.className = 'tiles';
  t.innerHTML = tiles.map(([v, l]) => `<div><b>${esc(v)}</b><span class="m">${l}</span></div>`).join('');
  root.appendChild(t);
  const section = (title, note) => { const h = document.createElement('h2'); h.innerHTML = `${esc(title)}${note ? ` <span class="m">${esc(note)}</span>` : ''}`; root.appendChild(h); };
  const coverRow = (items, line) => {
    const d = document.createElement('div'); d.className = 'covers';
    d.innerHTML = items.map((p, i) => p.c ? `<img loading="lazy" src="${esc(p.c)}" data-i="${i}" onerror="this.style.visibility='hidden'">`
                                          : `<span class="no" data-i="${i}">${esc(p.t)}</span>`).join('');
    d.addEventListener('mousemove', e => { const i = e.target.dataset.i; tip(e, i != null && `<b>${esc(items[i].t)}</b><span class="m">${esc(items[i].a)}</span><span class="m">${line(items[i])}</span>`); });
    d.addEventListener('mouseleave', e => tip(e));
    root.appendChild(d);
  };
  const list = items => { const tb = document.createElement('table'); tb.innerHTML = items.map(x => `<tr><td>${x[0]}</td><td class="m" style="text-align:right">${x[1]}</td></tr>`).join(''); root.appendChild(tb); };
  section('главные альбомы', 'по прослушиваниям');
  coverRow(Y.top_albums, p => `${p.n} прослушиваний${p.rated ? '' : ' · не оценён'}`);
  if (Y.binge) { section('главный запой', 'больше всего прослушиваний за 7 дней'); coverRow([Y.binge], p => `${p.n} прослушиваний за неделю`);
    const m = document.createElement('div'); m.className = 'm'; m.textContent = `${Y.binge.t} — ${Y.binge.a}: ${Y.binge.n} за неделю`; root.appendChild(m); }
  section('главные артисты'); list(Y.top_artists.map(a => [esc(a.a), a.n]));
  section('открытия года', 'впервые в скробблах, больше всего прослушиваний'); list(Y.new_artists.map(a => [esc(a.a), a.n]));
  section('лучшие релизы года', 'вышли в этом году, по твоим оценкам');
  list(Y.best_rated.length ? Y.best_rated.map(b => [`${esc(b.t)} — ${esc(b.a)}`, b.r]) : [['пока ничего не оценено', '']]);
  section('много звучало, но не оценено', 'самое прослушиваемое без оценки на rym');
  list(Y.unrated.map(a => [`${esc(a.t)} — ${esc(a.a)}`, a.n]));
}

({map, '3d': cloud, graph, time, stats, covers, year})[root.dataset.view]();
