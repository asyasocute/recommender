// remember the knobs, and toggle «хочу» / «прослушано» / «не хочу» / «любимое» in place instead of reloading (forms still work without js)
try {
  if (location.pathname === '/') localStorage.setItem('recs', location.search);
  const t = document.getElementById('recs-tab'), q = localStorage.getItem('recs');
  if (t && q) t.href = '/' + q;
} catch (e) {}
document.addEventListener('submit', async e => {
  const f = e.target, a = new URL(f.action);
  if (!['/want', '/unwant', '/skip', '/unskip', '/heard', '/unheard', '/notheard', '/relisten', '/rated', '/fav', '/unfav'].includes(a.pathname)) return;
  e.preventDefault();
  const r = await fetch(a, {method: 'POST', redirect: 'manual'});
  if (r.type !== 'opaqueredirect' && !r.ok) return f.submit();
  if (['/skip', '/unskip', '/heard', '/unheard', '/notheard', '/relisten', '/rated'].includes(a.pathname)) return f.closest('tr').remove();
  const b = f.querySelector('button'), q = a.searchParams;
  // «любимое» toggles both ways in place (the form keeps its query, only the path flips)
  if (a.pathname === '/fav' || a.pathname === '/unfav') {
    const on = a.pathname === '/fav';
    f.action = (on ? '/unfav' : '/fav') + a.search; b.textContent = on ? '✓ любимое' : 'в любимое';
    return;
  }
  if (a.pathname === '/want') { f.dataset.want = a.search; f.action = '/unwant?key=' + encodeURIComponent(q.get('key')); b.textContent = '✓ в списке'; }
  else if (f.dataset.want) { f.action = '/want' + f.dataset.want; b.textContent = 'хочу послушать'; }
  else f.closest('tr').remove();
});

// knobs apply as soon as they change (no «показать» button)
const knobs = document.querySelector('form.knobs');
if (knobs) knobs.addEventListener('change', () => knobs.submit());
// search box on «хочу послушать»: results from /find as you type
const find = document.getElementById('find'), found = document.getElementById('found');
let timer;
if (find) find.addEventListener('input', () => {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const r = await fetch((find.dataset.src || '/find') + '?q=' + encodeURIComponent(find.value));
    found.innerHTML = await r.text();
  }, 300);
});
