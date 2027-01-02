// What is wrong with a page as it is drawn, one line each: words cut, over one another or outside the window, too faint,
// a text not filled in, a button without a name.
function audit(document, window) {
  const out = [];
  const vis = (e) => { const s = window.getComputedStyle(e), r = e.getBoundingClientRect(); return s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0 && r.width > 1 && r.height > 1 && !e.closest('.sr') && s.clip !== 'rect(0px, 0px, 0px, 0px)'; };
  const name = (e) => (e.tagName.toLowerCase() + (e.className && e.className.baseVal === undefined ? '.' + String(e.className).trim().split(/\s+/).join('.') : '') + ' "' + (e.innerText || e.value || '').trim().slice(0, 50).replace(/\n/g, '/') + '"');
  const W = document.documentElement.clientWidth;
  if (document.documentElement.scrollWidth > W) out.push('page wider than the window: ' + document.documentElement.scrollWidth + ' > ' + W);
  const lum = (c) => { const f = c.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]; };
  const rgb = (s) => { const m = s.match(/[\d.]+/g)?.map(Number) ?? [0, 0, 0, 0]; return m.length < 4 ? [...m, 1] : m; };
  const over = (a, b) => [0, 1, 2].map((i) => a[i] * a[3] + b[i] * (1 - a[3]));
  const bg = (e) => { const st = []; for (let x = e; x; x = x.parentElement) { const c = rgb(window.getComputedStyle(x).backgroundColor); if (c[3] > 0) { st.push(c); if (c[3] === 1) break; } } let base = [255, 255, 255]; for (const c of st.reverse()) base = over(c, base); return base; };
  const seen = new Set();
  for (const e of document.querySelectorAll('body *')) {
    if (!vis(e)) continue;
    const s = window.getComputedStyle(e), r = e.getBoundingClientRect();
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    const field = ['INPUT', 'SELECT'].includes(e.tagName);
    if (own || field) {
      if (r.right > W + 1 || r.left < -1) { let p = e.parentElement, scr = false; while (p) { const o = window.getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') scr = true; p = p.parentElement; } if (!scr) out.push('outside the window: ' + name(e)); }
      if (['hidden', 'clip'].includes(s.overflowX) && e.scrollWidth > e.clientWidth + 1) out.push('cut: ' + name(e) + ' ' + e.scrollWidth + '>' + e.clientWidth);
      const text = [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join('');
      if (/^[a-z]+(\.[a-zA-Z_]+)+$/.test(text.trim()) && !/\.(gpu|cpu|card|commands|com|md|toml|txt|py)$/.test(text.trim())) out.push('raw key? ' + text.trim());
      if (/\{\{|undefined|NaN|\[object/.test(text)) out.push('unfilled: ' + text.trim().slice(0, 80));
      const c = over(rgb(s.color), bg(e)), L1 = lum(c), L2 = lum(bg(e)), k = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
      const px = parseFloat(s.fontSize), big = px >= 24 || (px >= 18.66 && +s.fontWeight >= 700);
      let op = 1; for (let x = e; x; x = x.parentElement) op *= +window.getComputedStyle(x).opacity;
      const off = e.disabled || e.closest('[disabled], :disabled');
      if (k < (big ? 3 : 4.5) && !off) { const key = 'contrast ' + k.toFixed(2) + ' ' + s.color + ' ' + name(e).split(' "')[0]; if (!seen.has(key)) { seen.add(key); out.push(key + ' ' + name(e).split(' "')[1]); } }
      if (op < 1 && !off) { const key = 'faded ' + op.toFixed(2) + ' ' + name(e); if (!seen.has(key)) { seen.add(key); out.push(key); } }
      if (px < 12) out.push('small type ' + px + ' ' + name(e));
    }
    if (field && e.tagName === 'SELECT') { const cl = e.cloneNode(true); cl.style.maxWidth = 'none'; cl.style.width = 'auto'; cl.style.minWidth = '0'; cl.style.position = 'absolute'; cl.innerHTML = ''; const o = e.options[e.selectedIndex]; if (o) { cl.append(new Option(o.text)); e.parentNode.append(cl); const w = cl.getBoundingClientRect().width; cl.remove(); if (w > r.width + 1) out.push('select cut: ' + o.text + ' ' + Math.round(w) + '>' + Math.round(r.width)); } }
    if ((e.tagName === 'BUTTON' || e.tagName === 'A' || field || e.getAttribute('role') === 'button') && !(e.innerText || '').trim() && !e.getAttribute('aria-label') && !e.getAttribute('aria-labelledby') && !e.closest('label') && !(e.id && document.querySelector('label[for="' + e.id + '"]')) && !e.placeholder) out.push('no name: ' + e.outerHTML.slice(0, 90));
  }
  // buttons whose words break onto two lines
  for (const b of document.querySelectorAll('button, .button')) { if (!vis(b) || !(b.innerText || '').trim()) continue; const rg = document.createRange(); rg.selectNodeContents(b); const tops = new Set([...rg.getClientRects()].filter((x) => x.width > 2 && x.height > 8).map((x) => Math.round(x.top / 12))); if (tops.size > 1 && b.getBoundingClientRect().height > 56) out.push('button on two lines: ' + name(b)); }
  // words over words
  const texts = [...document.querySelectorAll('body *')].filter((e) => vis(e) && [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())).map((e) => { const rg = document.createRange(); rg.selectNodeContents(e); return [e, rg.getBoundingClientRect()]; });
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) { const [a, x] = texts[i], [b, y] = texts[j]; if (a.contains(b) || b.contains(a)) continue; const w = Math.min(x.right, y.right) - Math.max(x.left, y.left), h = Math.min(x.bottom, y.bottom) - Math.max(x.top, y.top); if (w > 3 && h > 5) { if (a.closest('option') || b.closest('option') || a.closest('select') || b.closest('select')) continue; out.push('overlap: ' + name(a) + ' × ' + name(b)); } }
  return out;
}
