import { createDisc, REGION_COLORS } from './disc.js';
import { createSite, rgb, toHex, lum, blend, readable } from './site.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const identity = JSON.parse($('#identity').textContent);

// Everything the network needs, all asked for at once.
const grab = (id, as) => fetch($(id).href, { credentials: 'same-origin' }).then((r) => { if (!r.ok) throw new Error(`${r.url}: ${r.status}`); return r[as](); });
const loading = Promise.all([grab('#load-model', 'json'), grab('#load-weights', 'arrayBuffer')]);
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

// ---------------------------------------------------------------- settings

// Everything that decides what gets written, and the values that produce the
// real résumé. Changing one does nothing until Generate is pressed.
const CHOICES = [1, 2, 3, 5, 10, 25, 100, 0];      // 0 means no limit
const MEMORY = [16, 32, 64, 128, 256, 512, 0];
const percent = (v) => `${v}%`;
const KNOBS = {
  seed: { def: 66, max: 999999 },
  temp: { def: 0.7, max: 2.5, show: (v) => v ? v.toFixed(2) : 'none' },
  choices: { def: 7, max: 7, show: (v) => CHOICES[v] ? `top ${CHOICES[v]}` : 'any' },
  repeat: { def: 0, max: 6, show: (v) => v ? v.toFixed(1) : 'off' },
  age: { def: 100, max: 100, show: (v) => v === 100 ? 'finished' : v ? percent(v) : 'none' },
  noise: { def: 0, max: 15, show: (v) => v ? percent(v) : 'none' },
  firing: { def: 40, min: 5, max: 80, show: (v) => `${v} a layer` },
  memory: { def: 6, max: 6, show: (v) => MEMORY[v] ? `${MEMORY[v]} tokens` : 'everything' },
  l1: { def: 100, max: 200, show: percent }, l2: { def: 100, max: 200, show: percent },
  l3: { def: 100, max: 200, show: percent }, l4: { def: 100, max: 200, show: percent },
  attention: { def: 100, max: 200, show: percent },
};
const DEFAULTS = Object.fromEntries(Object.entries(KNOBS).map(([k, v]) => [k, v.def]));
// Seeds known to write a life other than the real one (from train/check.mjs).
const LIVES = [1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 29, 30, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60];
const PRESETS = {
  real: () => ({}),
  life: () => ({ seed: LIVES[Math.floor(Math.random() * LIVES.length)] }),
  fever: () => ({ temp: 1.9 }),
  amnesia: () => ({ memory: 2 }),
  young: () => ({ age: 30 }),
  shaky: () => ({ noise: 9 }),
  drowsy: () => ({ firing: 24 }),
  haunted: () => ({ l4: 50 }),
};
const REGION_NAMES = { style: 'Style', identity: 'Contact', profile: 'Profile', experience: 'Experience', projects: 'Projects', skills: 'Skills' };

const siteEl = $('#site');
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const small = matchMedia('(max-width: 960px)');
const touch = matchMedia('(hover: none)').matches;

let m, site, disc, hues = REGION_COLORS.dark;
let real, realWords, realTitle;
const S = { ...DEFAULTS };                 // the settings as they are now
let ran = { ...DEFAULTS }, ranCells = ''; // the settings behind what's on the page
const V = { pace: reduce ? Infinity : 120, tab: 'sampling', tool: 'silence', size: 13, shape: 'disc', color: 'section', lines: 'both', light: 'dark' };
let silence, drive, undo = [];

// ---------------------------------------------------------- the generation

let run = 0;
let buffer = [], tokens = [], parts = [], use; // waiting to be shown; shown; the part of the page each belongs to; how much each cell has fired
let asked = false, workerDone = false, writing = false, paused = false, stale = false, budget = 0, wrongAt = -1, recalled = -1;

const send = (msg) => worker.postMessage({ ...msg, run });
const lookahead = () => Math.min(96, Math.max(6, Math.ceil(V.pace / 5)));
const cellsKey = () => silence.join('') + drive.map((v) => v ? 1 : 0).join('');

function generate() {
  run++;
  buffer = []; asked = true; workerDone = false; writing = true; paused = false; budget = 0;
  stale = true; // keep the old page up until the new one's first token arrives
  follow.on = true;
  ran = { ...S }; ranCells = cellsKey();
  send({
    type: 'start', n: lookahead(), cells: { silence, drive },
    opts: {
      seed: S.seed, temp: S.temp, choices: CHOICES[S.choices], repeat: S.repeat, noise: S.noise / 100,
      age: S.age / 100 * (m.snapshots.length - 1), // evenly through the saved stages of training
      firing: S.firing, memory: MEMORY[S.memory], attention: S.attention / 100, layers: [S.l1, S.l2, S.l3, S.l4].map((v) => v / 100),
    },
  });
  saveHash(); show(); playing(); start();
}

function wipe() {
  stale = false;
  tokens = []; parts = []; wrongAt = -1; recalled = -1;
  use = new Float32Array(m.region.length);
  caret = null;
  site.reset();
  siteEl.classList.add('writing');
  scrollTo(0, 0);
  truth();
}

function emit(token) {
  const i = tokens.length, text = m.vocab[token.id];
  tokens.push(token);
  let part = i ? parts[i - 1] : 0;
  if (text === '<header>') part = 1;
  else if (text.startsWith('<section id=')) part = { profile: 2, numbers: 2, experience: 3, projects: 4, skills: 5, education: 5 }[text.slice(12, -1)] ?? part;
  parts.push(part);
  for (let c = 0; c < use.length; c++) use[c] += token.acts[c];
  site.add(token.id, i);
  if (wrongAt < 0 && token.id !== real[i + 1]) { wrongAt = i; truth(); }
  if (token.id === 1) finish();
}

function finish() {
  writing = false; paused = false;
  workerDone = true;
  buffer = [];
  siteEl.classList.remove('writing');
  $$('.caret').forEach((e) => e.classList.remove('caret'));
  disc.heat(use);
  if (recalled < 0) setTimeout(() => { if (!writing && recalled < 0) { disc.rest(); pupil(); } }, 500);
  follow.back();
  truth(); playing();
}

let before = 0, caret = null, ticking = false;
function start() { if (!ticking) { ticking = true; before = performance.now(); requestAnimationFrame(tick); } }
function tick(now) {
  ticking = writing; // nothing to do between pages
  if (!writing) return;
  requestAnimationFrame(tick);
  if (!paused) follow.step(); // before this frame's words go in, so the browser lays out the page once
  const dt = Math.max(0, Math.min(0.1, (now - before) / 1000));
  before = now;
  if (writing && !workerDone && !asked && buffer.length < lookahead()) { asked = true; send({ type: 'more', n: lookahead() }); }
  if (!writing || (paused && !stale)) return;
  budget = Math.min(budget + dt * V.pace, Math.max(1, V.pace / 8));
  advance(Math.min(Math.floor(budget), buffer.length));
}

function advance(n) {
  if (n > 0) {
    budget = Math.max(0, budget - n);
    if (stale) wipe();
    while (n-- > 0 && writing) emit(buffer.shift());
    disc.rim(parts);
    const t = tokens.length - 1, here = site.caret();
    if (here !== caret) { caret?.classList.remove('caret'); caret = here; if (writing) caret.classList.add('caret'); }
    if (recalled < 0) {
      disc.fire(t, tokens[t], { spread: Math.min(260, 700 / V.pace), hold: paused });
      pupil(t);
    }
    disc.heat(use);
  }
  if (writing && workerDone && !buffer.length && !asked) finish(); // ran out of room
}

// While it writes, keep the newest line on screen, unless the visitor scrolls.
const follow = {
  on: true,
  step() {
    if (!this.on || stale || !caret?.isConnected || caret === siteEl) return; // siteEl: nothing on the page yet
    const past = caret.getBoundingClientRect().bottom - innerHeight + 110;
    if (past > 0) scrollBy(0, Math.ceil(past * 0.25));
  },
  back() { if (this.on && scrollY > 0) setTimeout(() => { if (this.on && !writing) scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' }); }, 900); },
};
for (const type of ['wheel', 'touchmove', 'keydown']) addEventListener(type, (e) => {
  if (type !== 'keydown' || ['ArrowDown', 'ArrowUp', 'PageDown', 'PageUp', 'Home', 'End', ' '].includes(e.key)) follow.on = false;
}, { passive: true });

// ----------------------------------------------------- is this the real one?

// How much of the real résumé's wording is left, in order.
function survival() {
  const a = realWords, b = wordsOf(tokens.map((t) => t.id));
  let row = new Uint16Array(b.length + 1);
  for (const w of a) {
    const next = new Uint16Array(b.length + 1);
    for (let j = 0; j < b.length; j++) next[j + 1] = w === b[j] ? row[j] + 1 : Math.max(row[j + 1], next[j]);
    row = next;
  }
  return row[b.length] / a.length;
}
const spell = (ids) => ids.map((i) => m.vocab[i]).map((t) => /^<|^;?--/.test(t) ? ' ' : t).join('');
const wordsOf = (ids) => spell(ids).split(/\s+/).filter(Boolean);
const titleOf = (ids) => { const e = ids.findIndex((i) => m.vocab[i] === '</title>'); return e < 0 ? '' : ids.slice(0, e).map((i) => m.vocab[i]).join(''); };

function truth() {
  const el = $('.truth');
  const wrong = wrongAt >= 0;
  let text = '';
  if (wrong) {
    const ids = tokens.map((t) => t.id);
    if (titleOf(ids).replace('<start>', '') === realTitle) {
      const p = writing ? null : Math.min(99, Math.round(survival() * 100));
      text = p === null ? 'Not the real résumé. The network made a mistake.' : `Not the real résumé. ${p}% of it survived.`;
    } else text = 'Not the real résumé. The network made this up.';
  } else text = writing ? 'Writing the résumé…' : 'The real résumé, word for word.';
  el.textContent = text;
  el.classList.toggle('false', wrong);
  $('#show-real').hidden = !wrong;
}

// --------------------------------------------------------- what wrote what

const sure = (p) => p > 0.995 ? '100%' : p < 0.01 ? 'under 1%' : `${Math.round(p * 100)}%`;
const word = (id) => m.vocab[id].replace(/^\{(\w+)\}$/, (_, k) => identity[k] ?? k).replace(/^<section id=/, '<').trim() || '␣';
const isCode = (id) => /^<|^;?--/.test(m.vocab[id]);

function pupil(t) {
  const b = $('.pupil b'), note = $('.pupil small');
  odds(t);
  if (t === undefined) { b.textContent = ''; note.textContent = ''; return; }
  const { id, p } = tokens[t], text = word(id), code = isCode(id);
  b.textContent = text;
  b.style.fontFamily = code ? "'Martian Mono', monospace" : '';
  b.style.fontSize = `${Math.min(34, (disc.hole() - 22) / (text.length * (code ? 0.64 : 0.58)))}px`;
  note.textContent = disc.hole() > 96 ? `${sure(p)} sure` : sure(p);
}

// The strip of likely next words.
const strip = { el: $('.odds'), width: 0 };
new ResizeObserver(([e]) => { strip.width = e.contentRect.width; }).observe(strip.el);
function odds(t) {
  const el = strip.el;
  if (t === undefined) { el.replaceChildren(); return; }
  const { id, p, alts } = tokens[t], width = strip.width;
  const list = [[id, p], ...alts].filter(([i, q]) => i === id || q > 0.004).sort((a, b) => b[1] - a[1]);
  el.replaceChildren(...list.map(([i, q]) => {
    const seg = document.createElement('i'), wide = Math.max(3, q * width), text = word(i);
    seg.style.width = `${wide}px`;
    const room = wide - 18;
    seg.textContent = room > text.length * 8 + 34 ? `${text} ${sure(q)}` : text;
    seg.className = (i === id ? 'won' : '') + (room < text.length * 7 ? ' thin' : '');
    return seg;
  }));
  const hue = hues[parts[t]];
  el.style.setProperty('--hue', hue);
  el.style.setProperty('--on-hue', lum(rgb(hue.slice(1))) > 0.25 ? '#111' : '#fff');
}

function hint() {
  const text = V.tab === 'brush' ? 'Drag over the cells, then press Generate.' : touch ? '' : 'Point at the cells or the words to see what wrote what.';
  $('.readout').textContent = text;
}

// Show the network as it was when it wrote token t.
function recall(t) {
  if (t === recalled) return;
  site.span(recalled)?.classList.remove('on');
  recalled = t;
  if (t < 0 || !tokens[t]) {
    recalled = -1;
    hint();
    if (!writing) { disc.rest(); pupil(); }
    return;
  }
  site.span(t)?.classList.add('on');
  disc.fire(t, tokens[t], { hold: true });
  pupil(t);
  const name = (id) => `“${m.vocab[id].trim() ? word(id) : 'a space'}”`;
  const others = tokens[t].alts.filter(([, p]) => p >= 0.01).slice(0, 2).map(([id, p]) => `${name(id)} (${sure(p)})`);
  $('.readout').textContent = `Token ${t + 1}: ${name(tokens[t].id)}, ${sure(tokens[t].p)} sure.` + (others.length ? ` Nearly wrote ${others.join(' or ')}.` : '');
}

// The word each token is part of.
let wholes = { tokens: null, n: 0, out: [] };
function wholeWords() {
  if (wholes.tokens === tokens && wholes.n === tokens.length) return wholes.out;
  const out = [];
  wholes = { tokens, n: tokens.length, out };
  let from = 0, word = '';
  const end = (t) => { word = word.replace(/[^\p{L}\p{N}+.,-]/gu, '').replace(/[.,]+$/, ''); for (let k = from; k < t; k++) out[k] = word; from = t; word = ''; };
  tokens.forEach(({ id }, t) => {
    const s = m.vocab[id];
    if (/^[\s<{]|^;?--/.test(s)) end(t);
    if (/^<|^;?--|^\{/.test(s)) { from = t + 1; return; }
    word += s;
  });
  end(tokens.length);
  return out;
}

// Mark the words these neurons helped to write.
let marked = [];
function trace(list) {
  for (const s of marked) s.style.background = '';
  marked = [];
  if (!list?.length || (writing && !paused)) { if (recalled < 0 && !writing) hint(); return; }
  const votes = new Uint16Array(m.sections.length);
  for (const i of list) votes[m.region[i]]++;
  const region = votes.indexOf(Math.max(...votes)), hue = REGION_COLORS[site.look.dark ? 'dark' : 'light'][region];
  const seen = new Map(), words = wholeWords();
  tokens.forEach((token, t) => {
    let s = 0;
    for (const i of list) s += token.acts[i];
    s /= list.length * 255;
    if (s < 0.06) return;
    if (words[t]?.length > 2) seen.set(words[t], Math.max(s, seen.get(words[t]) || 0));
    const span = site.span(t);
    if (!span) return;
    span.style.background = `color-mix(in srgb, ${hue} ${Math.min(65, Math.round(s * 160))}%, transparent)`;
    marked.push(span);
  });
  const best = [...seen].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([w]) => `“${w}”`);
  $('.readout').textContent = `${REGION_NAMES[m.sections[region]]} cells. ` + (best.length ? `Fired hardest for ${best.join(', ')}.` : 'These stayed quiet.');
}

// --------------------------------------------------------------- controls

const paceAt = (v) => Math.round(4 * 250 ** (v / 100)); // 4 to 1000 tokens a second
const regionCells = (r) => m.region.reduce((out, q, i) => (q === r && out.push(i), out), []);

// What has changed since the page was written.
const changed = () => [...Object.keys(KNOBS).filter((k) => S[k] !== ran[k]), ...(cellsKey() !== ranCells ? ['cells'] : [])];

// Bring every control up to date.
function show() {
  const diff = changed();
  for (const [k, { show }] of Object.entries(KNOBS)) {
    const input = $('#' + k), label = $(`label[for=${k}]`);
    if (+input.value !== S[k] || input.value === '') input.value = S[k];
    if (show) label.querySelector('output').textContent = show(S[k]);
    input.closest('.knob').classList.toggle('changed', diff.includes(k));
  }
  for (const panel of $$('[role=tabpanel]')) {
    const tab = $('#' + panel.getAttribute('aria-labelledby'));
    tab.classList.toggle('changed', !!panel.querySelector('.changed') || (panel.id === 'panel-brush' && diff.includes('cells')));
  }
  const go = $('#generate');
  go.classList.toggle('waiting', diff.length > 0);
  go.textContent = diff.length ? `Generate (${diff.length} change${diff.length > 1 ? 's' : ''})` : 'Generate';

  disc.flags(silence, drive);
  $$('.region').forEach((b, r) => {
    const cells = regionCells(r);
    b.setAttribute('aria-pressed', cells.filter((i) => silence[i]).length > cells.length * 0.9);
  });
  $('#undo').disabled = !undo.length;
  $('#heal-all').disabled = !silence.some(Boolean) && !drive.some(Boolean);
}

function playing() {
  const b = $('#pause');
  b.disabled = !writing; b.textContent = paused ? 'Resume' : 'Pause';
  $('#step').disabled = !writing;
  document.body.classList.toggle('writing', writing);
}

function look() {
  disc.view(V);
  disc.brush(V.tab === 'brush' && (!small.matches || document.body.classList.contains('tuning')), V.size / 100);
  $('label[for=size] output').textContent = V.size;
  $('label[for=pace] output').textContent = V.pace < Infinity ? `${V.pace} tokens a second` : 'instant';
}

// The network's side of the screen: dark by default, in a shade that comes
// from whatever colours the network chose for the page.
function tint() {
  const { paper, ink, stain, dark } = site.look;
  let t = { paper, ink, stain, dark };
  if (V.light === 'dark') {
    let p = blend(lum(paper) < lum(ink) ? paper : ink, [6, 8, 11], 0.35);
    while (lum(p) > 0.011) p = blend(p, [0, 0, 0], 0.15);
    t = { paper: p, ink: readable(lum(paper) < lum(ink) ? ink : paper, p, 12), stain: readable(stain, p, 6), dark: true };
  }
  const lab = $('.lab').style;
  for (const k of ['paper', 'ink', 'stain']) lab.setProperty('--' + k, toHex(t[k]));
  lab.colorScheme = t.dark ? 'dark' : 'light';
  $('meta[name=theme-color]').content = toHex(small.matches ? t.paper : paper);
  REGION_COLORS[dark ? 'dark' : 'light'].forEach((c, r) => document.documentElement.style.setProperty(`--r${r}`, c)); // for the headings and figures
  hues = disc.theme({ paper: toHex(t.paper), ink: toHex(t.ink), dark: t.dark });
  $$('.region').forEach((b, r) => b.style.setProperty('--hue', hues[r]));
}

function edit(cells, tool) {
  for (const i of cells) {
    silence[i] = tool === 'silence' ? 1 : 0;
    drive[i] = tool === 'excite' ? m.excite * (m.peak[i] || 1) : 0;
  }
}
const remember = () => { undo.push([silence.slice(), drive.slice()]); if (undo.length > 50) undo.shift(); };

function saveHash() {
  const q = new URLSearchParams();
  for (const k in KNOBS) if (S[k] !== DEFAULTS[k]) q.set(k, S[k]);
  history.replaceState(null, '', String(q) ? `#${q}` : location.pathname + location.search);
}
function loadHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  for (const [k, { def, min = 0, max }] of Object.entries(KNOBS)) {
    const v = parseFloat(q.get(k)), step = parseFloat($('#' + k).step) || 1;
    S[k] = Number.isFinite(v) ? +(Math.round(Math.min(max, Math.max(min, v)) / step) * step).toFixed(2) : def;
  }
}

function openTab(name) {
  V.tab = name;
  for (const tab of $$('[role=tab]')) {
    const on = tab.id === `tab-${name}`;
    tab.setAttribute('aria-selected', on); tab.tabIndex = on ? 0 : -1;
    $('#' + tab.getAttribute('aria-controls')).hidden = !on;
  }
  trace(null); hint(); look();
}

function sheet(open) {
  document.body.classList.toggle('tuning', open);
  $('#tune').setAttribute('aria-expanded', open);
  $('#tune').textContent = open ? 'Close' : 'Settings';
  look();
}

function controls() {
  for (const k in KNOBS) $('#' + k).addEventListener('input', (e) => {
    const v = parseFloat(e.target.value);
    if (!Number.isFinite(v)) return;
    S[k] = Math.min(KNOBS[k].max, Math.max(0, k === 'seed' ? Math.floor(v) : v));
    show();
  });
  $('#seed').addEventListener('change', (e) => { e.target.value = S.seed; });
  $('#shuffle').onclick = () => { S.seed = 1 + Math.floor(Math.random() * 9999); show(); };
  $('#preset').addEventListener('change', (e) => {
    const preset = PRESETS[e.target.value];
    e.target.value = '';
    if (!preset) return;
    Object.assign(S, DEFAULTS, preset());
    if (silence.some(Boolean) || drive.some(Boolean)) { remember(); silence.fill(0); drive.fill(0); }
    show();
  });

  const go = () => { if (small.matches) sheet(false); generate(); };
  $('.console').addEventListener('submit', (e) => { e.preventDefault(); go(); });
  $('#show-real').onclick = () => {
    Object.assign(S, DEFAULTS);
    silence.fill(0); drive.fill(0); undo = [];
    go();
  };
  const pause = (v) => { paused = v; playing(); if (!v) budget = 0; };
  $('#pause').onclick = () => pause(!paused);
  $('#step').onclick = () => { if (!paused) pause(true); if (buffer.length) advance(1); };
  $('#pace').value = 62;
  $('#pace').addEventListener('input', (e) => { V.pace = paceAt(+e.target.value); look(); });

  const tabs = $$('[role=tab]');
  tabs.forEach((tab, k) => {
    tab.onclick = () => openTab(tab.id.slice(4));
    tab.onkeydown = (e) => {
      const to = { ArrowRight: k + 1, ArrowLeft: k - 1 }[e.key];
      if (to !== undefined) { const next = tabs[(to + tabs.length) % tabs.length]; next.focus(); next.click(); }
    };
  });
  $$('[name=tool]').forEach((r) => r.addEventListener('change', () => { V.tool = r.value; }));
  $('#size').value = V.size;
  $('#size').addEventListener('input', (e) => { V.size = +e.target.value; look(); });
  $('#undo').onclick = () => { const last = undo.pop(); if (last) { silence.set(last[0]); drive.set(last[1]); show(); } };
  $('#heal-all').onclick = () => { remember(); silence.fill(0); drive.fill(0); show(); };
  for (const k of ['shape', 'color', 'lines', 'light']) $('#' + k).addEventListener('change', (e) => { V[k] = e.target.value; look(); tint(); });

  $('#tune').onclick = () => sheet(!document.body.classList.contains('tuning'));
  $('#pdf').onclick = () => print();
  $('#toggle-lab').onclick = (e) => {
    const solo = document.body.classList.toggle('solo');
    e.currentTarget.textContent = solo ? 'Show network' : 'Hide network';
    e.currentTarget.setAttribute('aria-pressed', solo);
  };
  addEventListener('hashchange', () => { loadHash(); show(); });

  siteEl.addEventListener('pointerover', (e) => { const s = e.target.closest('[data-t]'); if (s && !marked.length) recall(+s.dataset.t); });
  siteEl.addEventListener('pointerleave', () => recall(-1));
  new ResizeObserver(() => siteEl.classList.toggle('roomy', siteEl.clientWidth > 640)).observe(siteEl);

  // On phones the regions live with the brush, inside the sheet.
  const arrange = () => { small.matches ? $('#panel-brush').append($('.regions')) : $('.console').before($('.regions')); sheet(false); tint(); };
  small.addEventListener('change', arrange);
  arrange();
}

// ------------------------------------------------------------------ start

// Without the network there is still a résumé.
function giveUp(why) {
  console.error(why);
  document.documentElement.classList.remove('js');
}

async function main() {
  worker.onerror = (e) => giveUp(e.message || 'worker failed');
  let weights;
  [m, weights] = await loading;
  m.excite = 0.9; // how hard the Excite brush drives a cell, next to its usual peak
  real = m.real;
  realWords = wordsOf(real.slice(1));
  realTitle = titleOf(real.slice(1));
  silence = new Uint8Array(m.region.length);
  drive = new Float32Array(m.region.length);
  use = new Float32Array(m.region.length);

  m.sections.forEach((s, r) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'region'; b.textContent = REGION_NAMES[s]; b.title = 'Silence this region';
    b.setAttribute('aria-pressed', 'false');
    b.onclick = () => { const off = b.getAttribute('aria-pressed') === 'true'; remember(); edit(regionCells(r), off ? 'heal' : 'silence'); show(); };
    b.onpointerenter = () => { if (!touch) disc.focus(r); };
    b.onpointerleave = () => disc.focus(-1);
    $('.regions').append(b);
  });

  disc = createDisc($('.disc'), m, {
    name: (r) => REGION_NAMES[m.sections[r]],
    tick: recall,
    cells: trace,
    paintStart: remember,
    paint(list) { edit(list, V.tool); disc.flags(silence, drive); },
    painted: show,
  });
  site = createSite(siteEl, m, identity, tint, () => follow.on);

  worker.onmessage = ({ data }) => {
    if (data.error) return giveUp(data.error);
    if (data.run !== run) return;
    asked = false; workerDone = data.done;
    buffer.push(...data.tokens);
  };
  worker.postMessage({ type: 'init', model: m, weights }, [weights]);

  controls(); loadHash(); hint(); generate();
  window.portfolio = { S, V, generate, show, look, get tokens() { return tokens; }, get writing() { return writing; }, get wrongAt() { return wrongAt; } };
}
main().catch(giveUp);
