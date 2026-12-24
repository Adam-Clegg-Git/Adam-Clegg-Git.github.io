// Turns the network's tokens into the page, as they arrive.
//
// The network writes HTML and CSS, but a damaged network writes damaged HTML,
// so nothing it says goes to the browser's parser. Each token is checked
// against a short list of tags and properties and built by hand; anything
// else is dropped.

import { mailLink } from './contact.js';
import { figure } from './figures.js';

const TAGS = new Set(['header', 'h1', 'h2', 'h3', 'h4', 'p', 'address', 'section', 'time', 'ul', 'li', 'dl', 'dt', 'dd', 'article', 'details', 'summary', 'b']);
const ROOTS = new Set(['header', 'section']);
// Elements that hold other elements, not words.
const LOOSE = new Set(['article', 'details', 'summary', 'header', 'section', 'ul', 'dl']);
const FACES = new Set(['grotesk', 'serif', 'slab', 'display', 'mono']);
const PLANS = new Set(['ledger', 'column', 'rail', 'poster', 'dossier']);

// The photo is ours, not the network's: the same one the plain résumé has.
function portrait() {
  const el = document.querySelector('#real .portrait')?.cloneNode();
  return el ?? '';
}

// ------------------------------------------------------------------ colour

export const rgb = (hex) => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
export const toHex = (c) => '#' + c.map((v) => Math.round(v).toString(16).padStart(2, '0')).join('');
export const lum = (c) => c.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
  .reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
export const contrast = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
export const blend = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

// The network can dream up unreadable colours. Push them toward black or
// white until they can be read on this paper.
export function readable(c, paper, ratio) {
  const goal = contrast([0, 0, 0], paper) > contrast([255, 255, 255], paper) ? [0, 0, 0] : [255, 255, 255];
  for (let t = 0; t <= 1; t += 0.05) { const m = blend(c, goal, t); if (contrast(m, paper) >= ratio) return m; }
  return goal;
}

export function createSite(root, model, identity, onLook, mayFold = () => true) {
  const { vocab } = model;
  const mine = document.title; // the real résumé's title, until the network writes its own
  let stack, mode, css, title, spans, colors;
  // The colours in use. Whatever the last page chose, until the next one says.
  let current = { paper: rgb('121417'), ink: rgb('eceae5'), stain: rgb('6aa8f5'), dark: true };

  const top = () => stack[stack.length - 1];
  const slot = (name) => identity[name] ?? name;

  function reset() {
    root.replaceChildren();
    stack = [root]; mode = null; unfolded = null; css = ''; title = ''; spans = []; colors = {};
  }

  function open(tag, id) {
    if (ROOTS.has(tag)) stack = [root];
    if (stack.length > 8) return;
    const el = document.createElement(tag);
    if (id) el.dataset.part = id;
    if (tag === 'details') el.open = true;
    if (tag === 'header' && title === mine) el.append(portrait()); // never on an invented life
    top().append(el);
    stack.push(el);
    if (ROOTS.has(tag) || tag === 'details') fold(el);
  }

  // Each project is open while it's being written, then shuts, all but the first.
  // Nothing on screen moves when it does, and one the visitor has touched is left alone.
  let unfolded = null;
  function fold(next) {
    const el = unfolded, was = next?.getBoundingClientRect().top;
    unfolded = next?.localName === 'details' ? next : null;
    if (!el?.isConnected || el.dataset.kept || el === root.querySelector('details') || !mayFold()) return;
    el.open = false;
    if (next) scrollBy({ top: next.getBoundingClientRect().top - was, behavior: 'instant' });
  }
  root.addEventListener('click', (e) => { const el = e.target.closest('summary')?.parentElement; if (el) el.dataset.kept = ''; });

  function close(tag) {
    for (let k = stack.length - 1; k > 0; k--) if (stack[k].localName === tag) { stack.length = k; return; }
  }

  function write(text, i) {
    let into = top();
    if (LOOSE.has(into.localName)) { // loose text: give it somewhere to be
      if (into.lastElementChild?.className !== 'stray') { const p = document.createElement('p'); p.className = 'stray'; into.append(p); }
      into = into.lastElementChild;
    }
    const s = document.createElement('span');
    s.dataset.t = i;
    s.textContent = text;
    into.append(s);
    spans[i] = s;
  }

  function contact(name, i) {
    if (name === 'email' && top().localName === 'address') {
      const el = mailLink();
      el.dataset.t = i;
      top().append(el); spans[i] = el;
      return;
    }
    const text = slot(name);
    if (!text) return;
    if (top().localName !== 'address') return write(text, i);
    const href = name === 'github' || name === 'linkedin' ? `https://${text.replace(/^https?:\/\//, '')}` : null;
    const el = document.createElement(href ? 'a' : 'span');
    if (href) Object.assign(el, { href, target: '_blank', rel: 'noopener' });
    el.dataset.t = i;
    el.textContent = text;
    top().append(el);
    spans[i] = el;
  }

  function dress() {
    const look = {};
    for (const [, k, v] of css.matchAll(/--(paper|ink|stain):#([0-9a-f]{6})/g)) colors[k] = v;
    const face = css.match(/--face:(\w+)/)?.[1], plan = css.match(/--plan:(\w+)/)?.[1];
    if (colors.paper) {
      const paper = rgb(colors.paper);
      look.paper = paper;
      look.ink = readable(rgb(colors.ink || '808080'), paper, 8);
      look.stain = readable(rgb(colors.stain || colors.ink || '808080'), paper, 4.6);
      look.dark = lum(paper) < 0.2;
      const st = document.documentElement.style;
      st.setProperty('--paper', toHex(paper));
      st.setProperty('--ink', toHex(look.ink));
      st.setProperty('--stain', toHex(look.stain));
      st.setProperty('color-scheme', look.dark ? 'dark' : 'light');
      current = look;
      onLook();
    }
    if (FACES.has(face)) root.dataset.face = face;
    if (PLANS.has(plan)) root.dataset.plan = plan;
  }

  function add(id, i) {
    const t = vocab[id];
    if (t === '<start>' || t === '<end>') return;
    const tag = t.match(/^<(\/?)(\w+)(?: (?:id|src)=(\w+))?>$/);
    if (tag) {
      const [, shut, name, arg] = tag;
      if (name === 'title' || name === 'style') { mode = shut ? null : name; if (name === 'title' && !shut) title = ''; return; }
      mode = null;
      if (name === 'img') {
        const html = figure(arg, model);
        if (!html) return;
        const el = document.createElement('figure');
        el.innerHTML = html; // ours, not the network's
        el.dataset.t = i;
        top().append(el); spans[i] = el;
      } else if (TAGS.has(name)) shut ? close(name) : open(name, arg);
      return;
    }
    const s = t.match(/^\{(\w+)\}$/);
    if (mode === 'title') { title += s ? slot(s[1]) : t; document.title = title; return; }
    if (mode === 'style' || t.includes('--')) { css += t; dress(); return; }
    s ? contact(s[1], i) : write(t, i);
  }

  reset();
  return { reset, add, span: (i) => spans[i], spans: () => spans, caret: () => top(), get look() { return current; } };
}
