// Draws the network as tissue: one cell per neuron. Two arrangements:
//
//   disc    laid out like seeds in a sunflower. The first layer surrounds the
//           hole in the middle and the last is at the edge, so each token
//           washes outward. The rim is everything written so far.
//   layers  the four layers as plates, stacked with the first at the bottom.
//           The strip underneath is everything written so far.

export const REGION_COLORS = {
  light: ['#7a3fb0', '#d6336c', '#c96a00', '#1f6fd0', '#12876f', '#9c7f00'],
  dark: ['#b18cf0', '#f0709c', '#f0a04a', '#6aa8f5', '#3fc7a4', '#d8bf45'],
};
const LAYER_COLORS = { light: ['#1f6fd0', '#12876f', '#c96a00', '#d6336c'], dark: ['#6aa8f5', '#3fc7a4', '#f0a04a', '#f0709c'] };
const HEAT = { light: '#b3261e', dark: '#ffb255' };
const TAU = Math.PI * 2, TURN = Math.PI * (3 - Math.sqrt(5));
const SQUASH = 0.36, STEP = 0.5; // how flat the plates lie, and how far apart
const SIDES = 14, CAP = 0.72;
const MARGIN = 44; // room around the disc for labels and the rim
const IN = 65535, OUT = 65534;

const unhex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const ease = (t) => t * t * (3 - 2 * t);

// ---------------------------------------------------------------- geometry

// Where the cells are. The disc is the layout the wiring cost was trained on
// (see train/train.py); the plates give each layer a whole disc to itself.
function layout(m) {
  const N = m.layers * m.hid, ax = new Float32Array(N), ay = new Float32Array(N), bx = new Float32Array(N), by = new Float32Array(N);
  const spread = (k, n, hole) => Math.sqrt(hole ** 2 + (1 - hole ** 2) * (k + 0.5) / n);
  for (let i = 0; i < N; i++) {
    const a = i * TURN, ra = spread(i, N, m.hole), rb = spread(i % m.hid, m.hid, 0.12);
    ax[i] = ra * Math.cos(a); ay[i] = ra * Math.sin(a);
    bx[i] = rb * Math.cos(a); by[i] = rb * Math.sin(a);
  }
  return { N, ax, ay, bx, by, gapA: Math.sqrt(Math.PI * (1 - m.hole ** 2) / N), gapB: Math.sqrt(Math.PI * (1 - 0.12 ** 2) / m.hid) };
}

// The outline of each cell: the area closer to its neuron than to any other,
// as distances in SIDES directions.
function outlines(x, y, gap, from, to, out) {
  const size = gap * CAP * 2, cell = (v) => Math.floor(v / size), key = (a, b) => a * 1000 + b, grid = new Map();
  for (let i = from; i < to; i++) { const k = key(cell(x[i]), cell(y[i])); grid.has(k) ? grid.get(k).push(i) : grid.set(k, [i]); }
  for (let i = from; i < to; i++) {
    const near = [];
    for (let gx = -1; gx <= 1; gx++) for (let gy = -1; gy <= 1; gy++) near.push(...(grid.get(key(cell(x[i]) + gx, cell(y[i]) + gy)) || []));
    for (let s = 0; s < SIDES; s++) {
      const cx = Math.cos(s * TAU / SIDES), cy = Math.sin(s * TAU / SIDES);
      let r = gap * CAP;
      for (const j of near) {
        if (j === i) continue;
        const nx = x[j] - x[i], ny = y[j] - y[i], dot = nx * cx + ny * cy;
        if (dot > 0) r = Math.min(r, (nx * nx + ny * ny) / 2 / dot);
      }
      out[i * SIDES + s] = r;
    }
  }
}

function mesh(g, m) {
  const A = new Float32Array(g.N * SIDES), B = new Float32Array(g.N * SIDES);
  outlines(g.ax, g.ay, g.gapA, 0, g.N, A);
  for (let l = 0; l < m.layers; l++) outlines(g.bx, g.by, g.gapB, l * m.hid, (l + 1) * m.hid, B);
  const v = new Float32Array(g.N * SIDES * 3 * 6);
  let k = 0;
  const put = (i, s) => {
    const c = s < 0 ? 0 : Math.cos(s * TAU / SIDES), n = s < 0 ? 0 : Math.sin(s * TAU / SIDES), q = s < 0 ? 0 : i * SIDES + s % SIDES;
    v[k++] = g.ax[i] + A[q] * c; v[k++] = g.ay[i] + A[q] * n;
    v[k++] = g.bx[i] + B[q] * c; v[k++] = g.by[i] + B[q] * n;
    v[k++] = s < 0 ? 1 : 0; v[k++] = i;
  };
  for (let i = 0; i < g.N; i++) for (let s = 0; s < SIDES; s++) { put(i, -1); put(i, s); put(i, s + 1); }
  return v;
}

// ----------------------------------------------------------------- shaders

const COMMON = `#version 300 es
in vec2 a, b; in float e, id;
uniform vec2 halfSize; uniform float RA, RB, lift, morph; uniform int hid, rows; uniform sampler2D state;
flat out vec4 s; flat out int layer;
vec2 place() {
  int i = int(id);
  s = texelFetch(state, ivec2(i % 64, i / 64), 0);
  layer = i / hid;
  float n = fract(sin(id * 12.9898) * 43758.5453);
  float t = smoothstep(0., 1., clamp(morph * 1.5 - n * .5, 0., 1.));
  vec2 p = mix(a * RA, vec2(b.x, b.y * ${SQUASH} + (float(rows - 1) * .5 - float(layer)) * ${STEP}) * RB + vec2(0., lift), t);
  return vec2(p.x, -p.y) / halfSize;
}`;
const CELL_VERT = `${COMMON}
out float edge;
void main() { edge = e; gl_Position = vec4(place(), 0., 1.); }`;
const PICK = `
uniform vec3 hues[6], layerHues[4], heat; uniform int mode;
int region() { return int(s.g * 255. + .5); }
vec3 hueOf() { return mode == 2 ? heat : mode == 1 ? layerHues[layer] : hues[region()]; }`;
const CELL_FRAG = `#version 300 es
precision highp float;
in float edge; flat in vec4 s; flat in int layer;
uniform vec3 paper, ink; uniform int focus; uniform float dark;
out vec4 color;
${PICK}
void main() {
  float fire = s.r; int flag = int(s.b * 255. + .5);
  float px = edge / fwidth(edge);
  vec3 hue = hueOf();
  float base = mode == 2 ? .05 + .75 * s.a : mix(.2, .17, dark) + .3 * s.a; // cells used more this time stay a little brighter
  vec3 body = mix(mix(paper, hue, base), hue, smoothstep(0., .7, fire));
  vec3 core = mix(mix(hue, ink, .6), mix(hue, vec3(1.), .62), dark);
  body = mix(body, core, fire * smoothstep(.25, .8, edge));
  // a little roundness, so it reads as tissue and not as tiles
  body = mix(body, mix(paper, hue, base * .55), (1. - smoothstep(0., .5, edge)) * .5 * (1. - fire));
  if (focus >= 0 && region() != focus) body = mix(body, paper, .75);
  if (flag == 1) body = mix(mix(paper, ink, .35), paper, smoothstep(1.4, 2.2, px));
  if (flag == 2) body = mix(ink, body, smoothstep(1.6, 2.5, px));
  color = vec4(mix(paper, body, smoothstep(.3, 1.2, px)), 1.);
}`;
const GLOW_VERT = `${COMMON}
uniform float size;
void main() { gl_Position = vec4(place(), 0., 1.); gl_PointSize = s.r > .04 ? size * (.5 + .5 * s.r) : 0.; if (s.r <= .04) gl_Position = vec4(2., 2., 0., 1.); }`;
const GLOW_FRAG = `#version 300 es
precision highp float;
flat in vec4 s; flat in int layer; uniform float dark; uniform int focus;
out vec4 color;
${PICK}
void main() {
  float d = length(gl_PointCoord - .5) * 2.;
  float g = max(0., exp(-d * d * 4.) - .02) * s.r;
  if (focus >= 0 && region() != focus) g *= .2;
  color = vec4(hueOf() * g * mix(.2, .3, dark), g * mix(.2, 0., dark));
}`;

// ---------------------------------------------------------------------------

export function createDisc(el, m, on) {
  const geo = layout(m), { N, ax, ay, bx, by } = geo;
  const glCanvas = el.querySelector('.disc-cells'), over = el.querySelector('.disc-lines'), pupil = el.querySelector('.pupil');
  const gl = glCanvas.getContext('webgl2', { antialias: (devicePixelRatio || 1) < 1.5, alpha: true, premultipliedAlpha: true });
  // Two layers of lines: what rarely changes (names, the rim), and what moves.
  const rimCanvas = document.createElement('canvas');
  rimCanvas.setAttribute('aria-hidden', 'true'); rimCanvas.className = 'disc-rim';
  over.before(rimCanvas);
  const base = rimCanvas.getContext('2d'), moving2d = over.getContext('2d');
  let ctx = moving2d, stale = true, drawn = 0; // drawn: how much of the rim is already there
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  let W = 0, H = 0, RA = 1, RB = 1, lift = 0, cx = 0, cy = 0, dpr = 1, sharp = 1;
  let theme = { paper: '#121417', ink: '#eceae5', dark: true }, hues = REGION_COLORS.dark;
  let view = { shape: 'disc', color: 'section', lines: 'both' };
  let morph = 0, morphGoal = 0, focus = -1, dirty = true, brush = 0.13, armed = false;
  let rim = [], at = -1, hoverTick = -1, mouse = null, chords = [], wires = [];

  // ------------------------------------------------------------ WebGL setup
  const state = new Uint8Array(N * 4), shown = new Float32Array(N), target = new Float32Array(N), waiting = [];
  for (let i = 0; i < N; i++) state[i * 4 + 1] = m.region[i];
  const passes = {};
  let count = 0;
  if (gl) {
    const build = (vert, frag, data, fields, stride) => {
      const prog = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]]) {
        const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);
        gl.attachShader(prog, sh);
      }
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      for (const [name, size, offset] of fields) {
        const loc = gl.getAttribLocation(prog, name);
        if (loc < 0) continue;
        gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride * 4, offset * 4);
      }
      const u = {}, n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(prog, i).name; u[name.replace('[0]', '')] = gl.getUniformLocation(prog, name); }
      return { prog, vao, u };
    };
    const tri = mesh(geo, m); count = tri.length / 6;
    passes.cells = build(CELL_VERT, CELL_FRAG, tri, [['a', 2, 0], ['b', 2, 2], ['e', 1, 4], ['id', 1, 5]], 6);
    const dots = new Float32Array(N * 5);
    for (let i = 0; i < N; i++) dots.set([ax[i], ay[i], bx[i], by[i], i], i * 5);
    passes.glow = build(GLOW_VERT, GLOW_FRAG, dots, [['a', 2, 0], ['b', 2, 2], ['id', 1, 4]], 5);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 64, N / 64);
  }

  // ---------------------------------------------------------------- layout

  // The stretch of the disc's edge where each region lies: its longest run
  // once the edge is cut into slices and each slice goes to the majority.
  const arcs = (() => {
    const slices = 90, tally = Array.from({ length: slices }, () => new Uint16Array(m.sections.length));
    for (let i = 0; i < N; i++) if (Math.hypot(ax[i], ay[i]) > 0.82) tally[Math.floor(((Math.atan2(ay[i], ax[i]) + TAU) % TAU) / TAU * slices) % slices][m.region[i]]++;
    const smooth = tally.map((_, k) => m.sections.map((_, r) => [-2, -1, 0, 1, 2].reduce((n, d) => n + tally[(k + d + slices) % slices][r], 0)));
    const owner = smooth.map((v) => v.indexOf(Math.max(...v)));
    return m.sections.map((_, r) => {
      let best = [0, 0];
      for (let k = 0; k < slices; k++) { let n = 0; while (n < slices && owner[(k + n) % slices] === r) n++; if (n > best[1]) best = [k, n]; }
      const from = best[0] * TAU / slices + 0.03, to = (best[0] + best[1]) * TAU / slices - 0.03;
      return { from, to, mid: (from + to) / 2 };
    });
  })();

  function resize() {
    const box = el.getBoundingClientRect();
    if (!box.width || !box.height) return;
    W = box.width; H = box.height;
    sharp = Math.min(devicePixelRatio || 1, 2); // for the names and the rim
    dpr = Math.min(sharp, innerWidth > 960 ? 2 : 1.5); // for what's redrawn every frame
    cx = W / 2; cy = H / 2;
    RA = Math.min(W, H) / 2 - MARGIN;
    lift = 2;
    RB = Math.min((W - 130) / 2, (H - 108) / (STEP * (m.layers - 1) + 2 * SQUASH));
    for (const [c, k] of [[glCanvas, dpr], [rimCanvas, sharp], [over, dpr]]) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
    pupil.style.width = pupil.style.height = `${RA * m.hole * 2 - 14}px`;
    redo();
  }
  new ResizeObserver(resize).observe(el);

  const flat = () => ease(morph);
  // A cell's place on screen.
  function spot(i) {
    const t = flat(), l = Math.floor(i / m.hid);
    const yb = (by[i] * SQUASH + ((m.layers - 1) / 2 - l) * STEP) * RB + lift;
    return [cx + ax[i] * RA * (1 - t) + bx[i] * RB * t, cy + ay[i] * RA * (1 - t) + yb * t];
  }
  // A token's mark: round the rim, or along the strip at the bottom.
  const reach = () => Math.min(W - 24, 620);
  function tick(t, out) {
    const f = flat(), a = -Math.PI / 2 + TAU * (t + 0.5) / m.ctx, r = RA + 26 + out;
    const sx = cx - reach() / 2 + reach() * (t + 0.5) / m.ctx, sy = H - 14 - out;
    return [(cx + r * Math.cos(a)) * (1 - f) + sx * f, (cy + r * Math.sin(a)) * (1 - f) + sy * f];
  }

  // --------------------------------------------------------------- drawing
  const colors = () => view.color === 'layer' ? (i) => LAYER_COLORS[theme.dark ? 'dark' : 'light'][Math.floor(i / m.hid)]
    : view.color === 'use' ? () => HEAT[theme.dark ? 'dark' : 'light'] : (i) => hues[m.region[i]];

  function curvedText(text, mid, r) {
    const w = [...text].map((c) => ctx.measureText(c).width), total = w.reduce((a, b) => a + b, 0);
    const down = Math.sin(mid) > 0; // along the bottom, turn it so it reads left to right
    let a = mid + (down ? 1 : -1) * total / 2 / r;
    [...text].forEach((c, k) => {
      const step = (down ? -1 : 1) * w[k] / r;
      ctx.save();
      ctx.translate(cx + r * Math.cos(a + step / 2), cy + r * Math.sin(a + step / 2));
      ctx.rotate(a + step / 2 + (down ? -1 : 1) * Math.PI / 2);
      ctx.fillText(c, 0, 0);
      ctx.restore();
      a += step;
    });
  }

  function drawRim() {
    ctx = base;
    const t = flat();
    if (stale) {
      drawn = 0;
      ctx.setTransform(sharp, 0, 0, sharp, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.lineCap = 'round'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      drawNames(t);
    }
    ctx.globalAlpha = 1; ctx.lineWidth = Math.max(1, TAU * RA / m.ctx * 0.62);
    m.sections.forEach((_, s) => {
      ctx.strokeStyle = hues[s]; ctx.beginPath();
      for (let k = drawn; k < rim.length; k++) if (rim[k] === s) { ctx.moveTo(...tick(k, 1)); ctx.lineTo(...tick(k, 8)); }
      ctx.stroke();
    });
    drawn = rim.length; stale = false;
    ctx = moving2d;
  }

  function drawNames(t) {

    // region names around the disc, layer names beside the plates
    if (t < 1) {
      ctx.font = `600 ${W < 420 ? 11 : 12}px 'Schibsted Grotesk', sans-serif`;
      arcs.forEach((a, r) => {
        ctx.globalAlpha = (1 - t) * (focus < 0 || focus === r ? 1 : 0.25);
        ctx.strokeStyle = hues[r]; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(cx, cy, RA + 6, a.from, a.to); ctx.stroke();
        ctx.fillStyle = theme.ink;
        curvedText(on.name(r), a.mid, RA + 16);
      });
    }
    if (t > 0) {
      ctx.globalAlpha = t; ctx.textAlign = 'left'; ctx.fillStyle = theme.ink;
      ctx.font = "500 12px 'Schibsted Grotesk', sans-serif";
      for (let l = 0; l < m.layers; l++) ctx.fillText(`Layer ${l + 1}`, cx + RB + 10, cy + ((m.layers - 1) / 2 - l) * STEP * RB + lift);
    }

    // the track that every token so far is marked on, coloured by the part of the page it belongs to
    ctx.globalAlpha = 0.18; ctx.strokeStyle = theme.ink; ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 0; k <= 96; k++) ctx.lineTo(...tick(k * m.ctx / 96, 0));
    ctx.stroke();
  }

  function drawLines() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.lineCap = 'round';
    const t = flat();
    const mark = hoverTick >= 0 ? hoverTick : at;
    ctx.strokeStyle = theme.ink;
    if (mark >= 0) { ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(...tick(mark, 0)); ctx.lineTo(...tick(mark, 14)); ctx.stroke(); }

    // what it is looking back at
    ctx.lineWidth = 1;
    for (const c of chords) {
      const [x1, y1] = tick(c.from, 0), [x2, y2] = tick(c.to, 0);
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const px = (cx + (mx - cx) * 0.5) * (1 - t) + mx * t, py = (cy + (my - cy) * 0.5) * (1 - t) + (my - Math.min(90, Math.abs(x1 - x2) * 0.35)) * t;
      ctx.globalAlpha = c.a * 0.75;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(px, py, x2, y2); ctx.stroke();
    }

    // the strongest paths through the network
    const hue = colors();
    if (theme.dark) ctx.globalCompositeOperation = 'lighter';
    for (const w of wires) {
      // In the disc: from the hole in the middle out to the rim. In the stack:
      // from the strip at the bottom up to the word at the top.
      let [x2, y2] = w.j === OUT ? (t > 0.5 ? [cx, 40] : tick(w.at, 0)) : spot(w.j);
      let [x1, y1] = w.i === IN ? (t > 0.5 ? tick(w.at, 8) : [cx, cy]) : spot(w.i);
      if (w.i === IN && t <= 0.5) { const q = RA * m.hole * 0.9 / Math.hypot(x2 - cx, y2 - cy); x1 = cx + (x2 - cx) * q; y1 = cy + (y2 - cy) * q; }
      ctx.strokeStyle = w.j === OUT ? hue(w.i) : hue(w.j);
      ctx.globalAlpha = w.a * (theme.dark ? 0.85 : 0.7); ctx.lineWidth = 0.6 + 1.3 * w.s;
      const bend = 0.16 * ((w.i + w.j) % 2 ? 1 : -1);
      ctx.beginPath(); ctx.moveTo(x1, y1);
      ctx.quadraticCurveTo((x1 + x2) / 2 - (y2 - y1) * bend * (1 - t), (y1 + y2) / 2 + (x2 - x1) * bend * (1 - t), x2, y2);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';

    if (armed && mouse && !mouse.mark) {
      ctx.globalAlpha = 0.9; ctx.lineWidth = 1.5; ctx.strokeStyle = theme.ink;
      ctx.beginPath(); ctx.ellipse(mouse.x, mouse.y, brush * (RA * (1 - t) + RB * 1.4 * t), brush * (RA * (1 - t) + RB * 1.4 * SQUASH * t), 0, 0, TAU); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function drawCells() {
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 64, N / 64, gl.RGBA, gl.UNSIGNED_BYTE, state);
    const key = theme.dark ? 'dark' : 'light';
    for (const name of ['cells', 'glow']) {
      const { prog, vao, u } = passes[name];
      gl.useProgram(prog); gl.bindVertexArray(vao);
      gl.uniform2f(u.halfSize, W / 2, H / 2);
      gl.uniform1f(u.RA, RA); gl.uniform1f(u.RB, RB); gl.uniform1f(u.lift, lift); gl.uniform1f(u.morph, morph);
      gl.uniform1i(u.hid, m.hid); gl.uniform1i(u.rows, m.layers);
      gl.uniform3fv(u.hues, hues.flatMap(unhex)); gl.uniform3fv(u.layerHues, LAYER_COLORS[key].flatMap(unhex)); gl.uniform3fv(u.heat, unhex(HEAT[key]));
      gl.uniform1i(u.mode, ['section', 'layer', 'use'].indexOf(view.color)); gl.uniform1i(u.focus, focus); gl.uniform1f(u.dark, theme.dark ? 1 : 0);
      if (name === 'cells') {
        gl.disable(gl.BLEND);
        gl.uniform3fv(u.paper, unhex(theme.paper)); gl.uniform3fv(u.ink, unhex(theme.ink));
        gl.drawArrays(gl.TRIANGLES, 0, count);
      } else {
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1f(u.size, Math.min(90, geo.gapA * RA * 5.5 * (1 - morph) + geo.gapB * RB * 2.6 * morph) * dpr);
        gl.drawArrays(gl.POINTS, 0, N);
      }
    }
  }

  // Draws until nothing is moving, then sleeps until something changes.
  let last = 0, awake = false;
  function wake() { dirty = true; if (!awake) { awake = true; last = performance.now(); requestAnimationFrame(frame); } }
  function redo() { stale = true; wake(); }
  function frame(now) {
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
    while (waiting.length && waiting[0].when <= now) {
      const { l, acts } = waiting.shift();
      for (let i = l * m.hid, e = i + m.hid; i < e; i++) target[i] = acts[i] / 255;
      dirty = true;
    }
    let moving = false;
    const keep = Math.exp(-dt * 6.5);
    for (let i = 0; i < N; i++) {
      let v = Math.max(target[i], still ? 0 : shown[i] * keep);
      if (v < 0.01) v = 0;
      if (v !== shown[i]) { shown[i] = v; moving = true; }
    }
    if (morph !== morphGoal) {
      morph = still ? morphGoal : morph + Math.sign(morphGoal - morph) * Math.min(dt / 0.9, Math.abs(morphGoal - morph));
      moving = stale = true;
    }
    const fade = (list) => list.filter((c) => c.hold || (c.a *= Math.exp(-dt * 8)) > 0.03);
    if (chords.length || wires.length) { const any = chords.concat(wires).some((c) => !c.hold); chords = fade(chords); wires = fade(wires); moving ||= any; }
    if (!moving && !dirty && !waiting.length) { awake = false; return; }
    requestAnimationFrame(frame);
    if (!moving && !dirty) return;
    dirty = false;
    for (let i = 0; i < N; i++) state[i * 4] = shown[i] * 255;
    if (!W) return;
    if (gl) drawCells();
    if (stale || drawn < rim.length) drawRim();
    drawLines();
  }

  // --------------------------------------------------------------- pointer

  function locate(e) {
    const b = el.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
    if (morphGoal) {
      if (py > H - 34) { const k = Math.floor((px - cx + reach() / 2) / reach() * m.ctx); return k >= 0 && k < m.ctx ? { mark: true, t: k } : null; }
      return { x: px, y: py };
    }
    const r = Math.hypot(px - cx, py - cy);
    if (r > RA + MARGIN) return null;
    if (r > RA + 20) return { mark: true, t: Math.floor(((Math.atan2(py - cy, px - cx) + Math.PI / 2 + TAU) % TAU) / TAU * m.ctx) };
    return { x: px, y: py };
  }
  function under(p) {
    const t = morphGoal, radius = brush * (t ? RB * 1.4 : RA), near = [];
    let best = -1, d = Infinity;
    for (let i = 0; i < N; i++) {
      const [x, y] = spot(i), q = (x - p.x) ** 2 + ((y - p.y) / (t ? SQUASH : 1)) ** 2;
      if (q < radius * radius) { near.push(i); if (q < d || t) { d = q; best = i; } }
    }
    // Plates overlap: only the one in front counts.
    return t ? near.filter((i) => Math.floor(i / m.hid) === Math.floor(best / m.hid)) : near;
  }
  let painting = false;

  function move(e) {
    mouse = locate(e); wake();
    const k = mouse?.mark && mouse.t < rim.length && !painting ? mouse.t : -1;
    if (k !== hoverTick) { hoverTick = k; on.tick(k); }
    if (mouse && !mouse.mark) {
      const list = under(mouse);
      painting ? on.paint(list) : on.cells(armed ? null : list);
    } else on.cells(null);
  }
  over.addEventListener('pointerdown', (e) => {
    const p = locate(e);
    if (armed && p && !p.mark) { painting = true; on.paintStart(); over.setPointerCapture(e.pointerId); e.preventDefault(); }
    move(e);
  });
  over.addEventListener('pointermove', move);
  const stop = () => { if (painting) { painting = false; on.painted(); } };
  over.addEventListener('pointerup', stop);
  over.addEventListener('pointercancel', stop);
  over.addEventListener('pointerleave', () => { mouse = null; wake(); if (hoverTick >= 0) { hoverTick = -1; on.tick(-1); } on.cells(null); });

  document.fonts?.ready.then(redo);

  return {
    hole: () => RA * m.hole * 2 - 14, // width of the gap in the middle, in pixels
    // Light the cells up for token `t`. `spread` is how long the wave takes to
    // cross the network, in milliseconds; `hold` keeps the lines up.
    fire(t, token, { spread = 0, hold = false } = {}) {
      at = t;
      waiting.length = 0;
      const now = performance.now();
      for (let l = 0; l < m.layers; l++) waiting.push({ l, acts: token.acts, when: now + (still ? 0 : l * spread / m.layers) });
      chords = chords.filter((c) => !c.hold && !hold); wires = wires.filter((c) => !c.hold && !hold);
      if (view.lines === 'memory' || view.lines === 'both') for (let h = 0; h < token.attn.length; h += 2) {
        const to = token.attn[h] - 1, w = token.attn[h + 1]; // position 0 is the start mark
        if (to >= 0 && w > 0.3 && t - to > 3) chords.push({ from: t, to, a: 0.15 + 0.45 * w, hold });
      }
      if (view.lines === 'signal' || view.lines === 'both') for (let k = 0; k < token.wires.length; k += 3) {
        const s = token.wires[k + 2] / 255;
        wires.push({ i: token.wires[k], j: token.wires[k + 1], s, a: 0.25 + 0.75 * s, at: t, hold });
      }
      // The oldest are nearly gone, and drawing them all is most of the work.
      if (wires.length > 260) wires = wires.slice(-260);
      if (chords.length > 120) chords = chords.slice(-120);
      wake();
    },
    rest() { waiting.length = 0; target.fill(0); at = -1; chords = []; wires = []; wake(); },
    rim(list) { if (list !== rim) stale = true; rim = list; wake(); },
    focus(r) { focus = r; redo(); },
    flags(silence, drive) { for (let i = 0; i < N; i++) state[i * 4 + 2] = silence[i] ? 1 : drive[i] ? 2 : 0; wake(); },
    heat(use) {
      let max = 1; for (let i = 0; i < N; i++) if (use[i] > max) max = use[i];
      for (let i = 0; i < N; i++) state[i * 4 + 3] = 255 * Math.sqrt(use[i] / max);
      wake();
    },
    theme(t) { theme = t; hues = REGION_COLORS[t.dark ? 'dark' : 'light']; redo(); return hues; },
    view(v) { view = v; morphGoal = v.shape === 'layers' ? 1 : 0; el.classList.toggle('stacked', !!morphGoal); redo(); },
    brush(on, size) { armed = on; brush = size; wake(); over.style.touchAction = on ? 'none' : 'pan-y'; over.style.cursor = on ? 'crosshair' : 'default'; },
  };
}
