// Runs the network off the main thread. The page asks for a few tokens at a
// time ("more"), until it asks for a fresh start with new settings.
import { Net, readWeights, mixWeights } from './net.js';

let m, net, opts, run = 0, last, done, recent = [];
const loaded = new Map();

const snapshot = (i) => {
  if (!loaded.has(i)) {
    loaded.set(i, fetch(new URL(`../model/${m.snapshots[i]}?v=${m.version}`, import.meta.url)).then(async (r) => {
      if (!r.ok) throw new Error(`weights: ${r.status}`);
      return readWeights(m, await r.arrayBuffer());
    }).catch((e) => { loaded.delete(i); throw e; }));
  }
  return loaded.get(i);
};

let weightsKey = '';
async function weights({ age, noise, seed }) {
  const key = `${age}/${noise}/${noise ? seed : 0}`;
  if (key === weightsKey) return;
  const i = Math.min(Math.floor(age), m.snapshots.length - 1);
  const [a, b] = await Promise.all([snapshot(i), snapshot(Math.min(i + (age > i ? 1 : 0), m.snapshots.length - 1))]);
  net.setWeights(mixWeights(a, b, age - i, noise, seed));
  weightsKey = key;
}

function more(n) {
  const out = [];
  while (n-- > 0 && !done) {
    net.step(last);
    const { id, p, alts } = net.pick(opts.seed, opts.temp, { choices: opts.choices, repeat: opts.repeat, recent });
    recent.push(id); if (recent.length > 40) recent.shift();
    const acts = new Uint8Array(net.N);
    for (let i = 0; i < net.N; i++) if (net.acts[i]) acts[i] = Math.min(255, 255 * net.acts[i] / (m.peak[i] || 1));
    out.push({ id, p, alts, acts, attn: net.attn.slice(), wires: net.wires() });
    last = id;
    if (id === 1 || net.pos >= m.ctx - 1) done = true;
  }
  postMessage({ run, tokens: out, done }, out.map((t) => t.acts.buffer));
}

// Messages are handled strictly in order, even when one has to wait for weights.
let queue = Promise.resolve();
let latest = 0;
onmessage = ({ data }) => {
  if (data.run) latest = data.run;
  queue = queue.then(async () => {
    if (data.type === 'init') {
      m = data.model; net = new Net(m);
      loaded.set(m.snapshots.length - 1, Promise.resolve(readWeights(m, data.weights)));
    }
    if (data.cells) { net.silence.set(data.cells.silence); net.drive.set(data.cells.drive); }
    if (data.run && data.run !== latest) return; // already out of date
    if (data.type === 'start') {
      run = data.run; opts = data.opts;
      await weights(opts);
      net.tune(opts);
      net.pos = 0; last = 0; done = false; recent = [];
      more(data.n);
    }
    if (data.type === 'more' && data.run === run) more(data.n);
  }).catch((e) => postMessage({ error: String(e.message || e) }));
};
