// The network itself: a small transformer, run in plain JavaScript one token
// at a time. No imports and no DOM, so it works in a worker and in Node.

export function readWeights(manifest, buffer) {
  const out = {};
  let at = 0;
  for (const { name, shape: [rows, cols] } of manifest.tensors) {
    const scale = new Float32Array(buffer, at, rows);
    const q = new Int8Array(buffer, at + rows * 4, rows * cols);
    const w = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) w[r * cols + c] = q[r * cols + c] * scale[r];
    out[name] = w;
    at += rows * 4 + rows * cols;
    at += (4 - (at % 4)) % 4;
  }
  return out;
}

// Small fast seeded random numbers in (0, 1).
export function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296;
  };
}

// Part-way between two sets of weights, then shaken by `noise` (relative to
// how big each tensor's weights already are).
export function mixWeights(a, b, t, noise = 0, seed = 1) {
  const out = {};
  const rnd = random(seed * 7919 + 17);
  for (const k in a) {
    const x = a[k], y = b[k], w = out[k] = new Float32Array(x.length);
    let ss = 0;
    for (let i = 0; i < w.length; i++) { w[i] = x[i] + (y[i] - x[i]) * t; ss += w[i] * w[i]; }
    if (!noise) continue;
    const size = noise * Math.sqrt(ss / w.length);
    for (let i = 0; i < w.length; i++) w[i] += size * Math.sqrt(-2 * Math.log(rnd())) * Math.cos(6.283185307 * rnd());
  }
  return out;
}

// The inner loops. All the network's numbers live in one block of memory, so
// that a few hundred bytes of WebAssembly (train/kernel.wat) can do the sums
// four at a time. Old browsers get the same thing in JavaScript, more slowly.
const KERNEL = 'AGFzbQEAAAABCgFgBn9/f39/fwACCAEBZQFtAgABAwMCAAAHEAIEZG90cwAABWJsZW5kAAEKxAMCqwICAX8EewJAA0AgA0UNAf0MAAAAAAAAAAAAAAAAAAAAACEH/QwAAAAAAAAAAAAAAAAAAAAAIQj9DAAAAAAAAAAAAAAAAAAAAAAhCf0MAAAAAAAAAAAAAAAAAAAAACEKQQAhBgNAIAcgACAGav0ABAAgASAGav0ABAD95gH95AEhByAIIAAgBmr9AAQQIAEgBmr9AAQQ/eYB/eQBIQggCSAAIAZq/QAEICABIAZq/QAEIP3mAf3kASEJIAogACAGav0ABDAgASAGav0ABDD95gH95AEhCiAGQcAAaiIGIAVJDQALIAcgCP3kASAJIAr95AH95AEhByACIAf9HwAgB/0fAZIgB/0fAiAH/R8DkpI4AgAgAkEEaiECIAAgBGohACADQQFrIQMMAAsLC5QBAwF/AXsBfwJAA0AgA0UNASABKgIAQwAAAABcBEAgAf0JAgAhB0EAIQYDQCACIAZqIQggCCAI/QAEACAHIAAgBmr9AAQA/eYB/eQB/QsEACAIIAj9AAQQIAcgACAGav0ABBD95gH95AH9CwQQIAZBIGoiBiAFSQ0ACwsgAUEEaiEBIAAgBGohACADQQFrIQMMAAsLCw==';

function kernels(floats) {
  const memory = new WebAssembly.Memory({ initial: Math.ceil(floats * 4 / 65536) + 1 });
  let at = 0;
  const room = (n) => { const a = new Float32Array(memory.buffer, at, n); at += Math.ceil(n / 16) * 64; return a; };
  try {
    const bytes = Uint8Array.from(atob(KERNEL), (c) => c.charCodeAt(0));
    const { dots, blend } = new WebAssembly.Instance(new WebAssembly.Module(bytes), { e: { m: memory } }).exports;
    return {
      room,
      dots: (out, w, wi, x, xi, rows, stride, n) => dots(w.byteOffset + wi * 4, x.byteOffset + xi * 4, out.byteOffset, rows, stride * 4, n * 4),
      blend: (out, oi, v, vi, a, rows, stride, n) => blend(v.byteOffset + vi * 4, a.byteOffset, out.byteOffset + oi * 4, rows, stride * 4, n * 4),
    };
  } catch {
    return {
      room,
      // out[r] = row r of w · x, where rows are `stride` apart and `n` long
      dots(out, w, wi, x, xi, rows, stride, n) {
        for (let r = 0; r < rows; r++) {
          let p = 0, q = 0, s = 0, t = 0;
          for (let i = wi + r * stride, j = xi, end = i + n; i < end; i += 4, j += 4) {
            p += w[i] * x[j]; q += w[i + 1] * x[j + 1]; s += w[i + 2] * x[j + 2]; t += w[i + 3] * x[j + 3];
          }
          out[r] = p + q + s + t;
        }
      },
      // out += a[r] * row r of v
      blend(out, oi, v, vi, a, rows, stride, n) {
        for (let r = 0; r < rows; r++) {
          const k = a[r];
          if (k) for (let i = 0, j = vi + r * stride; i < n; i++) out[oi + i] += k * v[j + i];
        }
      },
    };
  }
}

export class Net {
  constructor(m) {
    this.m = m;
    const { d, layers, heads, hid, ctx, vocab } = m;
    this.V = vocab.length;
    this.N = layers * hid;
    const sizes = m.tensors.map(({ shape: [r, c] }) => r * c);
    const k = this.kernel = kernels(sizes.reduce((a, b) => a + b + 16) + 2 * layers * ctx * d + this.V + 2 * ctx + 8 * d + 2 * hid + 200);
    this.w = Object.fromEntries(m.tensors.map(({ name }, i) => [name, k.room(sizes[i])]));
    this.K = Array.from({ length: layers }, () => k.room(ctx * d));
    this.Vv = Array.from({ length: layers }, () => k.room(ctx * d));
    const hd = d / heads;
    this.cos = new Float32Array(ctx * hd / 2);
    this.sin = new Float32Array(ctx * hd / 2);
    for (let t = 0; t < ctx; t++) for (let i = 0; i < hd / 2; i++) {
      const f = t * 10000 ** (-(2 * i) / hd);
      this.cos[t * hd / 2 + i] = Math.cos(f);
      this.sin[t * hd / 2 + i] = Math.sin(f);
    }
    this.acts = new Float32Array(this.N);
    this.logits = k.room(this.V);
    this.attn = new Float32Array(layers * heads * 2); // strongest look-back of each head: position, weight
    this.silence = new Uint8Array(this.N); // 1 = this neuron's output is cut
    this.drive = new Float32Array(this.N); // extra current into this neuron
    this.x = k.room(d); this.n = k.room(d);
    this.qkv = k.room(3 * d); this.mix = k.room(d); this.out = k.room(d);
    this.pre = k.room(hid);
    this.score = k.room(ctx);
    this.sorted = new Float32Array(hid);
    this.pos = 0;
    this.tune();
  }

  // How the network runs, as opposed to what it knows. `firing`: neurons
  // allowed to fire per layer. `memory`: how many tokens back it can look.
  // `attention` and `layers` scale how much each part contributes.
  tune({ firing = this.m.topk, memory = Infinity, attention = 1, layers = [] } = {}) {
    this.firing = Math.min(this.m.hid, Math.max(1, firing));
    this.memory = memory || Infinity;
    this.attention = attention;
    this.gain = Array.from({ length: this.m.layers }, (_, l) => layers[l] ?? 1);
  }

  setWeights(w) {
    const { d, layers, hid } = this.m;
    for (const name in w) this.w[name].set(w[name]);
    this.down = []; this.block = [];
    for (let l = 0; l < layers; l++) {
      const p = `blocks.${l}.`, a = w[p + 'down.weight'], t = this.w[p + 'down.weight'];
      // Stored turned on its side, because only a few of its rows are needed at a time.
      for (let r = 0; r < d; r++) for (let c = 0; c < hid; c++) t[c * d + r] = a[r * hid + c];
      this.down.push(t);
      this.block.push({ n1: this.w[p + 'n1.g'], qkv: this.w[p + 'qkv.weight'], o: this.w[p + 'o.weight'], n2: this.w[p + 'n2.g'], up: this.w[p + 'up.weight'], bias: this.w[p + 'up.bias'] });
    }
  }

  // x -> normalised copy in this.n
  norm(g) {
    const { x, n } = this, D = x.length;
    let s = 0;
    for (let i = 0; i < D; i++) s += x[i] * x[i];
    s = 1 / Math.sqrt(s / D + 1e-6);
    for (let i = 0; i < D; i++) n[i] = x[i] * s * g[i];
  }

  // Reads one token; leaves the scores for the next one in this.logits.
  step(token) {
    const { m, w, x, n, qkv, mix, out, pre, score, kernel } = this;
    const { d, layers, heads, hid } = m, hd = d / heads, h2 = hd / 2;
    const t = this.pos++;
    const from = Math.max(0, t - this.memory + 1), topk = this.firing, look = this.attention;
    const emb = w['emb.weight'], rs = Math.sqrt(d);
    for (let i = 0; i < d; i++) x[i] = emb[token * d + i] * rs;

    for (let l = 0; l < layers; l++) {
      const B = this.block[l], K = this.K[l], Vv = this.Vv[l];
      // --- attention: look back over everything written so far
      this.norm(B.n1);
      kernel.dots(qkv, B.qkv, 0, n, 0, 3 * d, d, d);
      for (let h = 0; h < heads; h++) for (let i = 0; i < h2; i++) {
        const c = this.cos[t * h2 + i], s = this.sin[t * h2 + i];
        for (const base of [0, d]) {
          const j = base + h * hd + 2 * i, a = qkv[j], b = qkv[j + 1];
          qkv[j] = a * c - b * s; qkv[j + 1] = a * s + b * c;
        }
      }
      for (let i = 0; i < d; i++) { K[t * d + i] = qkv[d + i]; Vv[t * d + i] = qkv[2 * d + i]; }
      mix.fill(0);
      const inv = 1 / Math.sqrt(hd);
      for (let h = 0; h < heads; h++) {
        const o = h * hd;
        const seen = t - from + 1; // score[k] is for the token at from + k
        let top = -Infinity, sum = 0, best = 0;
        kernel.dots(score, K, from * d + o, qkv, o, seen, d, hd);
        for (let k = 0; k < seen; k++) if (score[k] > top) { top = score[k]; best = k; }
        for (let k = 0; k < seen; k++) sum += score[k] = Math.exp((score[k] - top) * inv);
        for (let k = 0; k < seen; k++) { const a = score[k] / sum; score[k] = a > 1e-6 ? a : 0; }
        kernel.blend(mix, o, Vv, from * d + o, score, seen, d, hd);
        this.attn[(l * heads + h) * 2] = from + best;
        this.attn[(l * heads + h) * 2 + 1] = 1 / sum;
      }
      kernel.dots(out, B.o, 0, mix, 0, d, d, d);
      for (let i = 0; i < d; i++) x[i] += look * out[i];

      // --- neurons: only the strongest few fire
      this.norm(B.n2);
      kernel.dots(pre, B.up, 0, n, 0, hid, d, d);
      for (let r = 0; r < hid; r++) {
        const s = pre[r] + B.bias[r] + this.drive[l * hid + r];
        pre[r] = s > 0 ? s : 0;
      }
      this.sorted.set(pre); this.sorted.sort();
      const cut = Math.max(1e-9, this.sorted[hid - topk]);
      const down = this.down[l];
      for (let r = 0; r < hid; r++) {
        const v = pre[r] >= cut && !this.silence[l * hid + r] ? pre[r] * this.gain[l] : 0;
        this.acts[l * hid + r] = pre[r] = v;
      }
      kernel.blend(x, 0, down, 0, pre, hid, d, d);
    }
    this.norm(w['nf.g']);
    kernel.dots(this.logits, emb, 0, n, 0, this.V, d, d);
  }

  // The strongest paths the last token took through the network, as
  // [from, to, strength 0-255] triples. 65535 is the input, 65534 the output.
  wires() {
    const { m, w, acts } = this, { d, layers, hid } = m;
    const best = [];
    for (let l = 0; l < layers; l++) {
      const list = [];
      for (let i = l * hid; i < (l + 1) * hid; i++) if (acts[i]) list.push([acts[i] / (m.peak[i] || 1), i]);
      best.push(list.sort((a, b) => b[0] - a[0]).slice(0, 7).map((p) => p[1]));
    }
    const out = [];
    const add = (pairs, n) => {
      pairs.sort((a, b) => b[2] - a[2]);
      const top = pairs[0]?.[2] || 1;
      for (const [i, j, s] of pairs.slice(0, n)) if (s > 0) out.push(i, j, Math.round(255 * s / top));
    };
    add(best[0].map((j) => [65535, j, acts[j]]), 5);
    for (let l = 0; l < layers - 1; l++) {
      const D = this.down[l], U = w[`blocks.${l + 1}.up.weight`], pairs = [];
      for (const i of best[l]) for (const j of best[l + 1]) {
        let s = 0; const a = (i - l * hid) * d, b = (j - (l + 1) * hid) * d;
        for (let c = 0; c < d; c++) s += D[a + c] * U[b + c];
        pairs.push([i, j, s * acts[i]]);
      }
      add(pairs, 9);
    }
    add(best[layers - 1].map((i) => [i, 65534, acts[i]]), 5);
    return Uint16Array.from(out);
  }

  // Picks the next token. The seed decides the dice; `temp` decides how much
  // they count. At temp 0 the dice don't count at all. `choices` limits it to
  // its few favourites, and `repeat` makes it avoid the words in `recent`.
  pick(seed, temp, { choices = 0, repeat = 0, recent = [] } = {}) {
    const { logits, V } = this;
    if (repeat) for (const i of recent) if (!/^[<{;-]/.test(this.m.vocab[i])) logits[i] -= repeat;
    let floor = -Infinity;
    if (choices > 0 && choices < V) floor = logits.slice().sort()[V - choices];
    let best = 0, top = -Infinity, second = -Infinity, max = -Infinity;
    const rnd = random(Math.imul(seed | 0, 2654435761) ^ Math.imul(this.pos, 40503));
    for (let i = 0; i < V; i++) {
      let s = temp > 0 ? logits[i] / temp - Math.log(-Math.log(rnd())) : logits[i];
      if (logits[i] < floor) s = -Infinity;
      if (s > top) { second = top; top = s; best = i; } else if (s > second) second = s;
      if (logits[i] > max) max = logits[i];
    }
    let sum = 0;
    for (let i = 0; i < V; i++) sum += Math.exp(logits[i] - max);
    const prob = (i) => Math.exp(logits[i] - max) / sum;
    const alts = [];
    for (let i = 0; i < V; i++) {
      if (i === best) continue;
      const p = prob(i);
      if (p >= 0.001) alts.push([i, p]);
    }
    alts.sort((a, b) => b[1] - a[1]);
    return { id: best, p: prob(best), alts: alts.slice(0, 5), margin: top - second };
  }
}
