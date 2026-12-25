// The résumé's figures. The network only writes <img src=name>; what goes
// there is made here. train/bake.py uses this too, for the plain copy.

const NAMES = { style: 'Style', identity: 'Contact', profile: 'Profile', experience: 'Experience', projects: 'Projects', skills: 'Skills' };

function grove() {
  return `<img src="assets/grove/play.webp" width="1004" height="336" alt="GROVE in play: an archer in a pine forest, having just shot a stag.">
<figcaption>Hunting on Earth, the first of GROVE’s planets.</figcaption>
<a class="button play" href="https://sarkite.itch.io/grove-demo" target="_blank" rel="noopener">Play the demo in your browser</a>`;
}

// How long each takes on one document, on a scale where every step is ten times the last.
function speed() {
  const rows = [['SpeedTag', 'CPU, one thread', 1.31, '1.3 ms'], ['What it replaces', 'GPU', 2347, '2,347 ms']];
  const at = (ms) => (Math.log10(ms) / 4 * 100).toFixed(1); // from 1 ms to 10 s
  return `<div class="speed" role="img" aria-label="Time to label one document. SpeedTag on one CPU thread: 1.3 milliseconds. The GPU model it replaces: 2,347 milliseconds.">
${rows.map(([name, on, ms, text], k) => `<div class="lane${k ? '' : ' ours'}"><span>${name} <small>${on}</small></span><div class="track"><i style="left:${at(ms)}%"></i><b style="${at(ms) > 50 ? 'right' : 'left'}:calc(${at(ms) > 50 ? (100 - at(ms)).toFixed(1) : at(ms)}% + 12px)">${text}</b></div></div>`).join('\n')}
<div class="lane axis"><span></span><div class="track">${['1 ms', '10 ms', '100 ms', '1 s'].map((t, k) => `<small style="left:${k * 25}%">${t}</small>`).join('')}</div></div></div>
<figcaption>Time to label one document. Each gridline is ten times the last.</figcaption>`;
}

// What share of each section (across) goes wrong when one patch of neurons is silenced (down).
function lesion(m) {
  if (!m?.lesion) return '';
  return `<table class="lesion"><caption class="unseen">Share of words the network gets wrong, by section, with one section’s neurons silenced</caption>
<thead><tr><td></td>${m.sections.map((s, q) => `<th scope="col" style="--hue:var(--r${q})"><span>${NAMES[s]}</span></th>`).join('')}</tr></thead>
<tbody>${m.lesion.map((row, r) => `<tr style="--hue:var(--r${r})"><th scope="row"><span>${NAMES[m.sections[r]]}</span></th>${row.map((v) => `<td style="--v:${Math.min(1, v / 45).toFixed(2)}"${v >= 1 ? '' : ' class="fine"'}>${Math.round(v)}%</td>`).join('')}</tr>`).join('\n')}</tbody></table>
<figcaption>Each row silences one section’s neurons. Across is the share of each section’s words it then gets wrong, guessing one word at a time.</figcaption>`;
}

// Udacity's own pages, where anyone can check the certificates.
function certs() {
  const at = 'https://www.udacity.com/certificate/e/';
  return `<figcaption>Verify the certificates: ${[['Generative AI', 'cd97304f-7549-4512-bd80-a453eabb3364'], ['AI-Powered Software Engineer', '0e4a908a-e0a9-11f1-9893-1711bf7d27b1']]
    .map(([name, id]) => `<a href="${at}${id}" target="_blank" rel="noopener">${name}</a>`).join(', ')}</figcaption>`;
}

const FIGURES = { grove, speed, lesion, certs };
export const figure = (name, model) => (Object.hasOwn(FIGURES, name) ? FIGURES[name](model) : '');
