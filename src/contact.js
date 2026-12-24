// The email address stays on the server until the visitor passes its checks for
// bots (see api/email.mjs). Anything marked data-mail opens the box that runs them.

let email = '';
let token = '', asking = false, widget = null;
const dialog = document.querySelector('#mail');
const $ = (s) => dialog.querySelector(s);

// The résumé's email line: a button until the address is known, then a link.
export function mailLink() {
  const el = document.createElement(email ? 'a' : 'button');
  dress(el);
  return el;
}
function dress(el) {
  el.dataset.mail = '';
  if (email) { el.href = `mailto:${email}`; el.textContent = email; } else { el.type = 'button'; el.className = 'mail'; el.textContent = 'Show email'; }
}

function say(text) { $('.mail-note').textContent = text; }

const SORRY = 'The email check isn’t working right now. LinkedIn is the best way to reach me.';

// Loaded only when someone asks for the address, so the page itself stays free of them.
let guard;
const guarded = () => guard ??= /^(localhost|127\.)/.test(location.hostname) ? Promise.resolve() : import('./botid.js');
let script;
const cloudflare = () => script ??= new Promise((done, failed) => {
  const s = Object.assign(document.createElement('script'), { src: 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit', onload: done, onerror: () => { script = null; failed(); } });
  document.head.append(s);
});

async function turnstile(sitekey, note) {
  dialog.classList.add('turnstile');
  await cloudflare();
  if (widget !== null) window.turnstile.remove(widget);
  say(note);
  widget = window.turnstile.render($('.check'), {
    sitekey, action: 'email', size: 'flexible',
    theme: document.documentElement.style.colorScheme === 'light' ? 'light' : 'dark',
    callback: (t) => { token = t; answer(); },
    'error-callback': () => { say(SORRY); return true; },
  });
}

// Ask the server which check to show, and show it.
async function check(note = '') {
  token = '';
  $('.letters').replaceChildren();
  $('#letters').value = '';
  say(note || 'Loading…');
  try {
    const res = await fetch('/api/email', { cache: 'no-store' });
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    await guarded();
    if (data.turnstile) return await turnstile(data.turnstile, note);
    token = data.token;
    const img = new Image();
    img.alt = 'Five wobbly letters. If you can’t see them, message me on LinkedIn instead.';
    // As an image nothing in it can run, so it has to be told its colour.
    img.src = 'data:image/svg+xml,' + encodeURIComponent(data.picture.replace('currentColor', getComputedStyle(dialog).color));
    $('.letters').replaceChildren(img);
    say(note);
    $('#letters').focus();
  } catch {
    say(SORRY);
  }
}

async function answer() {
  if (!token || asking) return;
  asking = true;
  say('Checking…');
  try {
    const res = await fetch('/api/email', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token, answer: $('#letters').value }) });
    const data = await res.json();
    if (data.email) reveal(data.email);
    else if (data.error === 'bot') say('Something about this browser looked automated. Please message me on LinkedIn instead.');
    else if (data.error === 'unavailable') say(SORRY);
    else await check(dialog.classList.contains('turnstile') ? 'That didn’t go through. Try once more.' : data.error === 'wrong' ? 'Not quite. Try this one.' : 'That one ran out of time. Try this one.');
  } catch { say('That didn’t go through. Check your connection and try again.'); }
  asking = false;
}

function reveal(address) {
  email = address;
  dialog.classList.add('open');
  const a = $('.address');
  a.href = `mailto:${email}`; a.textContent = email;
  say('');
  // Everywhere on the page, including the copy that gets printed.
  for (const b of document.querySelectorAll('.site [data-mail]')) {
    const link = mailLink();
    if (b.dataset.t) link.dataset.t = b.dataset.t;
    b.replaceWith(link);
  }
  a.focus();
}

// GitHub Pages can't run the check, so there the button opens the copy that can.
const EMAIL_PAGE = 'https://portsite-nine-green.vercel.app/?email';
const elsewhere = location.hostname.endsWith('.github.io');
function ask() {
  if (elsewhere) return void window.open(EMAIL_PAGE, '_blank', 'noopener');
  dialog.showModal();
  if (!email) check();
}
document.addEventListener('click', (e) => { if (e.target.closest('button[data-mail]')) ask(); });
$('form').addEventListener('submit', (e) => { e.preventDefault(); answer(); });
$('#another').onclick = () => check();
$('#copy').onclick = async () => { try { await navigator.clipboard.writeText(email); say('Copied.'); } catch { say('Select the address to copy it.'); } };
for (const b of dialog.querySelectorAll('.close')) b.onclick = () => dialog.close();
dialog.addEventListener('click', (e) => { if (e.target === dialog) dialog.close(); });
document.documentElement.classList.add('mailable');
if (!elsewhere && new URLSearchParams(location.search).has('email')) ask();
