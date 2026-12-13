// News Style Lab: talks to app/server.py. All text goes in via textContent (never innerHTML).
const $ = (sel) => document.querySelector(sel);
const COLORS = {
  'dailymail.co.uk': 'var(--o-dailymail)', 'mirror.co.uk': 'var(--o-mirror)', 'express.co.uk': 'var(--o-express)',
  'nypost.com': 'var(--o-nypost)', 'theguardian.com': 'var(--o-guardian)', 'usatoday.com': 'var(--o-usatoday)',
};
const TOPIC_NAMES = { politics: 'Politics', business: 'Business', science_tech: 'Science & tech',
  entertainment: 'Entertainment', sport: 'Sport', other: 'Other' };
const MAX_OUTLETS = 3;

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null));
  return node;
};

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  } : undefined);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join('; ') : data.detail;
    throw Object.assign(new Error(detail || `HTTP ${res.status}`), { status: res.status });
  }
  return data;
}

// ---- setup ------------------------------------------------------------------------------------
async function init() {
  const status = await api('/api/status');
  const pill = $('#status');
  pill.dataset.state = status.model;
  pill.textContent = status.model === 'online' ? `Model online · ${status.adapter}` : 'Model offline · showcase mode';

  $('#topic').append(...status.topics.map((t) => el('option', { value: t, textContent: TOPIC_NAMES[t] ?? t })));
  const box = $('#outlets');
  for (const [domain, name] of Object.entries(status.outlets)) {
    const input = el('input', { type: 'checkbox', name: 'outlets', value: domain });
    const chip = el('label', { className: 'chip' }, input, name);
    chip.style.setProperty('--c', COLORS[domain]);
    box.append(chip);
  }
  box.querySelectorAll('input').forEach((i, n) => { if (n === 0 || n === 4) i.checked = true; }); // Daily Mail + Guardian
  box.addEventListener('change', limitOutlets);
  limitOutlets();
  $('#form').addEventListener('submit', onGenerate);
  showSaved();
}

function limitOutlets() {
  const inputs = [...$('#outlets').querySelectorAll('input')];
  const full = inputs.filter((i) => i.checked).length >= MAX_OUTLETS;
  inputs.forEach((i) => { i.disabled = full && !i.checked; });
}

// ---- generate ---------------------------------------------------------------------------------
async function onGenerate(event) {
  event.preventDefault();
  const outlets = [...$('#outlets').querySelectorAll('input:checked')].map((i) => i.value);
  const notice = $('#notice');
  notice.hidden = true;
  if (!outlets.length) return showNotice('Pick at least one outlet.');
  const req = { headline: $('#headline').value.trim(), topic: $('#topic').value, outlets, base: $('#base').checked };

  setBusy(true);
  try {
    const data = await api('/api/generate', req);
    render({ headline: req.headline, topic: req.topic, base: req.base, adapter: data.adapter, articles: data.articles, fresh: true });
  } catch (err) {
    showNotice(err.status === 503 ? `${err.message}. Pick a saved story below instead.` : err.message);
  } finally {
    setBusy(false);
  }
}

function setBusy(on) {
  $('#busy').hidden = !on;
  $('#go').disabled = on;
  $('#go').textContent = on ? 'Generating…' : 'Generate';
}

function showNotice(text, info = false) {
  const n = $('#notice');
  n.textContent = text;
  n.classList.toggle('info', info);
  n.hidden = false;
}

async function showSaved() {
  const [showcase, history] = await Promise.all([api('/api/showcase'), api('/api/history')].map((p) => p.catch(() => [])));
  const fill = (list, items, empty) => {
    list.replaceChildren(...items.map((story) => {
      const b = el('button', { type: 'button', className: 'chip', textContent: story.headline });
      b.title = `${TOPIC_NAMES[story.topic] ?? story.topic} · ${story.articles.map((a) => a.name).join(', ')}`;
      b.addEventListener('click', () => { $('#notice').hidden = true; render(story); });
      return b;
    }));
    if (!items.length) list.append(el('p', { className: 'hint', textContent: empty }));
  };
  fill($('#showcase-list'), showcase, 'None yet (docs/app.md, section 3).');
  fill($('#history-list'), history, 'Stories you generate are saved here.');
}

// ---- render -----------------------------------------------------------------------------------
function render(story) {
  const cards = $('#articles');
  cards.replaceChildren();
  $('#dots').replaceChildren();
  $('#biases').replaceChildren();
  $('#compass').classList.toggle('inactive', story.topic !== 'politics');
  $('#compass-note').textContent = 'Analysing…';

  const done = story.articles.map((art, i) => {
    const color = COLORS[art.outlet];
    const body = el('div', { className: 'body', id: `body-${i}` }, art.text);
    const state = el('p', { className: 'analysis-state', textContent: 'Bias analysis running…' });
    const card = el('article', { className: 'card', id: `card-${i}` },
      el('header', {}, el('h3', { textContent: art.name })),
      el('p', { className: 'ai-label', textContent: `AI-generated in the style of ${art.name}. Not a real article.` }),
      el('p', { className: 'headline', textContent: story.headline }),
      body, state);
    card.style.setProperty('--c', color);
    cards.append(card);

    const analysis = art.analysis
      ? Promise.resolve(art.analysis)
      : api('/api/analyze', { article: art.text, outlet: art.outlet, topic: story.topic });
    return analysis.then((a) => {
      art.analysis = a;
      state.remove();
      highlight(body, art.text, a.biases, i);
      addBiases(art, a, i, color);
      addDot(art, a, color);
    }).catch((err) => {
      state.textContent = err.message;
      if (!$('#dots').childElementCount) $('#compass-note').textContent = 'Bias analysis unavailable (see the message under each article).';
    });
  });
  if (story.generated) showNotice(`Pre-generated on ${story.generated} with ${story.adapter}.`, true);
  else if (story.saved) showNotice(`Saved ${story.saved.replace('T', ' ')}${story.base ? ' · base model' : ''}.`, true);
  if (story.fresh) {
    Promise.allSettled(done).then(() => {
      const { fresh, ...keep } = story;
      return api('/api/history', keep);
    }).then(showSaved).catch((err) => console.warn('history not saved', err));
  }
}

function highlight(body, text, biases, i) {
  // Biases come with start/end offsets checked by the server; skip overlaps, keep order.
  const spans = biases.map((b, j) => ({ ...b, j })).sort((a, b) => a.start - b.start);
  const parts = [];
  let pos = 0;
  for (const s of spans) {
    if (s.start < pos) continue;
    parts.push(text.slice(pos, s.start));
    parts.push(el('mark', { id: `mark-${i}-${s.j}`, title: s.label, textContent: text.slice(s.start, s.end) }));
    pos = s.end;
  }
  parts.push(text.slice(pos));
  body.replaceChildren(...parts);
}

function addBiases(art, a, i, color) {
  const items = a.biases.map((b, j) => {
    const btn = el('button', { type: 'button' },
      el('span', { className: 'bias-label', textContent: `${b.label}: ` }),
      el('span', { className: 'bias-quote', textContent: `“${b.quote}”` }),
      el('span', { className: 'bias-why', textContent: b.why }));
    btn.addEventListener('click', () => {
      const mark = document.getElementById(`mark-${i}-${j}`);
      if (!mark) return;
      mark.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
      mark.classList.remove('flash');
      void mark.offsetWidth; // restart the animation
      mark.classList.add('flash');
    });
    return el('li', {}, btn);
  });
  const group = el('section', { className: 'bias-group' },
    el('h3', { textContent: art.name }),
    el('p', { className: 'summary', textContent: a.summary }),
    items.length ? el('ul', {}, ...items) : el('p', { className: 'hint', textContent: 'No quotable bias found.' }));
  group.style.setProperty('--c', color);
  $('#biases').append(group);
}

function addDot(art, a, color) {
  const note = $('#compass-note');
  if (!a.political) {
    if ($('#dots').childElementCount) return;
    $('#compass').classList.add('inactive');
    note.textContent = 'Not a political story: the compass does not apply. Style bias is listed below.';
    return;
  }
  note.textContent = 'Each dot is one article, placed by an LLM judge (Gemini) from its wording.';
  $('#compass').classList.remove('inactive');
  const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
  dot.setAttribute('cx', a.economic);
  dot.setAttribute('cy', -a.social); // authoritarian is up
  dot.setAttribute('r', 0.9);
  dot.setAttribute('class', 'dot');
  dot.style.fill = color;
  const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
  title.textContent = `${art.name}: economic ${a.economic}, social ${a.social}`;
  dot.append(title);
  $('#dots').append(dot);
}

init().catch((err) => showNotice(`Could not reach the app server: ${err.message}`));
