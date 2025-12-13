// Audiobook UI logic (no frameworks)
// Exposes a small global API used by the template: window.BookUI

function qs(id) { return document.getElementById(id); }

const root = document.getElementById('bookRoot');
const BOOK_ID = root?.dataset.bookId;
const MAX_CHUNK = parseInt(root?.dataset.maxChunk || "0", 10);
const STATE_KEY = BOOK_ID ? `book_state_${BOOK_ID}` : null;

const player = qs('player');
const statusEl = qs('status');
const sectionEl = qs('section');
const textwrapEl = qs('textwrap');
const resultsEl = qs('results');
const modelEl = qs('model');

let currentChunk = 0;
let playing = false;
let prefetched = new Map(); // key -> blobUrl
let sections = []; // {idx,title,start_chunk,end_chunk}
let activeChunkEl = null;
// statusKey -> Map(chunk -> 'gray'|'yellow'|'green')
let statusByKey = new Map();

function statusKey() {
  return `${qs('model').value}|${qs('voice').value}|${qs('speed').value}|${qs('sr').value}|${qs('device').value}`;
}

function getStatusMap() {
  const k = statusKey();
  if (!statusByKey.has(k)) statusByKey.set(k, new Map());
  return statusByKey.get(k);
}

function loadState() {
  if (!STATE_KEY) return null;
  try {
    const raw = localStorage.getItem(STATE_KEY);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch (e) {
    return null;
  }
}

function saveState(patch) {
  if (!STATE_KEY) return;
  try {
    const cur = loadState() || {};
    const next = Object.assign({}, cur, patch, { updated_at: Date.now() });
    localStorage.setItem(STATE_KEY, JSON.stringify(next));
  } catch (e) {}
}

function params() {
  return new URLSearchParams({
    model: qs('model').value,
    voice: qs('voice').value,
    speed: qs('speed').value,
    sample_rate: qs('sr').value,
    device: qs('device').value,
  });
}

async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return await r.json();
}

async function fetchChunkWav(chunk) {
  const key = `${chunk}|${params().toString()}`;
  if (prefetched.has(key)) return prefetched.get(key);
  // Mark as in-progress
  setDotState(chunk, 'yellow');
  const url = `/audiobook/${BOOK_ID}/chunk/${chunk}.wav?` + params().toString();
  const resp = await fetch(url);
  if (!resp.ok) {
    setDotState(chunk, 'gray');
    throw new Error(`HTTP ${resp.status}`);
  }
  const blob = await resp.blob();
  const blobUrl = URL.createObjectURL(blob);
  prefetched.set(key, blobUrl);
  setDotState(chunk, 'green');
  return blobUrl;
}

async function prefetchNext(chunk) {
  const next = chunk + 1;
  if (next > MAX_CHUNK) return;
  try { await fetchChunkWav(next); } catch (e) {}
}

function findSectionByChunk(chunk) {
  for (const s of sections) {
    if (chunk >= s.start_chunk && chunk <= s.end_chunk) return s;
  }
  return null;
}

function setActiveChunk(chunk) {
  const el = document.querySelector(`.chunk[data-chunk='${chunk}']`);
  if (!el) {
    const s = findSectionByChunk(chunk);
    if (s) {
      sectionEl.value = String(s.start_chunk);
      loadSectionText(s.idx, chunk);
    }
    return;
  }
  if (activeChunkEl) activeChunkEl.classList.remove('active');
  activeChunkEl = el;
  activeChunkEl.classList.add('active');
  // Keep in view
  const rect = activeChunkEl.getBoundingClientRect();
  const wrapRect = textwrapEl.getBoundingClientRect();
  if (rect.top < wrapRect.top + 40 || rect.bottom > wrapRect.bottom - 40) {
    activeChunkEl.scrollIntoView({behavior:'smooth', block:'center'});
  }
  saveState({ chunk });
}

async function loadSectionText(secIdx, highlightChunk=null) {
  const data = await fetchJSON(`/audiobook/${BOOK_ID}/section/${secIdx}/chunks`);
  const chunks = data.chunks || [];
  // Load cached status from server for current params
  let cached = [];
  try {
    const st = await fetchJSON(`/audiobook/${BOOK_ID}/section/${secIdx}/status?` + params().toString());
    cached = st.cached || [];
  } catch (e) {}
  const sm = getStatusMap();
  for (const c of cached) sm.set(c, 'green');

  textwrapEl.innerHTML = "";
  for (const c of chunks) {
    const div = document.createElement('div');
    div.className = 'chunk';
    div.dataset.chunk = String(c.chunk);
    const state = sm.get(c.chunk) || 'gray';
    div.innerHTML = `<div class="meta"><span class="dot ${state}" data-dot="${c.chunk}"></span><span>chunk ${c.chunk}</span></div>` + (c.text || "");
    div.onclick = async () => {
      const target = parseInt(div.dataset.chunk || "0", 10);
      qs('startChunk').value = target;
      if (playing) {
        currentChunk = target;
        await playChunk(currentChunk);
      } else {
        await startPlay();
      }
    };
    textwrapEl.appendChild(div);
  }
  if (highlightChunk !== null) setActiveChunk(highlightChunk);
}

function setDotState(chunk, state) {
  const sm = getStatusMap();
  sm.set(chunk, state);
  const dot = document.querySelector(`.dot[data-dot='${chunk}']`);
  if (!dot) return;
  dot.classList.remove('gray', 'yellow', 'green');
  dot.classList.add(state);
}

async function loadSections() {
  const data = await fetchJSON(`/audiobook/${BOOK_ID}/sections`);
  sections = data.sections || [];
  sectionEl.innerHTML = "";
  for (const s of sections) {
    const opt = document.createElement('option');
    opt.value = String(s.start_chunk);
    opt.textContent = `${s.idx}: ${s.title}`;
    sectionEl.appendChild(opt);
  }
}

sectionEl?.addEventListener('change', async () => {
  const start = parseInt(sectionEl.value || "0", 10);
  qs('startChunk').value = start;
  const s = sections.find(x => x.start_chunk === start) || findSectionByChunk(start);
  if (s) await loadSectionText(s.idx, start);
  saveState({ chunk: start });
});

// Persist settings changes too (so reload restores your last choices).
['voice', 'speed', 'sr', 'device'].forEach((id) => {
  const el = qs(id);
  if (!el) return;
  el.addEventListener('change', () => {
    saveState({
      voice: qs('voice')?.value,
      speed: qs('speed')?.value,
      sample_rate: qs('sr')?.value,
      device: qs('device')?.value,
    });
  });
});

// Changing model requires reloading the page to refresh the available voices list.
modelEl?.addEventListener('change', () => {
  const m = modelEl.value;
  const url = new URL(window.location.href);
  url.searchParams.set('model', m);
  window.location.href = url.toString();
});

async function playChunk(chunk) {
  const blobUrl = await fetchChunkWav(chunk);
  player.src = blobUrl;
  await player.play();
  statusEl.textContent = `Играю кусок ${chunk} / ${MAX_CHUNK}`;
  setActiveChunk(chunk);
  prefetchNext(chunk);
  saveState({
    chunk,
    voice: qs('voice')?.value,
    speed: qs('speed')?.value,
    sample_rate: qs('sr')?.value,
    device: qs('device')?.value,
  });
}

async function startPlay() {
  playing = true;
  currentChunk = parseInt(qs('startChunk').value || "0", 10);
  resultsEl.style.display = "none";
  await playChunk(currentChunk);
}

function stopPlay() {
  playing = false;
  player.pause();
  statusEl.textContent = "Остановлено";
  saveState({ chunk: parseInt(qs('startChunk').value || "0", 10) });
}

player.addEventListener('ended', async () => {
  if (!playing) return;
  currentChunk += 1;
  if (currentChunk > MAX_CHUNK) {
    playing = false;
    statusEl.textContent = "Конец книги";
    return;
  }
  qs('startChunk').value = currentChunk;
  try {
    await playChunk(currentChunk);
  } catch (e) {
    playing = false;
    statusEl.textContent = "Ошибка: " + e;
  }
});

async function doSearch() {
  const q = qs('q').value.trim();
  if (!q) return;
  const data = await fetchJSON(`/audiobook/${BOOK_ID}/search?q=` + encodeURIComponent(q));
  const items = data.results || [];
  resultsEl.innerHTML = "";
  resultsEl.style.display = "block";

  const head = document.createElement('div');
  head.innerHTML = `<b>Результаты: ${items.length}</b>`;
  resultsEl.appendChild(head);

  for (const it of items.slice(0, 50)) {
    const row = document.createElement('div');
    row.style.marginTop = "10px";
    const btn = document.createElement('button');
    btn.className = "secondary";
    btn.textContent = `▶ с chunk ${it.chunk}`;
    btn.onclick = async () => {
      qs('startChunk').value = it.chunk;
      await startPlay();
    };
    const meta = document.createElement('div');
    meta.className = "small";
    meta.textContent = `chunk ${it.chunk}` + (it.section_title ? ` • ${it.section_title}` : "");
    const sn = document.createElement('div');
    sn.className = "preview";
    sn.textContent = it.snippet || "";
    row.appendChild(btn);
    row.appendChild(meta);
    row.appendChild(sn);
    resultsEl.appendChild(row);
  }
  resultsEl.scrollIntoView({behavior:'smooth', block:'start'});
}

async function init() {
  if (!BOOK_ID) return;
  await loadSections();
  const st = loadState() || {};

  // Restore settings
  if (st.voice) qs('voice').value = st.voice;
  if (st.speed) qs('speed').value = st.speed;
  if (st.sample_rate) qs('sr').value = String(st.sample_rate);
  if (st.device) qs('device').value = st.device;

  const savedChunk = Math.max(0, Math.min(MAX_CHUNK, parseInt(st.chunk ?? "0", 10) || 0));
  const s = findSectionByChunk(savedChunk) || sections[0];
  if (s) {
    sectionEl.value = String(s.start_chunk);
    qs('startChunk').value = savedChunk;
    await loadSectionText(s.idx, savedChunk);
    setActiveChunk(savedChunk);
  }
}

init();

window.BookUI = { startPlay, stopPlay, doSearch };

window.addEventListener('beforeunload', () => {
  try {
    saveState({ chunk: parseInt(qs('startChunk').value || "0", 10) });
  } catch (e) {}
});


