// Audiobook UI logic (no frameworks)
// Exposes a small global API used by the template: window.BookUI

function qs(id) { return document.getElementById(id); }

const root = document.getElementById('bookRoot');
const BOOK_ID = root?.dataset.bookId;
const MAX_CHUNK = parseInt(root?.dataset.maxChunk || "0", 10);

const player = qs('player');
const statusEl = qs('status');
const sectionEl = qs('section');
const textwrapEl = qs('textwrap');
const resultsEl = qs('results');

let currentChunk = 0;
let playing = false;
let prefetched = new Map(); // key -> blobUrl
let sections = []; // {idx,title,start_chunk,end_chunk}
let activeChunkEl = null;

function params() {
  return new URLSearchParams({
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
  const url = `/audiobook/${BOOK_ID}/chunk/${chunk}.wav?` + params().toString();
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const blob = await resp.blob();
  const blobUrl = URL.createObjectURL(blob);
  prefetched.set(key, blobUrl);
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
}

async function loadSectionText(secIdx, highlightChunk=null) {
  const data = await fetchJSON(`/audiobook/${BOOK_ID}/section/${secIdx}/chunks`);
  const chunks = data.chunks || [];
  textwrapEl.innerHTML = "";
  for (const c of chunks) {
    const div = document.createElement('div');
    div.className = 'chunk';
    div.dataset.chunk = String(c.chunk);
    div.innerHTML = `<div class="meta">chunk ${c.chunk}</div>` + (c.text || "");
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
});

qs('vol').addEventListener('input', () => { player.volume = parseFloat(qs('vol').value); });
player.volume = parseFloat(qs('vol').value);

async function playChunk(chunk) {
  const blobUrl = await fetchChunkWav(chunk);
  player.src = blobUrl;
  await player.play();
  statusEl.textContent = `Играю кусок ${chunk} / ${MAX_CHUNK}`;
  setActiveChunk(chunk);
  prefetchNext(chunk);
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
  const start = parseInt(sectionEl.value || "0", 10) || 0;
  const s = sections.find(x => x.start_chunk === start) || findSectionByChunk(start) || sections[0];
  if (s) {
    sectionEl.value = String(s.start_chunk);
    qs('startChunk').value = s.start_chunk;
    await loadSectionText(s.idx, s.start_chunk);
  }
}

init();

window.BookUI = { startPlay, stopPlay, doSearch };


