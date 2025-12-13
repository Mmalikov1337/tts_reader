#!/usr/bin/env python3
"""
Local web UI for offline Silero TTS (no cloud APIs).

Run:
  python web.py
Then open:
  http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Union

from flask import Flask, Response, flash, redirect, render_template_string, request, send_file, url_for

import torch

import tts as tts_cli

# Optional parsers (installed via requirements.txt)
from bs4 import BeautifulSoup  # type: ignore
from ebooklib import epub  # type: ignore
from pypdf import PdfReader  # type: ignore


HTML = r"""
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Silero TTS (локально)</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
    .wrap { max-width: 920px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 24px; }
    .muted { color: #555; margin: 0 0 16px; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 16px; }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }
    label { display: block; font-size: 12px; color: #333; margin: 0 0 6px; }
    input[type="text"], input[type="number"], select, textarea {
      width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccc; border-radius: 10px;
      font-size: 14px;
    }
    textarea { min-height: 140px; resize: vertical; }
    .actions { display: flex; gap: 12px; align-items: center; margin-top: 12px; }
    button {
      padding: 10px 14px; border: 0; border-radius: 10px; cursor: pointer;
      background: #111827; color: #fff; font-size: 14px;
    }
    button.secondary { background: #e5e7eb; color: #111827; }
    .msg { margin: 12px 0 0; color: #b91c1c; }
    .ok { margin: 12px 0 0; color: #065f46; }
    .out { margin-top: 14px; }
    .small { font-size: 12px; color: #555; }
    .file { font-size: 13px; }
    .hr { height: 1px; background: #eee; margin: 16px 0; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Silero TTS (локально, офлайн)</h1>
    <p class="muted">Модель: <b>{{ model_id }}</b> • device: <b>{{ device }}</b> • репозиторий: <b>{{ repo_desc }}</b></p>

    <p class="muted">
      <a href="{{ url_for('index') }}">TTS</a> ·
      <a href="{{ url_for('audiobooks') }}">Аудиокниги</a>
    </p>

    <div class="card">
      <form action="{{ url_for('synthesize') }}" method="post" enctype="multipart/form-data">
        <label>Текст (или загрузите .txt ниже)</label>
        <textarea name="text" placeholder="Введите текст на русском...">{{ default_text }}</textarea>

        <div class="hr"></div>

        <div class="row">
          <div>
            <label>Голос</label>
            <select name="voice">
              {% for v in voices %}
                <option value="{{ v }}" {% if v == default_voice %}selected{% endif %}>{{ v }}</option>
              {% endfor %}
            </select>
          </div>
          <div>
            <label>Скорость</label>
            <input type="number" name="speed" step="0.05" value="{{ default_speed }}">
            <div class="small">Если модель не поддерживает speed, параметр будет проигнорирован.</div>
          </div>
          <div>
            <label>Sample rate</label>
            <select name="sample_rate">
              {% for sr in sample_rates %}
                <option value="{{ sr }}" {% if sr == default_sr %}selected{% endif %}>{{ sr }}</option>
              {% endfor %}
            </select>
          </div>
        </div>

        <div class="row" style="margin-top: 12px;">
          <div>
            <label>Устройство</label>
            <select name="device">
              {% for d in devices %}
                <option value="{{ d }}" {% if d == default_device %}selected{% endif %}>{{ d }}</option>
              {% endfor %}
            </select>
            <div class="small">Для GPU используйте <b>cuda</b> (если доступно).</div>
          </div>
          <div style="grid-column: span 2;">
            <label>Имя выходного файла</label>
            <input type="text" name="out_name" value="{{ default_out_name }}" placeholder="например: my_voice.wav">
            <div class="small">Файл будет сохранён в папку <code>web_outputs/</code>.</div>
          </div>
        </div>

        <div class="actions">
          <div>
            <label>Загрузка .txt (опционально)</label>
            <input class="file" type="file" name="text_file" accept=".txt,text/plain">
          </div>
          <div style="flex:1"></div>
          <button type="submit">Синтез</button>
          <button class="secondary" type="button" onclick="window.location='{{ url_for('index') }}'">Сброс</button>
        </div>
      </form>

      {% with messages = get_flashed_messages(with_categories=true) %}
        {% if messages %}
          {% for cat, msg in messages %}
            <div class="{{ 'ok' if cat == 'ok' else 'msg' }}">{{ msg }}</div>
          {% endfor %}
        {% endif %}
      {% endwith %}

      {% if output_url %}
        <div class="out">
          <div class="small">Результат:</div>
          <audio controls src="{{ output_url }}" style="width: 100%; margin-top: 8px;"></audio>
          <div style="margin-top: 8px;">
            <a href="{{ output_url }}">Скачать WAV</a>
          </div>
        </div>
      {% endif %}
    </div>
  </div>
</body>
</html>
"""

BOOKS_HTML = r"""
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Аудиокниги — Silero TTS</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
    .wrap { max-width: 980px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 24px; }
    .muted { color: #555; margin: 0 0 16px; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 16px; }
    label { display: block; font-size: 12px; color: #333; margin: 0 0 6px; }
    input[type="text"], input[type="number"], select, textarea {
      width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccc; border-radius: 10px;
      font-size: 14px;
    }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }
    .actions { display: flex; gap: 12px; align-items: center; margin-top: 12px; }
    button { padding: 10px 14px; border: 0; border-radius: 10px; cursor: pointer; background: #111827; color: #fff; font-size: 14px; }
    button.secondary { background: #e5e7eb; color: #111827; }
    .small { font-size: 12px; color: #555; }
    .msg { margin: 12px 0 0; color: #b91c1c; }
    .ok { margin: 12px 0 0; color: #065f46; }
    .list { margin-top: 14px; }
    .book { display:flex; justify-content:space-between; gap: 12px; padding: 10px; border: 1px solid #eee; border-radius: 10px; margin: 8px 0; }
    .book a { text-decoration: none; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Аудиокниги</h1>
    <p class="muted">
      <a href="{{ url_for('index') }}">TTS</a> ·
      <a href="{{ url_for('audiobooks') }}">Аудиокниги</a>
    </p>

    <div class="card">
      <form action="{{ url_for('audiobooks_upload') }}" method="post" enctype="multipart/form-data">
        <label>Загрузить книгу (epub / fb2 / pdf)</label>
        <input type="file" name="book_file" accept=".epub,.fb2,.pdf,application/pdf" required>
        <div class="actions">
          <button type="submit">Загрузить</button>
          <button class="secondary" type="button" onclick="window.location='{{ url_for('audiobooks') }}'">Обновить</button>
        </div>
        <div class="small" style="margin-top: 8px;">
          Озвучка идёт по кускам: можно выбрать позицию (кусок) и слушать дальше “в реальном времени”.
        </div>
      </form>

      {% with messages = get_flashed_messages(with_categories=true) %}
        {% if messages %}
          {% for cat, msg in messages %}
            <div class="{{ 'ok' if cat == 'ok' else 'msg' }}">{{ msg }}</div>
          {% endfor %}
        {% endif %}
      {% endwith %}

      <div class="list">
        <div class="small">Книги:</div>
        {% if books %}
          {% for b in books %}
            <div class="book">
              <div>
                <div><b>{{ b.title }}</b></div>
                <div class="small">{{ b.filename }} • chunks: {{ b.chunks }} • {{ b.created_at }}</div>
              </div>
              <div style="display:flex; gap:10px; align-items:center;">
                <a href="{{ url_for('audiobook_view', book_id=b.id) }}">Открыть</a>
              </div>
            </div>
          {% endfor %}
        {% else %}
          <div class="small">Пока пусто.</div>
        {% endif %}
      </div>
    </div>
  </div>
</body>
</html>
"""

BOOK_VIEW_HTML = r"""
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ book.title }} — Аудиокнига</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
    .wrap { max-width: 980px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 22px; }
    .muted { color: #555; margin: 0 0 16px; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 16px; }
    label { display: block; font-size: 12px; color: #333; margin: 0 0 6px; }
    input[type="text"], input[type="number"], select, textarea {
      width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccc; border-radius: 10px;
      font-size: 14px;
    }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }
    .actions { display:flex; gap: 10px; align-items:center; flex-wrap: wrap; margin-top: 12px; }
    button { padding: 10px 14px; border: 0; border-radius: 10px; cursor: pointer; background: #111827; color: #fff; font-size: 14px; }
    button.secondary { background: #e5e7eb; color: #111827; }
    .small { font-size: 12px; color: #555; }
    .msg { margin: 12px 0 0; color: #b91c1c; }
    .ok { margin: 12px 0 0; color: #065f46; }
    .preview { margin-top: 12px; padding: 10px; border: 1px solid #eee; border-radius: 10px; background: #fafafa; white-space: pre-wrap; }
    .progress { font-size: 12px; color: #333; margin-top: 8px; }
    .textwrap { margin-top: 14px; border: 1px solid #eee; border-radius: 10px; padding: 10px; max-height: 55vh; overflow: auto; background: #fff; }
    .chunk { padding: 8px 10px; border-radius: 8px; cursor: pointer; }
    .chunk:hover { background: #f3f4f6; }
    .chunk.active { background: #dbeafe; outline: 1px solid #93c5fd; }
    .chunk .meta { font-size: 11px; color: #6b7280; margin-bottom: 4px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{{ book.title }}</h1>
    <p class="muted">
      <a href="{{ url_for('index') }}">TTS</a> ·
      <a href="{{ url_for('audiobooks') }}">Аудиокниги</a>
      <span class="small"> • разделов: {{ book.sections }} • chunks: {{ book.chunks }}</span>
    </p>

    <div class="card">
      <div class="row">
        <div style="grid-column: span 2;">
          <label>Раздел (глава/страница)</label>
          <select id="section"></select>
          <div class="small">Для PDF раздел = страница. Для EPUB/FB2 разделы соответствуют главам/секциям.</div>
        </div>
        <div>
          <label>Поиск по тексту</label>
          <input type="text" id="q" placeholder="например: заводскую пыль">
        </div>
      </div>

      <div class="row">
        <div>
          <label>Стартовая позиция (кусок)</label>
          <input type="number" id="startChunk" min="0" max="{{ book.chunks - 1 }}" value="0">
          <div class="small">Перемотка = выбрать номер куска.</div>
        </div>
        <div>
          <label>Голос</label>
          <select id="voice">
            {% for v in voices %}
              <option value="{{ v }}">{{ v }}</option>
            {% endfor %}
          </select>
        </div>
        <div>
          <label>Устройство</label>
          <select id="device">
            {% for d in devices %}
              <option value="{{ d }}" {% if d == default_device %}selected{% endif %}>{{ d }}</option>
            {% endfor %}
          </select>
        </div>
      </div>

      <div class="row" style="margin-top: 12px;">
        <div>
          <label>Скорость</label>
          <input type="number" id="speed" step="0.05" value="1.00">
        </div>
        <div>
          <label>Sample rate</label>
          <select id="sr">
            {% for sr in sample_rates %}
              <option value="{{ sr }}" {% if sr == 48000 %}selected{% endif %}>{{ sr }}</option>
            {% endfor %}
          </select>
        </div>
        <div>
          <label>Громкость</label>
          <input type="range" id="vol" min="0" max="1" step="0.01" value="1">
          <div class="small">Управляется прямо в браузере.</div>
        </div>
      </div>

      <div class="actions">
        <button onclick="startPlay()">▶ Слушать</button>
        <button class="secondary" onclick="stopPlay()">■ Стоп</button>
        <button class="secondary" onclick="loadPreview()">Показать текст текущего куска</button>
        <button class="secondary" onclick="doSearch()">Найти</button>
      </div>

      <audio id="player" controls style="width: 100%; margin-top: 10px;"></audio>
      <div class="progress" id="status"></div>
      <div class="small" style="margin-top: 10px;">Текст (клик по абзацу = перемотка/старт с него; активный абзац подсвечен):</div>
      <div class="textwrap" id="textwrap"></div>
      <div class="preview" id="preview" style="display:none;"></div>
      <div class="preview" id="results" style="display:none;"></div>

      {% with messages = get_flashed_messages(with_categories=true) %}
        {% if messages %}
          {% for cat, msg in messages %}
            <div class="{{ 'ok' if cat == 'ok' else 'msg' }}">{{ msg }}</div>
          {% endfor %}
        {% endif %}
      {% endwith %}
    </div>
  </div>

<script>
const bookId = "{{ book.id }}";
let currentChunk = 0;
let playing = false;
let prefetched = new Map(); // chunk -> blobUrl
let sections = []; // {idx,title,start_chunk}
let activeChunkEl = null;

const player = document.getElementById('player');
const statusEl = document.getElementById('status');
const previewEl = document.getElementById('preview');
const resultsEl = document.getElementById('results');
const sectionEl = document.getElementById('section');
const textwrapEl = document.getElementById('textwrap');
const volEl = document.getElementById('vol');
player.volume = parseFloat(volEl.value);
volEl.addEventListener('input', () => { player.volume = parseFloat(volEl.value); });

async function loadSections() {
  const resp = await fetch(`/audiobook/${bookId}/sections`);
  const data = await resp.json();
  sections = data.sections || [];
  sectionEl.innerHTML = "";
  for (const s of sections) {
    const opt = document.createElement('option');
    opt.value = String(s.start_chunk);
    opt.textContent = `${s.idx}: ${s.title}`;
    sectionEl.appendChild(opt);
  }
}

sectionEl.addEventListener('change', () => {
  const start = parseInt(sectionEl.value || "0", 10);
  document.getElementById('startChunk').value = start;
  loadSectionTextByChunk(start);
});

function params() {
  return new URLSearchParams({
    voice: document.getElementById('voice').value,
    speed: document.getElementById('speed').value,
    sample_rate: document.getElementById('sr').value,
    device: document.getElementById('device').value,
  });
}

async function fetchChunkWav(chunk) {
  const key = `${chunk}|${params().toString()}`;
  if (prefetched.has(key)) return prefetched.get(key);
  const url = `/audiobook/${bookId}/chunk/${chunk}.wav?` + params().toString();
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const blob = await resp.blob();
  const blobUrl = URL.createObjectURL(blob);
  prefetched.set(key, blobUrl);
  return blobUrl;
}

async function prefetchNext(chunk) {
  const next = chunk + 1;
  if (next >= {{ book.chunks }}) return;
  try { await fetchChunkWav(next); } catch (e) {}
}

function findSectionByChunk(chunk) {
  for (const s of sections) {
    const start = s.start_chunk;
    const end = s.end_chunk;
    if (chunk >= start && chunk <= end) return s;
  }
  return null;
}

function setActiveChunk(chunk) {
  const el = document.querySelector(`.chunk[data-chunk='${chunk}']`);
  if (!el) {
    const s = findSectionByChunk(chunk);
    if (s) {
      sectionEl.value = String(s.start_chunk);
      loadSectionTextByChunk(s.start_chunk, chunk);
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

async function loadSectionTextByChunk(startChunk, highlightChunk=null) {
  // Determine section index from startChunk
  const s = sections.find(x => x.start_chunk === startChunk) || findSectionByChunk(startChunk) || sections[0];
  if (!s) return;
  const resp = await fetch(`/audiobook/${bookId}/section/${s.idx}/chunks`);
  const data = await resp.json();
  const chunks = data.chunks || [];
  textwrapEl.innerHTML = "";
  for (const c of chunks) {
    const div = document.createElement('div');
    div.className = 'chunk';
    div.dataset.chunk = String(c.chunk);
    div.innerHTML = `<div class="meta">chunk ${c.chunk}</div>` + (c.text || "");
    div.onclick = async () => {
      const target = parseInt(div.dataset.chunk || "0", 10);
      document.getElementById('startChunk').value = target;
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

async function playChunk(chunk) {
  const blobUrl = await fetchChunkWav(chunk);
  player.src = blobUrl;
  await player.play();
  statusEl.textContent = `Играю кусок ${chunk} / {{ book.chunks - 1 }}`;
  setActiveChunk(chunk);
  prefetchNext(chunk);
}

async function startPlay() {
  playing = true;
  currentChunk = parseInt(document.getElementById('startChunk').value || "0", 10);
  previewEl.style.display = "none";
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
  if (currentChunk >= {{ book.chunks }}) {
    playing = false;
    statusEl.textContent = "Конец книги";
    return;
  }
  document.getElementById('startChunk').value = currentChunk;
  try {
    await playChunk(currentChunk);
  } catch (e) {
    playing = false;
    statusEl.textContent = "Ошибка загрузки следующего куска: " + e;
  }
});

async function loadPreview() {
  const chunk = parseInt(document.getElementById('startChunk').value || "0", 10);
  const resp = await fetch(`/audiobook/${bookId}/chunk/${chunk}.txt`);
  const data = await resp.json();
  previewEl.textContent = data.text || "";
  previewEl.style.display = "block";
  previewEl.scrollIntoView({behavior:'smooth', block:'center'});
}

async function doSearch() {
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  const resp = await fetch(`/audiobook/${bookId}/search?q=` + encodeURIComponent(q));
  const data = await resp.json();
  const items = data.results || [];
  let html = "";
  html += `<b>Результаты: ${items.length}</b>\n\n`;
  for (const it of items.slice(0, 50)) {
    const chunk = it.chunk;
    const sec = it.section_title || "";
    html += `— chunk ${chunk} • ${sec}\n${it.snippet}\n[Слушать отсюда]\n\n`;
  }
  resultsEl.textContent = html;
  resultsEl.style.display = "block";
  // Simple click-to-jump: detect clicks near "[Слушать отсюда]"
  resultsEl.onclick = (ev) => {
    const sel = window.getSelection();
    if (!sel) return;
  };
  // Also render clickable buttons using DOM for first 50
  resultsEl.innerHTML = "";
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
      document.getElementById('startChunk').value = it.chunk;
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

loadSections().then(() => {
  // Load text for first section initially
  const start = parseInt(sectionEl.value || "0", 10) || 0;
  loadSectionTextByChunk(start, start);
});
</script>
</body>
</html>
"""


def _build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local web UI for Silero TTS")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--device", default="cpu", help="cpu or cuda (if available)")
    p.add_argument("--repo-dir", default="", help="Path to local snakers4/silero-models clone (optional)")
    p.add_argument("--out-dir", default="web_outputs", help="Where to store generated wav files")
    p.add_argument("--language", default="ru")
    return p.parse_args()


def _choose_repo(repo_dir_arg: str) -> Union[str, Path]:
    if repo_dir_arg:
        return Path(repo_dir_arg)
    local_repo = Path(__file__).resolve().parent / "silero-models"
    if local_repo.exists() and local_repo.is_dir():
        return local_repo
    return "snakers4/silero-models"


def _safe_filename(name: str) -> str:
    """
    Keep it simple: allow letters/digits/_/./- and spaces (converted to _).
    """
    name = (name or "").strip()
    if not name:
        return ""
    name = name.replace(" ", "_")
    name = re.sub(r"[^0-9A-Za-zА-Яа-я_.-]+", "_", name)
    name = name.strip("._-")
    if not name:
        return ""
    if not name.lower().endswith(".wav"):
        name = f"{name}.wav"
    return name


def _voices_for(model, language: str) -> list[str]:
    voices = list(tts_cli._list_voices(model))  # noqa: SLF001
    if not voices:
        voices = tts_cli._default_voices(language)  # noqa: SLF001
    # Keep stable order
    seen = set()
    out: list[str] = []
    for v in voices:
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def create_app(args: argparse.Namespace) -> Flask:
    app = Flask(__name__)
    app.secret_key = "local-silero-tts"  # not a security boundary; local use

    repo_or_dir = _choose_repo(args.repo_dir)
    base_model, model_id = tts_cli._load_silero_tts(language=args.language, repo_or_dir=repo_or_dir)  # noqa: SLF001

    # Cache separate model instances per device (cpu/cuda). CUDA is optional/lazy.
    models: dict[str, torch.nn.Module] = {"cpu": base_model}
    try:
        if hasattr(models["cpu"], "to"):
            # Some Silero packaged models do in-place `.to()` and return None.
            models["cpu"].to("cpu")
    except Exception:
        pass
    voices = _voices_for(models["cpu"], args.language)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    sample_rates = [8000, 24000, 48000]
    default_sr = 48000
    devices = ["cpu", "cuda"]
    default_device = (args.device or "cpu").lower().strip()
    if default_device not in devices:
        default_device = "cpu"
    if default_device == "cuda" and not torch.cuda.is_available():
        default_device = "cpu"

    def repo_desc() -> str:
        return str(repo_or_dir)

    # Audiobook storage
    books_dir = Path("books")
    books_dir.mkdir(parents=True, exist_ok=True)

    def _book_dir(book_id: str) -> Path:
        d = books_dir / book_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _book_meta_path(book_id: str) -> Path:
        return _book_dir(book_id) / "meta.json"

    def _load_book_meta(book_id: str) -> dict:
        p = _book_meta_path(book_id)
        return json.loads(p.read_text(encoding="utf-8"))

    def _save_book_meta(book_id: str, meta: dict) -> None:
        p = _book_meta_path(book_id)
        p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _chunk_text(text: str, chunk_chars: int = 700) -> list[str]:
        # Normalize whitespace and split by paragraphs for better intonation.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        paras = [p.strip() for p in text.split("\n") if p.strip()]
        chunks: list[str] = []
        buf = ""
        for p in paras:
            if not buf:
                buf = p
            elif len(buf) + 1 + len(p) <= chunk_chars:
                buf = buf + " " + p
            else:
                chunks.append(tts_cli._normalize_text(buf))  # noqa: SLF001
                buf = p
        if buf:
            chunks.append(tts_cli._normalize_text(buf))  # noqa: SLF001
        # Fallback: if no paragraphs were detected, split by length
        if not chunks:
            s = tts_cli._normalize_text(text)  # noqa: SLF001
            for i in range(0, len(s), chunk_chars):
                chunks.append(s[i : i + chunk_chars])
        return [c for c in chunks if c]

    def _extract_sections_from_pdf(path: Path) -> list[dict]:
        reader = PdfReader(str(path))
        sections: list[dict] = []
        for i, page in enumerate(reader.pages):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            sections.append({"title": f"Страница {i+1}", "text": txt})
        return sections

    def _extract_sections_from_epub(path: Path) -> list[dict]:
        book = epub.read_epub(str(path))
        sections: list[dict] = []
        idx = 0
        for item in book.get_items():
            if item.get_type() == epub.ITEM_DOCUMENT:
                soup = BeautifulSoup(item.get_content(), "html.parser")
                # Heuristic: pick first heading/title.
                title = ""
                h = soup.find(["h1", "h2", "title"])
                if h:
                    title = tts_cli._normalize_text(h.get_text(" ").strip())  # noqa: SLF001
                if not title:
                    idx += 1
                    title = f"Глава {idx}"
                txt = soup.get_text("\n")
                sections.append({"title": title, "text": txt})
        return sections

    def _extract_sections_from_fb2(path: Path) -> list[dict]:
        # FB2 is XML. Use stdlib parser.
        import xml.etree.ElementTree as ET

        tree = ET.parse(str(path))
        root = tree.getroot()
        # Collect <section> nodes as chapters; fallback to full text.
        def _tag_ends(el, name: str) -> bool:
            t = el.tag
            return isinstance(t, str) and t.endswith(name)

        sections: list[dict] = []
        sec_idx = 0
        for sec in root.iter():
            if not _tag_ends(sec, "section"):
                continue
            sec_idx += 1
            # title
            title = f"Раздел {sec_idx}"
            for tnode in sec:
                if _tag_ends(tnode, "title"):
                    # title may have <p>
                    title_txt = " ".join((p.text or "").strip() for p in tnode.iter() if _tag_ends(p, "p"))
                    title_txt = tts_cli._normalize_text(title_txt)  # noqa: SLF001
                    if title_txt:
                        title = title_txt
                    break
            # paragraphs
            paras: list[str] = []
            for p in sec.iter():
                if _tag_ends(p, "p") and p.text and p.text.strip():
                    paras.append(p.text.strip())
            text = "\n".join(paras)
            if tts_cli._normalize_text(text):  # noqa: SLF001
                sections.append({"title": title, "text": text})

        if not sections:
            # Fallback: everything as one section
            texts: list[str] = []
            for el in root.iter():
                if _tag_ends(el, "p") and el.text and el.text.strip():
                    texts.append(el.text.strip())
            sections = [{"title": "Книга", "text": "\n".join(texts)}]
        return sections

    def _extract_book_sections(path: Path) -> list[dict]:
        ext = path.suffix.lower()
        if ext == ".pdf":
            return _extract_sections_from_pdf(path)
        if ext == ".epub":
            return _extract_sections_from_epub(path)
        if ext == ".fb2":
            return _extract_sections_from_fb2(path)
        raise ValueError(f"Unsupported format: {ext}")

    def _flatten_meta(meta: dict) -> tuple[list[str], list[dict]]:
        """
        Returns (flat_chunks, sections_list_with_start_chunk).
        Backward compatible: if meta has 'chunks', treat as single section.
        """
        if "sections" not in meta and "chunks" in meta:
            meta = {
                **meta,
                "sections": [{"title": meta.get("title", "Книга"), "chunks": meta.get("chunks", [])}],
            }
        sections_in = meta.get("sections", []) or []
        flat: list[str] = []
        sec_out: list[dict] = []
        for idx, s in enumerate(sections_in):
            start = len(flat)
            chunks = s.get("chunks", []) or []
            flat.extend(chunks)
            sec_out.append({"idx": idx, "title": s.get("title", f"Раздел {idx+1}"), "start_chunk": start, "chunks": len(chunks)})
        return flat, sec_out

    def _list_books() -> list[dict]:
        res: list[dict] = []
        for d in sorted(books_dir.glob("*")):
            if not d.is_dir():
                continue
            meta_path = d / "meta.json"
            if not meta_path.exists():
                continue
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                flat, sec = _flatten_meta(m)
                res.append(
                    {
                        "id": m.get("id", d.name),
                        "title": m.get("title", d.name),
                        "filename": m.get("filename", ""),
                        "chunks": len(flat),
                        "created_at": m.get("created_at", ""),
                    }
                )
            except Exception:
                continue
        return res

    def _get_model_for_device(requested: str) -> tuple[torch.nn.Module, str]:
        d = (requested or "cpu").lower().strip()
        # Allow "gpu" as alias for CUDA in the UI/form.
        if d == "gpu":
            d = "cuda"
        if d not in ("cpu", "cuda"):
            d = "cpu"
        if d == "cuda" and not torch.cuda.is_available():
            flash("CUDA/GPU недоступна в текущей установке PyTorch — использую CPU.", "err")
            d = "cpu"
        if d == "cpu":
            return models["cpu"], "cpu"

        if "cuda" not in models:
            try:
                m, _ = tts_cli._load_silero_tts(language=args.language, repo_or_dir=repo_or_dir)  # noqa: SLF001
                if hasattr(m, "to"):
                    m.to("cuda")
                # Safety: ensure we got a usable model
                if m is None or not hasattr(m, "apply_tts"):
                    raise RuntimeError("CUDA model is not usable (apply_tts missing).")
                models["cuda"] = m
            except Exception as e:
                flash(f"Не удалось включить CUDA — использую CPU: {e}", "err")
                return models["cpu"], "cpu"
        m = models.get("cuda")
        if m is None or not hasattr(m, "apply_tts"):
            flash("CUDA модель не готова — использую CPU.", "err")
            return models["cpu"], "cpu"
        return m, "cuda"

    @app.get("/")
    def index():
        return render_template_string(
            HTML,
            model_id=model_id,
            device=default_device,
            repo_desc=repo_desc(),
            voices=voices,
            sample_rates=sample_rates,
            devices=devices,
            default_voice=voices[0],
            default_speed="1.00",
            default_sr=default_sr,
            default_device=default_device,
            default_out_name="output.wav",
            default_text="Привет мир",
            output_url=None,
        )

    @app.get("/audiobooks")
    def audiobooks():
        return render_template_string(BOOKS_HTML, books=_list_books())

    @app.post("/audiobooks/upload")
    def audiobooks_upload():
        f = request.files.get("book_file")
        if not f or not f.filename:
            flash("Выберите файл книги.", "err")
            return redirect(url_for("audiobooks"))

        orig_name = Path(f.filename).name
        ext = Path(orig_name).suffix.lower()
        if ext not in (".epub", ".fb2", ".pdf"):
            flash("Поддерживаются только epub/fb2/pdf.", "err")
            return redirect(url_for("audiobooks"))

        book_id = uuid.uuid4().hex
        bdir = _book_dir(book_id)
        raw_path = bdir / f"book{ext}"
        f.save(raw_path)

        try:
            secs = _extract_book_sections(raw_path)
            sections_out: list[dict] = []
            for s in secs:
                title = s.get("title", "Раздел")
                txt = s.get("text", "")
                chunks = _chunk_text(txt, chunk_chars=700)
                if chunks:
                    sections_out.append({"title": title, "chunks": chunks})
            if not sections_out:
                raise RuntimeError("Empty book text after extraction.")
        except Exception as e:
            flash(f"Не удалось разобрать книгу: {e}", "err")
            return redirect(url_for("audiobooks"))

        title = Path(orig_name).stem
        meta = {
            "id": book_id,
            "title": title,
            "filename": orig_name,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sections": sections_out,
        }
        _save_book_meta(book_id, meta)
        flat, _ = _flatten_meta(meta)
        flash(f"Загружено: {orig_name} (chunks: {len(flat)})", "ok")
        return redirect(url_for("audiobook_view", book_id=book_id))

    @app.get("/audiobook/<book_id>")
    def audiobook_view(book_id: str):
        try:
            meta = _load_book_meta(book_id)
        except Exception:
            return Response("Not found", status=404)
        flat, sec = _flatten_meta(meta)
        book = {"id": meta["id"], "title": meta.get("title", meta["id"]), "chunks": len(flat), "sections": len(sec)}
        return render_template_string(
            BOOK_VIEW_HTML,
            book=book,
            voices=voices,
            devices=devices,
            default_device=default_device,
            sample_rates=sample_rates,
        )

    @app.get("/audiobook/<book_id>/sections")
    def audiobook_sections(book_id: str):
        meta = _load_book_meta(book_id)
        _, sec = _flatten_meta(meta)
        sections = []
        for s in sec:
            start = s["start_chunk"]
            end = max(start, start + s["chunks"] - 1)
            sections.append({"idx": s["idx"], "title": s["title"], "start_chunk": start, "end_chunk": end})
        return Response(json.dumps({"sections": sections}, ensure_ascii=False), mimetype="application/json")

    @app.get("/audiobook/<book_id>/section/<int:sec_idx>/chunks")
    def audiobook_section_chunks(book_id: str, sec_idx: int):
        meta = _load_book_meta(book_id)
        flat, sec = _flatten_meta(meta)
        if sec_idx < 0 or sec_idx >= len(sec):
            return Response("Not found", status=404)
        s = sec[sec_idx]
        start = s["start_chunk"]
        end = start + s["chunks"]
        chunks_out = [{"chunk": i, "text": flat[i]} for i in range(start, min(end, len(flat)))]
        return Response(json.dumps({"chunks": chunks_out}, ensure_ascii=False), mimetype="application/json")

    @app.get("/audiobook/<book_id>/search")
    def audiobook_search(book_id: str):
        q = (request.args.get("q") or "").strip()
        if not q:
            return Response(json.dumps({"results": []}, ensure_ascii=False), mimetype="application/json")
        meta = _load_book_meta(book_id)
        flat, sec = _flatten_meta(meta)
        ql = q.lower()
        results: list[dict] = []
        # Build quick lookup: chunk -> section title
        sec_by_chunk: list[str] = [""] * len(flat)
        for s in sec:
            start = s["start_chunk"]
            end = start + s["chunks"]
            for i in range(start, min(end, len(flat))):
                sec_by_chunk[i] = s["title"]
        for i, t in enumerate(flat):
            tl = t.lower()
            pos = tl.find(ql)
            if pos == -1:
                continue
            a = max(0, pos - 80)
            b = min(len(t), pos + len(q) + 120)
            snippet = t[a:b]
            results.append({"chunk": i, "section_title": sec_by_chunk[i], "snippet": snippet})
            if len(results) >= 200:
                break
        return Response(json.dumps({"results": results}, ensure_ascii=False), mimetype="application/json")

    @app.get("/audiobook/<book_id>/chunk/<int:chunk_idx>.txt")
    def audiobook_chunk_text(book_id: str, chunk_idx: int):
        meta = _load_book_meta(book_id)
        flat, sec = _flatten_meta(meta)
        if chunk_idx < 0 or chunk_idx >= len(flat):
            return Response("Not found", status=404)
        section_title = ""
        for s in sec:
            if s["start_chunk"] <= chunk_idx < s["start_chunk"] + s["chunks"]:
                section_title = s["title"]
                break
        return Response(json.dumps({"text": flat[chunk_idx], "section_title": section_title}, ensure_ascii=False), mimetype="application/json")

    @app.get("/audiobook/<book_id>/chunk/<int:chunk_idx>.wav")
    def audiobook_chunk_wav(book_id: str, chunk_idx: int):
        meta = _load_book_meta(book_id)
        flat, _ = _flatten_meta(meta)
        if chunk_idx < 0 or chunk_idx >= len(flat):
            return Response("Not found", status=404)

        voice = (request.args.get("voice") or voices[0]).strip()
        device_req = (request.args.get("device") or default_device).strip()
        model, used_device = _get_model_for_device(device_req)
        if voice not in voices:
            voice = voices[0]

        try:
            speed = float(request.args.get("speed") or 1.0)
        except ValueError:
            speed = 1.0
        try:
            sr = int(request.args.get("sample_rate") or 48000)
        except ValueError:
            sr = 48000
        if sr not in sample_rates:
            sr = 48000

        cache_dir = _book_dir(book_id) / "audio_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = f"chunk{chunk_idx}_v{voice}_sr{sr}_sp{speed:.2f}_d{used_device}.wav"
        wav_path = cache_dir / key
        if wav_path.exists():
            return send_file(wav_path, mimetype="audio/wav", as_attachment=False, download_name=wav_path.name)

        text = flat[chunk_idx]
        kwargs = dict(text=text, speaker=voice, sample_rate=sr, put_accent=True, put_yo=True)
        if tts_cli._supports_speed(model.apply_tts):  # noqa: SLF001
            kwargs["speed"] = speed
        with torch.inference_mode():
            audio = model.apply_tts(**kwargs).to(device="cpu")
        tts_cli._write_wav_int16(wav_path, audio, sample_rate=sr)  # noqa: SLF001
        return send_file(wav_path, mimetype="audio/wav", as_attachment=False, download_name=wav_path.name)

    def _get_text_from_request() -> str:
        text = request.form.get("text", "") or ""
        text = tts_cli._normalize_text(text)  # noqa: SLF001

        f = request.files.get("text_file")
        if f and f.filename:
            raw = f.read()
            try:
                file_text = raw.decode("utf-8")
            except UnicodeDecodeError:
                file_text = raw.decode("cp1251", errors="replace")
            file_text = tts_cli._normalize_text(file_text)  # noqa: SLF001
            if file_text:
                return file_text
        return text

    @app.post("/synthesize")
    def synthesize():
        text = _get_text_from_request()
        if not text:
            flash("Введите текст или загрузите txt-файл.", "err")
            return redirect(url_for("index"))

        requested_device = (request.form.get("device") or default_device).strip()
        model, used_device = _get_model_for_device(requested_device)
        if model is None or not hasattr(model, "apply_tts"):
            flash("Внутренняя ошибка: модель не загружена. Попробуйте выбрать CPU.", "err")
            return redirect(url_for("index"))

        voice = (request.form.get("voice") or voices[0]).strip()
        if voice not in voices:
            flash("Неизвестный голос. Обновите страницу и выберите из списка.", "err")
            return redirect(url_for("index"))

        try:
            speed = float(request.form.get("speed") or 1.0)
        except ValueError:
            speed = 1.0

        try:
            sr = int(request.form.get("sample_rate") or default_sr)
        except ValueError:
            sr = default_sr
        if sr not in sample_rates:
            sr = default_sr

        kwargs = dict(
            text=text,
            speaker=voice,
            sample_rate=sr,
            put_accent=True,
            put_yo=True,
        )
        if tts_cli._supports_speed(model.apply_tts):  # noqa: SLF001
            kwargs["speed"] = speed

        try:
            with torch.inference_mode():
                audio = model.apply_tts(**kwargs).to(device="cpu")
        except Exception as e:
            flash(f"Ошибка синтеза: {e}", "err")
            return redirect(url_for("index"))

        out_name = _safe_filename(request.form.get("out_name", "output.wav"))
        file_id = uuid.uuid4().hex
        out_path = out_dir / out_name
        if out_path.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = out_dir / f"{ts}_{out_name[:-4]}_{file_id}.wav"
        tts_cli._write_wav_int16(out_path, audio, sample_rate=sr)  # noqa: SLF001
        outputs[file_id] = out_path

        flash(f"Готово: {out_path.name}", "ok")
        output_url = url_for("download", file_id=file_id, _external=False)

        return render_template_string(
            HTML,
            model_id=model_id,
            device=used_device,
            repo_desc=repo_desc(),
            voices=voices,
            sample_rates=sample_rates,
            devices=devices,
            default_voice=voice,
            default_speed=f"{speed:.2f}",
            default_sr=sr,
            default_device=used_device,
            default_out_name=out_name or "output.wav",
            default_text=text,
            output_url=output_url,
        )

    @app.get("/download/<file_id>")
    def download(file_id: str):
        path = outputs.get(file_id)
        if not path or not path.exists():
            return Response("Not found", status=404)
        return send_file(path, mimetype="audio/wav", as_attachment=False, download_name=path.name)

    return app


def main() -> int:
    args = _build_args()
    app = create_app(args)
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


