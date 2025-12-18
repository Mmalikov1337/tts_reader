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
import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Union

from flask import Flask, Response, flash, redirect, render_template, request, send_file, send_from_directory, url_for

import torch

import tts as tts_cli
import yaml

# Optional parsers (installed via requirements.txt)
from bs4 import BeautifulSoup  # type: ignore
try:
    # EbookLib versions differ: ITEM_DOCUMENT may live in ebooklib (top-level), not in ebooklib.epub.
    from ebooklib import ITEM_DOCUMENT, epub  # type: ignore
except Exception:  # pragma: no cover
    from ebooklib import epub  # type: ignore

    ITEM_DOCUMENT = getattr(epub, "ITEM_DOCUMENT", None)  # type: ignore
from pypdf import PdfReader  # type: ignore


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
    # Prefer eugene as default (requested)
    if "eugene" in out:
        out = ["eugene"] + [v for v in out if v != "eugene"]
    return out


def create_app(args: argparse.Namespace) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = "local-silero-tts"  # not a security boundary; local use

    def _log_tts_kwargs(context: str, model_key: str, device: str, kwargs: dict) -> None:
        """
        Optional debug logging for what we send into model.apply_tts().
        Enable with env var: TTS_LOG_KWARGS=1
        """
        if os.environ.get("TTS_LOG_KWARGS", "0").strip() != "1":
            return
        try:
            safe = dict(kwargs or {})
            t = safe.get("text", "")
            if isinstance(t, str):
                preview = t[:160].replace("\n", " ")
                safe["text"] = f"<len={len(t)} preview={preview!r}>"
            app.logger.info("apply_tts kwargs [%s] model=%s device=%s %s", context, model_key, device, safe)
        except Exception:
            # Best-effort only; never break synthesis due to logging.
            return

    repo_or_dir = _choose_repo(args.repo_dir)
    # Available models from models.yml (local clone preferred)
    models_yml_path = Path(repo_or_dir) / "models.yml" if isinstance(repo_or_dir, Path) else Path("silero-models/models.yml")
    models_yml = yaml.safe_load(models_yml_path.read_text(encoding="utf-8"))
    lang_models = (models_yml.get("tts_models", {}).get(args.language, {}) or {})
    available_models = sorted(lang_models.keys())
    default_model = (
        "v5_1_ru"
        if "v5_1_ru" in available_models
        else ("v5_ru" if "v5_ru" in available_models else (available_models[0] if available_models else ""))
    )

    # Map model key -> download url (package/jit) and expected cached filename
    model_url: dict[str, str] = {}
    model_file: dict[str, str] = {}
    for k, v in lang_models.items():
        latest = (v or {}).get("latest", {}) if isinstance(v, dict) else {}
        url = latest.get("package") or latest.get("jit") or ""
        if isinstance(url, str) and url:
            model_url[k] = url
            model_file[k] = Path(url).name

    # Cache models by (model_key, device)
    model_cache: dict[tuple[str, str], torch.nn.Module] = {}

    def _get_model(model_key: str, device_req: str) -> tuple[torch.nn.Module, str, str]:
        """
        Returns (model, used_device, used_model_key).
        """
        mk = (model_key or default_model).strip()
        if mk not in available_models:
            mk = default_model

        d = (device_req or "cpu").lower().strip()
        if d == "gpu":
            d = "cuda"
        if d not in ("cpu", "cuda"):
            d = "cpu"
        if d == "cuda" and not torch.cuda.is_available():
            d = "cpu"

        key = (mk, d)
        if key not in model_cache:
            m, _mid = tts_cli._load_silero_tts(language=args.language, repo_or_dir=repo_or_dir, speaker=mk)  # noqa: SLF001
            if hasattr(m, "to"):
                m.to(d)
            model_cache[key] = m
        m = model_cache[key]
        if m is None or not hasattr(m, "apply_tts"):
            # Fallback to CPU cache
            key2 = (mk, "cpu")
            if key2 not in model_cache:
                m2, _mid2 = tts_cli._load_silero_tts(language=args.language, repo_or_dir=repo_or_dir, speaker=mk)  # noqa: SLF001
                if hasattr(m2, "to"):
                    m2.to("cpu")
                model_cache[key2] = m2
            return model_cache[key2], "cpu", mk
        return m, d, mk

    def _voices_for_model(model_key: str) -> list[str]:
        m, _d, _mk = _get_model(model_key, "cpu")
        voices = getattr(m, "speakers", None)
        if isinstance(voices, (list, tuple, set)):
            return _voices_for(m, args.language)
        # Adapter exposes speakers list
        if hasattr(m, "speakers") and isinstance(getattr(m, "speakers"), list):
            return _voices_for(m, args.language)
        # Fallback
        return _voices_for(m, args.language)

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

    # Background music storage (served from ./music)
    music_dir = Path("music")
    music_dir.mkdir(parents=True, exist_ok=True)
    allowed_music_ext = {".mp3", ".wav", ".ogg", ".m4a", ".flac"}

    def _book_dir(book_id: str) -> Path:
        d = books_dir / book_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _book_meta_path(book_id: str) -> Path:
        return _book_dir(book_id) / "meta.json"

    def _postprocess_book_meta(meta: dict) -> dict:
        """
        Normalizes book chunks for better TTS:
        - numbers -> words (ru) to avoid digits being dropped by the model
        - prefixes each section's first chunk with the section title (e.g. "Глава 12")
        This is applied at read-time so existing uploaded books benefit immediately.
        """
        try:
            sections = meta.get("sections", []) or []
            if not isinstance(sections, list):
                return meta
            for s in sections:
                if not isinstance(s, dict):
                    continue
                title = tts_cli._normalize_text(str(s.get("title", "") or ""))  # noqa: SLF001
                title = tts_cli.normalize_numbers(title, language=args.language)
                title = tts_cli._normalize_text(title)  # noqa: SLF001
                s["title"] = title or s.get("title", "")

                chunks = s.get("chunks", []) or []
                if not isinstance(chunks, list):
                    continue
                new_chunks: list[str] = []
                for c in chunks:
                    txt = tts_cli._normalize_text(str(c or ""))  # noqa: SLF001
                    txt = tts_cli.normalize_numbers(txt, language=args.language)
                    txt = tts_cli._normalize_text(txt)  # noqa: SLF001
                    if txt:
                        new_chunks.append(txt)
                if not new_chunks:
                    s["chunks"] = []
                    continue
                # Ensure the chapter title is spoken: prefix into the first chunk if not already present.
                if title:
                    first = new_chunks[0]
                    probe = first[:120].lower()
                    if title.lower() not in probe:
                        new_chunks[0] = f"{title}. {first}"
                s["chunks"] = new_chunks
            meta["sections"] = sections
        except Exception:
            # Best-effort: never fail book loading because of postprocessing.
            return meta
        return meta

    def _load_book_meta(book_id: str) -> dict:
        p = _book_meta_path(book_id)
        meta = json.loads(p.read_text(encoding="utf-8"))
        return _postprocess_book_meta(meta)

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
            if ITEM_DOCUMENT is not None and item.get_type() == ITEM_DOCUMENT:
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

        def _full_text(el) -> str:
            # .text alone drops nested tags and tails; itertext() preserves full content.
            try:
                s = "".join(el.itertext())
            except Exception:
                s = (getattr(el, "text", "") or "")
            return tts_cli._normalize_text(s)  # noqa: SLF001

        sections: list[dict] = []
        sec_idx = 0
        for sec in root.iter():
            if not _tag_ends(sec, "section"):
                continue
            sec_idx += 1
            # title
            title = f"Раздел {sec_idx}"
            title_node = None
            for tnode in sec:
                if _tag_ends(tnode, "title"):
                    # title may have <p>
                    title_node = tnode
                    title_txt = " ".join(_full_text(p) for p in tnode.iter() if _tag_ends(p, "p"))
                    title_txt = tts_cli._normalize_text(title_txt)  # noqa: SLF001
                    if title_txt:
                        title = title_txt
                    break
            # paragraphs
            title_ps = set()
            if title_node is not None:
                for el in title_node.iter():
                    if _tag_ends(el, "p"):
                        title_ps.add(el)
            paras: list[str] = []
            for p in sec.iter():
                if not _tag_ends(p, "p"):
                    continue
                if p in title_ps:
                    continue
                txt = _full_text(p)
                if txt:
                    paras.append(txt)
            text = "\n".join(paras)
            if tts_cli._normalize_text(text):  # noqa: SLF001
                sections.append({"title": title, "text": text})

        if not sections:
            # Fallback: everything as one section
            texts: list[str] = []
            for el in root.iter():
                if _tag_ends(el, "p"):
                    txt = _full_text(el)
                    if txt:
                        texts.append(txt)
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

    def _get_model_for_device(model_key: str, requested: str) -> tuple[torch.nn.Module, str, str]:
        m, used_device, used_model_key = _get_model(model_key, requested)
        if requested.lower().strip() in ("cuda", "gpu") and used_device == "cpu" and not torch.cuda.is_available():
            flash("CUDA/GPU недоступна — использую CPU.", "err")
        return m, used_device, used_model_key

    @app.get("/")
    def index():
        model_key = (request.args.get("model") or default_model).strip()
        voices = _voices_for_model(model_key)
        model_id = model_key or default_model
        return render_template(
            "index.html",
            title="Silero TTS (локально, офлайн)",
            model_id=model_id,
            repo_desc=repo_desc(),
            voices=voices,
            models=available_models,
            sample_rates=sample_rates,
            devices=devices,
            default_model=model_id,
            default_voice=voices[0] if voices else "eugene",
            default_speed="1.00",
            default_sr=default_sr,
            default_device=default_device,
            default_out_name="output.wav",
            default_text="Привет мир",
            output_url=None,
        )

    @app.get("/models")
    def models_page():
        # show download status for package/jit files in local cache folder used by silero-models
        cache_folder = (Path(repo_or_dir) / "src" / "silero" / "model") if isinstance(repo_or_dir, Path) else Path("silero-models/src/silero/model")
        rows = []
        for k in available_models:
            fname = model_file.get(k, "")
            downloaded = bool(fname and (cache_folder / fname).exists())
            rows.append({"key": k, "url": model_url.get(k, ""), "downloaded": downloaded})
        return render_template("models.html", title="Модели", models=rows)

    @app.post("/models/download")
    def models_download():
        mk = (request.form.get("model") or default_model).strip()
        if mk not in available_models:
            flash("Неизвестная модель.", "err")
            return redirect(url_for("models_page"))
        try:
            _get_model(mk, "cpu")  # triggers download into cache
            flash(f"Скачано/готово: {mk}", "ok")
        except Exception as e:
            flash(f"Ошибка скачивания {mk}: {e}", "err")
        return redirect(url_for("models_page"))

    @app.get("/music/tracks")
    def music_tracks():
        tracks = []
        for p in sorted(music_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in allowed_music_ext:
                continue
            tracks.append(
                {
                    "name": p.stem,
                    "filename": p.name,
                    "url": url_for("music_file", filename=p.name, _external=False),
                }
            )
        return Response(json.dumps({"tracks": tracks}, ensure_ascii=False), mimetype="application/json")

    @app.get("/music/file/<path:filename>")
    def music_file(filename: str):
        # Prevent path traversal and only serve allowed formats.
        name = Path(filename).name
        if Path(name).suffix.lower() not in allowed_music_ext:
            return Response("Not found", status=404)
        if not (music_dir / name).exists():
            return Response("Not found", status=404)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return send_from_directory(music_dir, name, mimetype=mime, as_attachment=False, download_name=name)

    @app.get("/audiobooks")
    def audiobooks():
        return render_template("audiobooks.html", title="Аудиокниги", books=_list_books())

    @app.post("/audiobooks/clear_cache")
    def audiobooks_clear_cache():
        # Clear all audiobook audio caches across all books (books/*/audio_cache).
        removed = 0
        failed = 0
        for d in books_dir.glob("*"):
            if not d.is_dir():
                continue
            cache_dir = d / "audio_cache"
            if not cache_dir.exists() or not cache_dir.is_dir():
                continue
            try:
                shutil.rmtree(cache_dir)
                removed += 1
            except Exception:
                failed += 1
        if removed == 0 and failed == 0:
            flash("Кэш аудио уже пуст.", "ok")
        elif failed:
            flash(f"Кэш очищен частично: удалено {removed}, ошибок {failed}.", "err")
        else:
            flash(f"Кэш аудио очищен для книг: {removed}.", "ok")
        return redirect(url_for("audiobooks"))

    @app.post("/audiobook/<book_id>/clear_cache")
    def audiobook_clear_cache(book_id: str):
        # Clear generated audio chunks only (keeps the uploaded book + metadata).
        cache_dir = _book_dir(book_id) / "audio_cache"
        if cache_dir.exists() and cache_dir.is_dir():
            try:
                shutil.rmtree(cache_dir)
                flash("Кэш аудио очищен.", "ok")
            except Exception as e:
                flash(f"Не удалось очистить кэш: {e}", "err")
        else:
            flash("Кэш аудио уже пуст.", "ok")
        return redirect(url_for("audiobook_view", book_id=book_id))

    @app.post("/audiobook/<book_id>/delete")
    def audiobook_delete(book_id: str):
        # Delete the whole book directory (uploaded file, metadata, audio cache).
        bdir = books_dir / book_id
        if bdir.exists() and bdir.is_dir():
            try:
                shutil.rmtree(bdir)
                flash("Книга удалена.", "ok")
            except Exception as e:
                flash(f"Не удалось удалить книгу: {e}", "err")
        else:
            flash("Книга не найдена.", "err")
        return redirect(url_for("audiobooks"))

    @app.get("/audiobook/<book_id>/file")
    def audiobook_file(book_id: str):
        # Serve the originally uploaded book file (epub/fb2/pdf) in-browser (new tab).
        bdir = books_dir / book_id
        if not bdir.exists() or not bdir.is_dir():
            return Response("Not found", status=404)
        matches = list(bdir.glob("book.*"))
        if not matches:
            return Response("Not found", status=404)
        raw_path = matches[0]
        ext = raw_path.suffix.lower()
        mime = {
            ".pdf": "application/pdf",
            ".epub": "application/epub+zip",
            ".fb2": "application/xml",
        }.get(ext, mimetypes.guess_type(raw_path.name)[0] or "application/octet-stream")
        return send_file(raw_path, mimetype=mime, as_attachment=False, download_name=raw_path.name)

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
            # Add a tiny bit of diagnostics: EbookLib versions differ in where ITEM_DOCUMENT is defined.
            try:
                import sys as _sys
                import ebooklib as _ebooklib  # type: ignore

                diag = (
                    f" (sys.prefix={_sys.prefix}; "
                    f"ebooklib.ITEM_DOCUMENT={hasattr(_ebooklib, 'ITEM_DOCUMENT')}; "
                    f"ebooklib.epub.ITEM_DOCUMENT={hasattr(epub, 'ITEM_DOCUMENT')})"
                )
            except Exception:
                diag = ""
            flash(f"Не удалось разобрать книгу: {e}{diag}", "err")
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
        model_key = (request.args.get("model") or default_model).strip()
        voices = _voices_for_model(model_key)
        return render_template(
            "book_view.html",
            title="Аудиокнига",
            book=book,
            voices=voices,
            models=available_models,
            default_model=model_key,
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

    def _audio_cache_path(book_id: str, model_key: str, chunk_idx: int, voice: str, sr: int, speed: float, device: str) -> Path:
        cache_dir = _book_dir(book_id) / "audio_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Keep consistent with audiobook_chunk_wav naming (speed rounded to 2 decimals)
        key = f"m{model_key}_chunk{chunk_idx}_v{voice}_sr{sr}_sp{speed:.2f}_d{device}.wav"
        return cache_dir / key

    @app.get("/audiobook/<book_id>/section/<int:sec_idx>/status")
    def audiobook_section_status(book_id: str, sec_idx: int):
        meta = _load_book_meta(book_id)
        flat, sec = _flatten_meta(meta)
        if sec_idx < 0 or sec_idx >= len(sec):
            return Response("Not found", status=404)

        model_key = (request.args.get("model") or default_model).strip()
        mvoices = _voices_for_model(model_key)
        voice = (request.args.get("voice") or (mvoices[0] if mvoices else "eugene")).strip()
        if voice not in mvoices:
            voice = mvoices[0] if mvoices else voice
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
        device_req = (request.args.get("device") or default_device).strip().lower()
        if device_req == "gpu":
            device_req = "cuda"
        if device_req not in ("cpu", "cuda"):
            device_req = "cpu"
        # If CUDA isn't available, cache file is generated under CPU key.
        used_device = device_req if (device_req != "cuda" or torch.cuda.is_available()) else "cpu"

        s = sec[sec_idx]
        start = s["start_chunk"]
        end = min(start + s["chunks"], len(flat))
        cached = []
        for i in range(start, end):
            if _audio_cache_path(book_id, model_key, i, voice, sr, speed, used_device).exists():
                cached.append(i)
        return Response(json.dumps({"cached": cached}, ensure_ascii=False), mimetype="application/json")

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

        model_key = (request.args.get("model") or default_model).strip()
        mvoices = _voices_for_model(model_key)
        voice = (request.args.get("voice") or (mvoices[0] if mvoices else "eugene")).strip()
        device_req = (request.args.get("device") or default_device).strip()
        model, used_device, used_model_key = _get_model_for_device(model_key, device_req)
        if mvoices and voice not in mvoices:
            voice = mvoices[0]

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

        wav_path = _audio_cache_path(book_id, used_model_key, chunk_idx, voice, sr, speed, used_device)
        if wav_path.exists():
            return send_file(wav_path, mimetype="audio/wav", as_attachment=False, download_name=wav_path.name)

        text = tts_cli.normalize_numbers(flat[chunk_idx], language=args.language)
        text = tts_cli._normalize_text(text)  # noqa: SLF001
        kwargs = dict(
            text=text,
            speaker=voice,
            sample_rate=sr,
            put_accent=True,
            put_yo=True,
            put_stress_homo=True,
            put_yo_homo=True,
        )
        if tts_cli._supports_speed(model.apply_tts):  # noqa: SLF001
            kwargs["speed"] = speed
        with torch.inference_mode():
            kwargs = tts_cli._filter_apply_tts_kwargs(model.apply_tts, kwargs)  # noqa: SLF001
            _log_tts_kwargs("audiobook_chunk", used_model_key, used_device, kwargs)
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
        text = tts_cli.normalize_numbers(text, language=args.language)
        text = tts_cli._normalize_text(text)  # noqa: SLF001

        model_key = (request.form.get("model") or default_model).strip()
        requested_device = (request.form.get("device") or default_device).strip()
        model, used_device, used_model_key = _get_model_for_device(model_key, requested_device)
        if model is None or not hasattr(model, "apply_tts"):
            flash("Внутренняя ошибка: модель не загружена. Попробуйте выбрать CPU.", "err")
            return redirect(url_for("index"))

        mvoices = _voices_for_model(used_model_key)
        voice = (request.form.get("voice") or (mvoices[0] if mvoices else "eugene")).strip()
        if mvoices and voice not in mvoices:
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
            put_stress_homo=True,
            put_yo_homo=True,
        )
        if tts_cli._supports_speed(model.apply_tts):  # noqa: SLF001
            kwargs["speed"] = speed
        kwargs = tts_cli._filter_apply_tts_kwargs(model.apply_tts, kwargs)  # noqa: SLF001
        _log_tts_kwargs("synthesize", used_model_key, used_device, kwargs)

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

        return render_template(
            "index.html",
            title="Silero TTS (локально, офлайн)",
            model_id=used_model_key,
            repo_desc=repo_desc(),
            voices=mvoices,
            models=available_models,
            sample_rates=sample_rates,
            devices=devices,
            default_model=used_model_key,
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


