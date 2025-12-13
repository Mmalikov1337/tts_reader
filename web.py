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
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Union

from flask import Flask, Response, flash, redirect, render_template_string, request, send_file, url_for

import torch

import tts as tts_cli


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


