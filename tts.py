#!/usr/bin/env python3
"""
Offline CLI TTS using official Silero TTS models (snakers4/silero-models).

Examples:
  python tts.py --text "Привет мир" --voice aidar --out output.wav
  python tts.py --text-file input.txt --voice kseniya --speed 1.1 --sample-rate 48000 --out out.wav
  python tts.py --list-voices
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import io
import os
import re
import sys
import wave
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import warnings

# Torch may emit a noisy warning if NumPy isn't installed; it is not required for this script.
warnings.filterwarnings("ignore", message=r"Failed to initialize NumPy:.*", category=UserWarning)
# Torch may emit a noisy deprecation warning from torch.package when loading packaged models.
warnings.filterwarnings("ignore", message=r"TypedStorage is deprecated\..*", category=UserWarning)

import torch


class _TeeTextIO(io.TextIOBase):
    """
    A minimal tee stream that writes to multiple text streams.
    Used to mirror stdout/stderr into a log file while keeping console output.
    """

    def __init__(self, *streams: io.TextIOBase):
        self._streams = [s for s in streams if s is not None]

    def write(self, s: str) -> int:
        n = 0
        for st in self._streams:
            try:
                n = st.write(s)
            except Exception:
                # Best-effort logging; do not crash synthesis because logging failed.
                pass
        return n

    def flush(self) -> None:
        for st in self._streams:
            try:
                st.flush()
            except Exception:
                pass


class SileroTTSAdapter(torch.nn.Module):
    """
    Unifies different silero-models return formats into a single interface:
      - apply_tts(text=..., speaker=..., sample_rate=..., speed=?, put_accent=?, put_yo=?, put_stress_homo=?, put_yo_homo=?)
      - speakers: list[str]
      - to(device): works even if underlying .to() is in-place and returns None
    """

    def __init__(
        self,
        model: torch.nn.Module,
        speakers: Optional[list[str]] = None,
        symbols: Optional[str] = None,
        sample_rate_default: Optional[int] = None,
        apply_tts_fn=None,
    ):
        super().__init__()
        self.model = model
        self.speakers = speakers or []
        self._symbols = symbols
        self._sr_default = sample_rate_default
        self._apply_tts_fn = apply_tts_fn

    def to(self, *args, **kwargs):  # noqa: A003
        try:
            res = self.model.to(*args, **kwargs)
            # Some packaged models do in-place .to() and return None.
            if res is not None:
                self.model = res
        except Exception:
            pass
        return self

    def apply_tts(self, **kwargs) -> torch.Tensor:
        # Preferred path: packaged models expose apply_tts directly.
        if hasattr(self.model, "apply_tts"):
            return self.model.apply_tts(**kwargs)

        # Fallback path: older JIT models return apply_tts util function + symbols.
        if self._apply_tts_fn is None or self._symbols is None:
            raise RuntimeError("This Silero model does not support apply_tts in this app.")

        text = kwargs.get("text", "")
        sr = int(kwargs.get("sample_rate") or (self._sr_default or 16000))
        device = next(self.model.parameters()).device if hasattr(self.model, "parameters") else torch.device("cpu")
        audios = self._apply_tts_fn([str(text)], self.model, sr, self._symbols, device)
        return audios[0]


def _torch_hub_load(**kwargs):
    """
    torch.hub.load wrapper that stays compatible across torch versions.
    """
    repo_or_dir = kwargs.get("repo_or_dir")
    if repo_or_dir is not None:
        try:
            if Path(str(repo_or_dir)).exists() and "source" not in kwargs:
                # torch.hub.load(..., source='local') is required on some torch versions
                kwargs["source"] = "local"
        except Exception:
            pass
    try:
        import inspect

        sig = inspect.signature(torch.hub.load)
        if "trust_repo" in sig.parameters and "trust_repo" not in kwargs:
            kwargs["trust_repo"] = True
    except Exception:
        # Best effort: if introspection fails, call without extra args.
        kwargs.pop("trust_repo", None)
    return torch.hub.load(**kwargs)


def _load_silero_tts(
    language: str = "ru",
    repo_or_dir: Union[str, Path] = "snakers4/silero-models",
    speaker: str = "",
    prefer_speakers: Optional[list[str]] = None,
) -> Tuple[torch.nn.Module, str]:
    """
    Loads the latest available Silero TTS model for the given language.

    We try newer model ids first and fall back if the repo version differs.
    """
    if speaker:
        candidates = [speaker]
    else:
        candidates = (prefer_speakers or []) + {
            # Prefer v5_1_ru by default (requested)
            "ru": ["v5_1_ru", "v5_ru", "v4_ru", "v3_1_ru", "ru_v3"],
        }.get(language, [])

    last_err: Optional[BaseException] = None
    for speaker_model in candidates:
        try:
            loaded = _torch_hub_load(
                repo_or_dir=str(repo_or_dir),
                model="silero_tts",
                language=language,
                speaker=speaker_model,
            )
            # torch.hub.load(...) may return:
            # - model
            # - (model, example_text)
            # - (model, symbols, sample_rate, example_text, apply_tts_fn) for older JIT models
            model_obj = loaded
            if isinstance(loaded, (tuple, list)):
                if len(loaded) >= 5 and callable(loaded[-1]):
                    model, symbols, sr, _example, apply_tts_fn = loaded[0], loaded[1], loaded[2], loaded[3], loaded[4]
                    adapter = SileroTTSAdapter(model=model, speakers=[speaker_model], symbols=str(symbols), sample_rate_default=int(sr), apply_tts_fn=apply_tts_fn)
                    return adapter, speaker_model
                if len(loaded) == 2:
                    model, meta = loaded[0], loaded[1]
                    # Some packaged models return (model, example_text). multi_v2 returns (model, speakers_list).
                    speakers_from_model = list(_list_voices(model))
                    speakers_list = [str(s) for s in meta] if isinstance(meta, (list, tuple)) else []
                    speakers = speakers_from_model or speakers_list or _default_voices(language)
                    adapter = SileroTTSAdapter(model=model, speakers=speakers)
                    return adapter, speaker_model
                model_obj = loaded[0]
            adapter = SileroTTSAdapter(model=model_obj, speakers=list(_list_voices(model_obj)) or _default_voices(language))
            return adapter, speaker_model
        except BaseException as e:
            last_err = e

    raise RuntimeError(
        f"Failed to load Silero TTS for language={language}. "
        f"Tried: {candidates}. "
        f"Last error: {last_err}"
    )


def _normalize_text(s: str) -> str:
    # Silero works best with normalized whitespace.
    return " ".join((s or "").strip().split())


# Standalone integers (avoid matching inside words like "v5_1_ru").
# NOTE: use single backslashes in a raw string, otherwise the regex matches literal "\d".
_INT_RE = re.compile(r"(?<!\w)\d+(?!\w)")


def normalize_numbers(text: str, language: str = "ru") -> str:
    """
    Replace standalone integers with their spoken form.

    Why: many Silero TTS text-cleaning pipelines drop digits, producing silence for numbers.
    Strategy:
    - Prefer num2words (proper RU number words).
    - If num2words isn't available (wrong env), fall back to digit-by-digit words.
    """
    if not text:
        return text
    if language != "ru":
        return text

    digit_map = {
        "0": "ноль",
        "1": "один",
        "2": "два",
        "3": "три",
        "4": "четыре",
        "5": "пять",
        "6": "шесть",
        "7": "семь",
        "8": "восемь",
        "9": "девять",
    }

    def digits_fallback(s: str) -> str:
        return " ".join(digit_map.get(ch, ch) for ch in s)

    try:
        from num2words import num2words  # type: ignore
    except Exception:
        return _INT_RE.sub(lambda m: digits_fallback(m.group(0)), text)

    def repl(m: re.Match) -> str:
        s = m.group(0)
        try:
            # Avoid absurdly large expansions: read as digits.
            if len(s) > 18:
                return digits_fallback(s)
            return num2words(int(s), lang="ru")
        except Exception:
            return digits_fallback(s)

    return _INT_RE.sub(repl, text)

def _read_text_from_file(path: Path, encoding: str = "utf-8") -> str:
    return path.read_text(encoding=encoding)


def _write_wav_int16(path: Path, samples: torch.Tensor, sample_rate: int) -> None:
    """
    Writes a mono PCM16 WAV.

    `samples` is expected to be 1D float tensor in [-1, 1] (Silero output).
    """
    if samples.ndim != 1:
        samples = samples.view(-1)

    samples_i16 = (
        samples.detach()
        .to(device="cpu")
        .float()
        .clamp_(-1.0, 1.0)
        .mul_(32767.0)
        .to(torch.int16)
        .contiguous()
    )

    # Prefer fast conversion via numpy if available; otherwise fall back to stdlib.
    raw: bytes
    try:
        raw = samples_i16.numpy().tobytes()  # requires numpy support in torch
    except Exception:
        import array

        raw = array.array("h", samples_i16.view(-1).tolist()).tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(int(sample_rate))
        wf.writeframes(raw)


def _supports_speed(apply_tts_fn) -> bool:
    try:
        import inspect

        return "speed" in inspect.signature(apply_tts_fn).parameters
    except Exception:
        return False


def _filter_apply_tts_kwargs(apply_tts_fn, kwargs: dict) -> dict:
    """
    Silero model variants differ in supported apply_tts kwargs.
    Filter out unsupported keys to avoid runtime TypeError.
    """
    if not kwargs:
        return kwargs
    try:
        import inspect

        sig = inspect.signature(apply_tts_fn)
        params = sig.parameters
        # If the function accepts **kwargs, keep everything.
        for p in params.values():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                return kwargs
        return {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        return kwargs


def _log_apply_tts_kwargs(where: str, kwargs: dict) -> None:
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
        print(f"apply_tts kwargs [{where}]: {safe}", file=sys.stderr)
    except Exception:
        return


def _list_voices(model: torch.nn.Module) -> Iterable[str]:
    voices = getattr(model, "speakers", None)
    if voices is None:
        return []
    if isinstance(voices, str):
        return [voices]
    if isinstance(voices, (list, tuple, set)):
        return [str(v) for v in voices]
    # Some models may expose speakers as another iterable type (e.g. torchscript attribute)
    try:
        return [str(v) for v in list(voices)]
    except Exception:
        return []


def _default_voices(language: str) -> list[str]:
    if language == "ru":
        # Prefer eugene as default (requested)
        return ["eugene", "baya", "aidar", "kseniya", "xenia", "random"]
    return []


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Silero TTS (RU) -> WAV")
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--text", type=str, help="Input text (string).")
    src.add_argument("--text-file", type=str, help="Path to .txt file with text.")

    p.add_argument("--out", type=str, default="output.wav", help="Output WAV path.")
    p.add_argument("--voice", type=str, default="eugene", help="Voice name (speaker).")
    p.add_argument(
        "--model",
        type=str,
        default="v5_1_ru",
        help="Silero speaker model key (e.g. v5_1_ru, v5_ru, v4_ru).",
    )
    p.add_argument("--speed", type=float, default=1.0, help="Speech speed (1.0 = normal).")
    p.add_argument(
        "--sample-rate",
        type=int,
        default=48000,
        help="Sample rate for output WAV (commonly 24000 or 48000).",
    )
    p.add_argument("--language", type=str, default="ru", help="Language (default: ru).")
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda (if available).")
    p.add_argument(
        "--repo-dir",
        type=str,
        default="",
        help=(
            "Optional path to a local clone of snakers4/silero-models. "
            "If omitted and ./silero-models exists, it will be used automatically."
        ),
    )
    p.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory to store run logs (stdout/stderr). Default: ./logs",
    )
    p.add_argument("--list-voices", action="store_true", help="Print available voices and exit.")
    p.add_argument("--list-models", action="store_true", help="Print available model keys and exit.")
    p.add_argument("--download-model", action="store_true", help="Download selected --model and exit.")
    p.add_argument(
        "--encoding",
        type=str,
        default="utf-8",
        help="Encoding for --text-file (default: utf-8).",
    )
    return p


@contextlib.contextmanager
def _redirect_console_to_log(log_path: Path):
    """
    Redirects stdout/stderr to both console and a UTF-8 log file.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as f:
        tee_out = _TeeTextIO(sys.__stdout__, f)
        tee_err = _TeeTextIO(sys.__stderr__, f)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            yield


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) if args.log_dir else Path("logs")
    log_path = log_dir / f"tts_{ts}.log"

    with _redirect_console_to_log(log_path):
        return _main_inner(args, log_path)


def _main_inner(args, log_path: Path) -> int:
    repo_or_dir: Union[str, Path] = "snakers4/silero-models"
    if args.repo_dir:
        repo_or_dir = Path(args.repo_dir)
    else:
        local_repo = Path(__file__).resolve().parent / "silero-models"
        if local_repo.exists() and local_repo.is_dir():
            repo_or_dir = local_repo

    # List models if requested (best-effort from local models.yml)
    if args.list_models:
        models_yml = Path(repo_or_dir) / "models.yml" if isinstance(repo_or_dir, Path) else Path("silero-models/models.yml")
        try:
            import yaml

            data = yaml.safe_load(models_yml.read_text(encoding="utf-8"))
            keys = sorted((data.get("tts_models", {}).get(args.language, {}) or {}).keys())
            print(f"Available models for language={args.language}:")
            for k in keys:
                print(f"  - {k}")
            return 0
        except Exception as e:
            print(f"Failed to read models list: {e}", file=sys.stderr)
            return 1

    model, model_id = _load_silero_tts(language=args.language, repo_or_dir=repo_or_dir, speaker=args.model)
    device = args.device.lower().strip()
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.", file=sys.stderr)
        device = "cpu"
    if device != "cpu":
        try:
            model = model.to(device)
        except Exception:
            print("Warning: failed to move model to CUDA; using CPU.", file=sys.stderr)
            device = "cpu"
            model = model.to(device)

    voices = list(_list_voices(model))
    if not voices and hasattr(model, "speakers"):
        voices = [str(v) for v in getattr(model, "speakers", [])]
    if args.list_voices:
        print(f"Silero model: {model_id} (language={args.language})")
        if voices:
            print("Voices:")
            for v in voices:
                print(f"  - {v}")
        else:
            print("No voices list found on model (unexpected).")
        print(f"Log saved to: {log_path}")
        return 0

    if args.download_model:
        # Loading already triggers download (weights cached); nothing else to do.
        print(f"OK: model '{model_id}' is available (downloaded/cached).")
        return 0

    if not args.text and not args.text_file:
        print("Error: provide --text or --text-file (or use --list-voices).", file=sys.stderr)
        return 2

    text = args.text or _read_text_from_file(Path(args.text_file), encoding=args.encoding)
    text = normalize_numbers(text, language=args.language)
    text = _normalize_text(text)
    if not text:
        print("Error: input text is empty.", file=sys.stderr)
        return 2

    if voices and args.voice not in voices:
        print(
            f"Error: unknown voice '{args.voice}'. "
            f"Use --list-voices to see available ones.",
            file=sys.stderr,
        )
        return 2

    kwargs = dict(
        text=text,
        speaker=args.voice,
        sample_rate=int(args.sample_rate),
        put_accent=True,
        put_yo=True,
        put_stress_homo=True,
        put_yo_homo=True,
    )
    if _supports_speed(model.apply_tts):
        kwargs["speed"] = float(args.speed)
    elif args.speed != 1.0:
        print(
            "Warning: this Silero version does not support `speed` directly; ignoring --speed.",
            file=sys.stderr,
        )

    with torch.inference_mode():
        kwargs = _filter_apply_tts_kwargs(model.apply_tts, kwargs)
        _log_apply_tts_kwargs("cli", kwargs)
        audio: torch.Tensor = model.apply_tts(**kwargs).to(device="cpu")

    out_path = Path(args.out)
    _write_wav_int16(out_path, audio, sample_rate=int(args.sample_rate))

    print(f"OK: wrote {out_path} (voice={args.voice}, sr={args.sample_rate}, model={model_id})")
    print(f"Log saved to: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


