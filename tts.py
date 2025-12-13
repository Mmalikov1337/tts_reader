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
) -> Tuple[torch.nn.Module, str]:
    """
    Loads the latest available Silero TTS model for the given language.

    We try newer model ids first and fall back if the repo version differs.
    """
    candidates = {
        "ru": ["v5_ru", "v4_ru", "v3_ru"],
        # keep structure extensible; the task requires RU specifically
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
            # torch.hub.load(...) may return either `model` or `(model, something_else)`
            model = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
            return model, speaker_model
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

    model, model_id = _load_silero_tts(language=args.language, repo_or_dir=repo_or_dir)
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

    if not args.text and not args.text_file:
        print("Error: provide --text or --text-file (or use --list-voices).", file=sys.stderr)
        return 2

    text = args.text or _read_text_from_file(Path(args.text_file), encoding=args.encoding)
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
    )
    if _supports_speed(model.apply_tts):
        kwargs["speed"] = float(args.speed)
    elif args.speed != 1.0:
        print(
            "Warning: this Silero version does not support `speed` directly; ignoring --speed.",
            file=sys.stderr,
        )

    with torch.inference_mode():
        audio: torch.Tensor = model.apply_tts(**kwargs).to(device="cpu")

    out_path = Path(args.out)
    _write_wav_int16(out_path, audio, sample_rate=int(args.sample_rate))

    print(f"OK: wrote {out_path} (voice={args.voice}, sr={args.sample_rate}, model={model_id})")
    print(f"Log saved to: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


