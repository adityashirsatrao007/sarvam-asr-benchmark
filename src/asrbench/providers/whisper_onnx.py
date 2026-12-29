"""Whisper through ONNX Runtime via sherpa-onnx (optional dependency).

Same open model family as ``whisper_local``, but it loads exported weights
from a local directory instead of downloading them from Hugging Face, so it
also runs on machines that can only reach GitHub (the exports are attached to
https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models).
"""

from __future__ import annotations

import wave
from array import array
from pathlib import Path

from ..manifest import Utterance
from .base import Provider, ProviderError
from .whisper_local import SUPPORTED_LANGUAGES

# Whisper sees one 30-second window. Longer clips would be cut silently and
# scored as deletions, so they are refused instead.
MAX_SECONDS = 30.0

# sherpa-onnx stops after 6 tokens per second of audio by default. Whisper
# spends several tokens on each Devanagari word, so that cap cuts Hindi off
# mid-sentence. Lift it and keep Whisper's own limit of 224 tokens per window.
STREAM_OPTIONS = {"max_tokens_per_second": "1000", "max_context_tokens": "224"}


def read_pcm16_mono(path: str | Path) -> tuple[list[float], int]:
    """Return (samples in [-1, 1), sample rate) for a 16-bit mono WAV."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ProviderError(f"{path}: expected 16-bit mono WAV")
        rate = handle.getframerate()
        frames = handle.getnframes()
        if frames / rate > MAX_SECONDS:
            raise ProviderError(
                f"{path}: {frames / rate:.1f}s is longer than Whisper's "
                f"{MAX_SECONDS:.0f}s window; split the clip first"
            )
        samples = array("h")
        samples.frombytes(handle.readframes(frames))
    return [sample / 32768.0 for sample in samples], rate


def find_model_files(directory: str | Path) -> dict[str, str]:
    """Locate encoder/decoder/tokens, preferring the full-precision export."""
    root = Path(directory)
    found: dict[str, str] = {}
    for part, patterns in {
        "encoder": ("*encoder.onnx", "*encoder.int8.onnx"),
        "decoder": ("*decoder.onnx", "*decoder.int8.onnx"),
        "tokens": ("*tokens.txt",),
    }.items():
        for pattern in patterns:
            matches = sorted(root.glob(pattern))
            if matches:
                found[part] = str(matches[0])
                break
        else:
            raise ProviderError(
                f"no {part} file in '{root}'; pass --model <directory> with an "
                "unpacked sherpa-onnx-whisper-* release"
            )
    return found


class WhisperOnnxProvider(Provider):
    name = "whisper-onnx"

    def __init__(self, *, model: str | None = None, threads: int = 4) -> None:
        if not model:
            raise ProviderError(
                "--provider whisper-onnx needs --model <directory> "
                "(an unpacked sherpa-onnx-whisper-* release)"
            )
        self._files = find_model_files(model)
        self._threads = threads
        try:
            import sherpa_onnx
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ProviderError(
                "the 'sherpa-onnx' package is required for --provider "
                "whisper-onnx: pip install sherpa-onnx"
            ) from exc
        self._sherpa = sherpa_onnx
        self._recognizers: dict[str, object] = {}

    def _recognizer(self, language: str):
        # The language is fixed when a recogniser is built, so keep one each.
        if language not in self._recognizers:
            self._recognizers[language] = (
                self._sherpa.OfflineRecognizer.from_whisper(
                    **self._files,
                    language=language,
                    task="transcribe",
                    num_threads=self._threads,
                )
            )
        return self._recognizers[language]

    def transcribe(self, utterance: Utterance) -> str:
        samples, rate = read_pcm16_mono(utterance.audio_path)
        # An empty tag means "let Whisper detect the language".
        known = utterance.language in SUPPORTED_LANGUAGES
        recognizer = self._recognizer(utterance.language if known else "")
        stream = recognizer.create_stream()
        for key, value in STREAM_OPTIONS.items():
            stream.set_option(key, value)
        stream.accept_waveform(rate, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()
