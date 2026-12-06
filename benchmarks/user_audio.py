"""Simulated user voice. `synthetic` is instant and deterministic; `say` uses macOS TTS for realistic speech."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Protocol

from backend.voice.audio import normalize, read_wav, speech_like, trim_silence

CACHE_DIR = Path(__file__).parent / ".cache" / "audio"


class UserVoice(Protocol):
    def render(self, text: str) -> bytes: ...


class SyntheticVoice:
    """Speech-shaped tone, ~320 ms per word. Good enough for energy VAD and the scripted STT."""

    def __init__(self, ms_per_word: float = 320.0, level_db: float = -20.0) -> None:
        self.ms_per_word, self.level_db = ms_per_word, level_db

    def render(self, text: str) -> bytes:
        words = max(1, len(text.split()))
        return speech_like(words * self.ms_per_word + 200, seed=zlib.crc32(text.encode()), level_db=self.level_db,
                           pitch_hz=190.0)


class SayVoice:
    """macOS `say` -> 24 kHz mono, trimmed and normalized to -20 dBFS, cached on disk."""

    def __init__(self, voice: str = "Samantha", cache_dir: Path = CACHE_DIR, level_db: float = -20.0) -> None:
        if not shutil.which("say") or not shutil.which("afconvert"):
            raise RuntimeError("--audio say needs macOS `say` and `afconvert`")
        self.voice, self.cache_dir, self.level_db = voice, cache_dir, level_db
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def render(self, text: str) -> bytes:
        key = hashlib.sha1(f"{self.voice}|{text}".encode()).hexdigest()[:16]
        wav = self.cache_dir / f"{key}.wav"
        if not wav.exists():
            with tempfile.TemporaryDirectory() as tmp:
                aiff = Path(tmp) / "u.aiff"
                subprocess.run(["say", "-v", self.voice, "-o", str(aiff), text], check=True, capture_output=True)
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(aiff), str(wav)],
                               check=True, capture_output=True)
        return normalize(trim_silence(read_wav(wav)), self.level_db)


def make_voice(kind: str) -> UserVoice:
    if kind == "synthetic":
        return SyntheticVoice()
    if kind == "say":
        return SayVoice()
    raise ValueError(f"unknown --audio {kind!r}")
