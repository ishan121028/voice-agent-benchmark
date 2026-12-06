"""PCM16 mono audio helpers. Every arm exchanges 20 ms frames of 24 kHz little-endian PCM16."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24_000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
SILENCE_FRAME = bytes(FRAME_BYTES)
SILENCE_DB = -120.0


def to_array(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2")


def to_bytes(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


def duration_ms(pcm: bytes) -> float:
    return len(pcm) / 2 / SAMPLE_RATE * 1000


def ms_to_bytes(ms: float) -> int:
    return int(round(ms * SAMPLE_RATE / 1000)) * 2


def rms_db(pcm: bytes) -> float:
    x = to_array(pcm).astype(np.float64)
    if x.size == 0:
        return SILENCE_DB
    rms = float(np.sqrt(np.mean(x * x)))
    return SILENCE_DB if rms < 1e-9 else max(SILENCE_DB, 20 * np.log10(rms / 32768))


def apply_gain(pcm: bytes, db: float) -> bytes:
    if db == 0:
        return pcm
    return to_bytes(to_array(pcm).astype(np.float64) * 10 ** (db / 20))


def mix(*frames: bytes) -> bytes:
    """Sum equal-or-shorter frames sample-wise; shorter inputs are zero-padded to the longest."""
    n = max(len(f) for f in frames) // 2
    acc = np.zeros(n, dtype=np.float64)
    for f in frames:
        x = to_array(f)
        acc[: x.size] += x
    return to_bytes(acc)


def pad_to_frame(pcm: bytes) -> bytes:
    rem = len(pcm) % FRAME_BYTES
    return pcm if rem == 0 else pcm + bytes(FRAME_BYTES - rem)


def split_frames(pcm: bytes) -> list[bytes]:
    pcm = pad_to_frame(pcm)
    return [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


def normalize(pcm: bytes, target_db: float) -> bytes:
    level = rms_db(pcm)
    return pcm if level <= SILENCE_DB else apply_gain(pcm, target_db - level)


def trim_silence(pcm: bytes, threshold_db: float = -50.0) -> bytes:
    """Drop leading/trailing frames quieter than threshold (keeps fixture timing honest)."""
    frames = split_frames(pcm)
    loud = [i for i, f in enumerate(frames) if rms_db(f) > threshold_db]
    if not loud:
        return b""
    return b"".join(frames[loud[0] : loud[-1] + 1])


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float64)
    n = int(round(samples.size * dst_rate / src_rate))
    return np.interp(np.linspace(0, samples.size - 1, n), np.arange(samples.size), samples.astype(np.float64))


def read_wav(path: str | Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit WAV is supported")
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        channels, rate = w.getnchannels(), w.getframerate()
    if channels > 1:
        raw = raw.reshape(-1, channels).mean(axis=1)
    return to_bytes(resample(raw, rate, SAMPLE_RATE))


def write_wav(path: str | Path, pcm: bytes, channels: int = 1) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def interleave(left: bytes, right: bytes) -> bytes:
    a, b = to_array(left), to_array(right)
    n = max(a.size, b.size)
    out = np.zeros((n, 2), dtype="<i2")
    out[: a.size, 0] = a
    out[: b.size, 1] = b
    return out.tobytes()


def speech_like(duration_ms: float, *, seed: int = 0, level_db: float = -20.0, pitch_hz: float = 140.0) -> bytes:
    """Deterministic voiced-speech stand-in: harmonic buzz with a ~4 Hz syllable envelope.

    The envelope never drops to silence, so an energy VAD sees one continuous phrase.
    """
    n = int(round(duration_ms * SAMPLE_RATE / 1000))
    if n <= 0:
        return b""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SAMPLE_RATE
    f0 = pitch_hz * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6.28)))
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    voiced = sum(np.sin(k * phase) / k for k in range(1, 8))
    envelope = 0.65 + 0.35 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6.28))
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.02)  # 20 ms fades avoid clicks
    x = voiced * envelope * ramp + 0.02 * rng.standard_normal(n)
    return normalize(to_bytes(x / np.max(np.abs(x)) * 16000), level_db)
