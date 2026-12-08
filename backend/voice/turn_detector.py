"""End-of-turn detectors: is the user done, given what they said and how they said it?

`TextTurnDetector` is the transparent word rule (`looks_complete`). `SmartTurnDetector` adds Pipecat's Smart
Turn v3 audio model (an 8 MB ONNX Whisper-encoder classifier that hears intonation and trailing-off) and fuses
the two: the turn ends only when the words look finished *and* the voice does not sound mid-thought. Audio
alone misfires on some voices (a flat synthetic "Tell me about Nvidia." scores 0.25), so a confident text
verdict needs only weak audio support, and an unfinished-sounding sentence never ends on audio alone. The
endpoint policy still ends the turn after its maximum silence either way.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .endpoint import looks_complete

SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
SMART_TURN_FILE = "smart-turn-v3.2-cpu.onnx"
SAMPLE_RATE = 16000
WINDOW_S = 8


@dataclass(frozen=True)
class TurnVerdict:
    complete: bool
    probability: float | None = None  # audio model's P(turn finished), if one ran


class TurnDetector(Protocol):
    name: str

    async def verdict(self, text: str, audio_16k: np.ndarray | None) -> TurnVerdict: ...


class TextTurnDetector:
    name = "text"

    async def verdict(self, text: str, audio_16k: np.ndarray | None) -> TurnVerdict:
        return TurnVerdict(looks_complete(text))


class SmartTurnDetector:
    """Text rule fused with Smart Turn v3. The model loads lazily (needs the `smart-turn` extra)."""

    name = "smart_turn"

    def __init__(self, *, min_prob: float = 0.15, model_path: str | None = None) -> None:
        self.min_prob, self.model_path = min_prob, model_path
        self._session = None
        self._features = None

    def load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        path = self.model_path
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(SMART_TURN_REPO, SMART_TURN_FILE)
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(path, sess_options=opts)
        self._features = WhisperFeatureExtractor(chunk_length=WINDOW_S)

    def probability(self, audio_16k: np.ndarray) -> float:
        """P(turn finished) for the last 8 s of a 16 kHz mono float clip (Pipecat's reference preprocessing)."""
        self.load()
        n = WINDOW_S * SAMPLE_RATE
        audio = audio_16k[-n:].astype(np.float32)
        audio = np.pad(audio, (n - len(audio), 0))
        feats = self._features(audio, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                               max_length=n, truncation=True, do_normalize=True).input_features.astype(np.float32)
        return float(self._session.run(None, {"input_features": feats})[0][0].item())

    async def verdict(self, text: str, audio_16k: np.ndarray | None) -> TurnVerdict:
        text_ok = looks_complete(text)
        if not text_ok or audio_16k is None or len(audio_16k) < SAMPLE_RATE // 4:
            return TurnVerdict(text_ok)
        prob = await asyncio.to_thread(self.probability, audio_16k)
        return TurnVerdict(prob >= self.min_prob, round(prob, 3))


def pcm24k_to_16k(pcm: bytes) -> np.ndarray:
    """PCM16 mono at 24 kHz to float32 at 16 kHz."""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if not len(x):
        return x
    t_out = np.arange(int(len(x) * 2 / 3)) * 1.5
    return np.interp(t_out, np.arange(len(x)), x).astype(np.float32)
