"""Speech emotion from the user's audio (emotion2vec+, arXiv 2312.15185), feeding `VoiceCues`.

The transcript drops tone: "fine, do AMD" can be relaxed or exasperated. emotion2vec+ base classifies an
utterance into nine emotions in about 0.1 s on a laptop CPU. It runs while STT finishes, so it adds little
latency. Needs the `emotion` extra (FunASR + torch); the model downloads from Hugging Face on first use.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

import numpy as np

EMOTION2VEC_MODEL = "emotion2vec/emotion2vec_plus_base"


@dataclass(frozen=True)
class Emotion:
    label: str  # angry, disgusted, fearful, happy, neutral, other, sad, surprised
    score: float


class EmotionModel(Protocol):
    async def classify(self, audio_16k: np.ndarray) -> Emotion | None: ...


class Emotion2Vec:
    def __init__(self, model: str = EMOTION2VEC_MODEL) -> None:
        self.model_name = model
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from funasr import AutoModel
            self._model = AutoModel(model=self.model_name, hub="hf", disable_update=True, disable_pbar=True, device="cpu",
                                    log_level="ERROR")

    def classify_sync(self, audio_16k: np.ndarray) -> Emotion | None:
        if len(audio_16k) < 16000 // 2:
            return None
        self.load()
        out = self._model.generate(audio_16k.astype(np.float32), granularity="utterance", extract_embedding=False,
                                   disable_pbar=True)[0]
        best = int(np.argmax(out["scores"]))
        return Emotion(out["labels"][best].split("/")[-1], round(float(out["scores"][best]), 3))

    async def classify(self, audio_16k: np.ndarray) -> Emotion | None:
        return await asyncio.to_thread(self.classify_sync, audio_16k)
