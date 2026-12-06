"""Frame-level voice activity detection.

EnergyVAD is deliberately simple and deterministic. With `echo_guard_db` set, the speech threshold
rises while the agent is talking (a residual-echo suppressor), so the agent's own voice leaking back
into the mic does not look like a barge-in.
"""

from __future__ import annotations

from dataclasses import dataclass

from .audio import FRAME_MS, rms_db


@dataclass
class EnergyVAD:
    threshold_db: float = -40.0
    echo_guard_db: float | None = None

    def threshold(self, playback_db: float | None = None) -> float:
        if self.echo_guard_db is None or playback_db is None:
            return self.threshold_db
        return max(self.threshold_db, playback_db - self.echo_guard_db)

    def is_speech(self, frame: bytes, playback_db: float | None = None) -> bool:
        return rms_db(frame) > self.threshold(playback_db)


@dataclass
class SpeechTracker:
    """Debounces per-frame VAD into speech onsets and running speech/silence durations."""

    onset_ms: int = 60
    in_speech: bool = False
    run_ms: int = 0  # consecutive speech before onset
    speech_ms: int = 0  # voiced time in the current segment
    silence_ms: int = 0  # trailing silence in the current segment

    def update(self, voiced: bool) -> bool:
        """Feed one frame; returns True on the frame where an onset is confirmed."""
        if not self.in_speech:
            self.run_ms = self.run_ms + FRAME_MS if voiced else 0
            if self.run_ms >= self.onset_ms:
                self.in_speech, self.speech_ms, self.silence_ms = True, self.run_ms, 0
                return True
            return False
        if voiced:
            self.speech_ms += FRAME_MS
            self.silence_ms = 0
        else:
            self.silence_ms += FRAME_MS
        return False

    def reset(self) -> None:
        self.in_speech, self.run_ms, self.speech_ms, self.silence_ms = False, 0, 0, 0
