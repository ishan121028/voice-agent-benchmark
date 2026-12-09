"""Frame-level voice activity detection.

EnergyVAD is deliberately simple and deterministic. With `echo_guard_db` set, the speech threshold
rises while the agent is talking (a residual-echo suppressor), so the agent's own voice leaking back
into the mic does not look like a barge-in. With `noise_margin_db` set, it also tracks the room's
background level (falls quickly, rises slowly) and only counts frames that clear it by that margin, so
a fan, typing, or a browser's auto-gain lifting the noise in quiet moments doesn't start a turn.
"""

from __future__ import annotations

from dataclasses import dataclass

from .audio import FRAME_MS, rms_db


@dataclass
class EnergyVAD:
    threshold_db: float = -40.0
    echo_guard_db: float | None = None
    noise_margin_db: float | None = None
    floor_rise_db: float = 0.05  # per frame (2.5 dB/s); the quiet gaps between words pull it back down
    floor_fall: float = 0.2  # fraction of the gap closed per frame when the room gets quieter
    warmup_frames: int = 25  # the first half second sets the floor to the quietest frame heard

    def __post_init__(self) -> None:
        self._base_floor = self.threshold_db - (self.noise_margin_db or 0.0)
        self.floor_db = self._base_floor
        self._frames = 0

    def threshold(self, playback_db: float | None = None) -> float:
        level = self.threshold_db
        if self.noise_margin_db is not None:
            level = max(level, self.floor_db + self.noise_margin_db)
        if self.echo_guard_db is None or playback_db is None:
            return level
        return max(level, playback_db - self.echo_guard_db)

    def is_speech(self, frame: bytes, playback_db: float | None = None) -> bool:
        db = rms_db(frame)
        voiced = db > self.threshold(playback_db)
        if self.noise_margin_db is not None:
            self._frames += 1
            if self._frames == 1:
                self.floor_db = db
            elif self._frames <= self.warmup_frames:
                self.floor_db = min(self.floor_db, db)
            elif db < self.floor_db:
                self.floor_db += (db - self.floor_db) * self.floor_fall
            else:
                self.floor_db += self.floor_rise_db
            self.floor_db = max(self.floor_db, self._base_floor)
        return voiced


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
