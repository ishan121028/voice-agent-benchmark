"""Agent loudspeaker: a frame-accurate output queue that knows exactly which words were heard.

The harness (or a sound card) pulls one 20 ms frame per tick. Each queued utterance is a `Segment`; when
playback is flushed by a barge-in, segments record how much was played so history can be truncated.
"""

from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass, field

from .audio import FRAME_BYTES, SILENCE_FRAME, apply_gain, rms_db

# Kinds that make up an agent response; backchannels are side-channel and never "hold the floor".
FLOOR_KINDS = {"answer", "question", "info", "ack", "filler"}
_ids = itertools.count(1)


@dataclass
class Segment:
    kind: str
    text: str
    turn: int = 0
    gain_db: float = 0.0
    id: int = field(default_factory=lambda: next(_ids))
    audio: bytearray = field(default_factory=bytearray)
    closed: bool = False  # no more audio will be appended
    played_bytes: int = 0
    start_ms: float | None = None
    end_ms: float | None = None
    interrupted: bool = False

    @property
    def total_bytes(self) -> int:
        return len(self.audio)

    @property
    def finished(self) -> bool:
        return self.interrupted or (self.closed and self.played_bytes >= self.total_bytes)

    def played_text(self) -> str:
        """Words heard so far, assuming roughly uniform speaking rate within the segment."""
        if self.closed and self.played_bytes >= self.total_bytes:
            return self.text
        if not self.total_bytes or not self.played_bytes:
            return ""
        if self.closed:
            chars = int(len(self.text) * min(1.0, self.played_bytes / self.total_bytes))
        else:  # still streaming: estimate from elapsed audio at ~16 characters per second
            chars = int(self.played_bytes / 48 / 62)
        head = self.text[:chars]
        return head if chars >= len(self.text) else head.rsplit(" ", 1)[0] if " " in head else ""


@dataclass
class TextEvent:
    t_ms: float
    text: str
    kind: str
    end_ms: float | None = None  # when the text finished (or was cut); None for instantaneous word events


class Speaker:
    def __init__(self) -> None:
        self._queue: collections.deque[Segment] = collections.deque()
        self.history: list[Segment] = []
        self.text_log: list[TextEvent] = []
        self._events: dict[int, TextEvent] = {}
        self.duck_db = 0.0
        self.paused = False  # hold the current position (the user may only be saying "mhm")
        self._recent_db: collections.deque[float] = collections.deque(maxlen=5)

    def open(self, kind: str, text: str, *, turn: int = 0, gain_db: float = 0.0) -> Segment:
        seg = Segment(kind=kind, text=text, turn=turn, gain_db=gain_db)
        self._queue.append(seg)
        self.history.append(seg)
        return seg

    def play(self, kind: str, text: str, pcm: bytes, *, turn: int = 0, gain_db: float = 0.0) -> Segment:
        seg = self.open(kind, text, turn=turn, gain_db=gain_db)
        seg.audio += pcm
        seg.closed = True
        return seg

    @staticmethod
    def append(seg: Segment, pcm: bytes) -> None:
        if not seg.interrupted:
            seg.audio += pcm

    @staticmethod
    def close(seg: Segment) -> None:
        seg.closed = True

    @property
    def holding_floor(self) -> bool:
        """True while a response (not a backchannel) is queued or audible."""
        return any(s.kind in FLOOR_KINDS and not s.finished for s in self._queue)

    @property
    def playback_db(self) -> float:
        """Loudest recent output frame; used by echo-aware VAD."""
        return max(self._recent_db, default=-120.0)

    def read_frame(self, t_ms: float) -> bytes:
        while self._queue and self._queue[0].finished:
            done = self._queue.popleft()
            if done.end_ms is None:
                done.end_ms = t_ms
        frame = SILENCE_FRAME
        if self._queue and not self.paused:
            seg = self._queue[0]
            chunk = bytes(seg.audio[seg.played_bytes : seg.played_bytes + FRAME_BYTES])
            if len(chunk) == FRAME_BYTES or (seg.closed and chunk):
                if seg.start_ms is None:
                    seg.start_ms = t_ms
                    if seg.text:
                        ev = TextEvent(t_ms, seg.text, seg.kind)
                        self.text_log.append(ev)
                        self._events[seg.id] = ev
                seg.played_bytes += len(chunk)
                frame = apply_gain(chunk.ljust(FRAME_BYTES, b"\0"), seg.gain_db + self.duck_db)
                if seg.finished:
                    seg.end_ms = t_ms + 20
                    if (ev := self._events.pop(seg.id, None)) is not None:
                        ev.end_ms = seg.end_ms
            # else: underrun while TTS is still streaming -> silence this tick
        self._recent_db.append(rms_db(frame))
        return frame

    def flush(self, t_ms: float, *, kinds: set[str] | None = None) -> list[Segment]:
        """Stop and drop queued audio (all kinds by default). Returns the segments that were cut."""
        kept: collections.deque[Segment] = collections.deque()
        cut: list[Segment] = []
        for seg in self._queue:
            if kinds is not None and seg.kind not in kinds:
                kept.append(seg)
                continue
            if not seg.finished:
                if (ev := self._events.pop(seg.id, None)) is not None:  # heard only part of it
                    ev.text, ev.end_ms = seg.played_text(), t_ms
                seg.interrupted = True
                seg.end_ms = t_ms if seg.start_ms is not None else None
                cut.append(seg)
        self._queue = kept
        self.duck_db, self.paused = 0.0, False
        return cut
