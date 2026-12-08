"""Interface shared by every arm, so the replay harness can drive them identically."""

from __future__ import annotations

from typing import Any, Protocol

from .playback import TextEvent


class VoiceAgent(Protocol):
    name: str

    async def start(self) -> None: ...

    def push_input(self, frame: bytes, t_ms: float) -> None:
        """Deliver one 20 ms mic frame captured at session time t_ms. Must not block."""

    def read_output(self, t_ms: float) -> bytes:
        """Return the 20 ms loudspeaker frame for session time t_ms (silence if idle). Must not block."""

    async def stop(self) -> None: ...

    @property
    def busy(self) -> bool:
        """True while a reply is being prepared (research, LLM, TTS), even if the agent is silent."""

    @property
    def text_log(self) -> list[TextEvent]:
        """What the agent said and when it became audible."""

    def stats(self) -> dict[str, Any]:
        """Usage counters for cost accounting plus arm-specific diagnostics."""
