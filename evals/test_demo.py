"""Browser demo server and the OpenAI TTS alternative, without any network calls to paid APIs."""

import asyncio
import json

import httpx
import pytest
from websockets.asyncio.client import connect

from backend.demo import DemoSession, serve_demo
from backend.voice.audio import FRAME_BYTES, SILENCE_FRAME
from backend.voice.playback import TextEvent
from backend.voice.tts import OpenAITTS, Style, TTSError
from benchmarks.cost import Prices, Providers, estimate, run_cost


class EchoAgent:
    """Plays back whatever it last heard and logs one line once it hears anything."""

    name = "echo"

    def __init__(self) -> None:
        self.last, self.log, self.started, self.stopped = SILENCE_FRAME, [], False, False

    async def start(self) -> None:
        await asyncio.sleep(0.1)  # like a real connect: the user may already be talking
        self.started = True

    def push_input(self, frame: bytes, t_ms: float) -> None:
        self.last = frame
        if frame != SILENCE_FRAME and not self.log:
            self.log.append(TextEvent(t_ms, "heard you", "answer"))

    def read_output(self, t_ms: float) -> bytes:
        return self.last

    async def stop(self) -> None:
        self.stopped = True

    @property
    def busy(self) -> bool:
        return False

    @property
    def text_log(self):
        return self.log

    def stats(self):
        return {"frames": 1}


def test_feed_reassembles_frames_across_message_boundaries():
    s = DemoSession(EchoAgent(), clock=None, send=None, max_ms=1000)
    s.feed(b"\x01" * (FRAME_BYTES + 100))
    s.feed(b"\x02" * (FRAME_BYTES - 100))
    assert [len(f) for f in s.mic] == [FRAME_BYTES, FRAME_BYTES]
    assert s.mic[1][:100] == b"\x01" * 100 and s.mic[1][100:] == b"\x02" * (FRAME_BYTES - 100)


async def test_server_streams_agent_audio_and_transcript():
    agents = []

    def factory(arm, clock):
        agents.append(EchoAgent())
        return agents[-1]

    server = await serve_demo("127.0.0.1", 0, factory, arms=("echo",), max_minutes=0.02)  # 1.2 s cap
    port = server.sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient() as http:
            page = await http.get(f"http://127.0.0.1:{port}/")
            assert page.status_code == 200 and "Voice agent demo" in page.text
            assert (await http.get(f"http://127.0.0.1:{port}/nope")).status_code == 404

        async with connect(f"ws://127.0.0.1:{port}/ws?arm=nope") as ws:
            with pytest.raises(Exception):
                await asyncio.wait_for(ws.recv(), 2)
            assert ws.close_code == 1008

        early, tone = bytes([9, 0]) * (FRAME_BYTES // 2), bytes([7, 0]) * (FRAME_BYTES // 2)
        audio, texts, ended, ready_at = [], [], None, None
        async with connect(f"ws://127.0.0.1:{port}/ws?arm=echo") as ws:
            await ws.send(early * 3)  # spoken before the agent was ready: must be dropped
            async for msg in ws:
                if isinstance(msg, bytes):
                    audio.append(msg)
                else:
                    m = json.loads(msg)
                    texts += [m] if m["type"] == "text" else []
                    if m["type"] == "ready":
                        ready_at = len(audio)
                        for _ in range(5):
                            await ws.send(tone)
                    if m["type"] == "ended":
                        ended = m
        assert ready_at == 0 and early not in audio
        assert tone in audio and all(len(f) == FRAME_BYTES for f in audio)
        assert texts[-1]["log"][0]["text"] == "heard you"
        assert ended["reason"] == "time limit reached" and ended["stats"] == {"frames": 1}
        assert agents[-1].started and agents[-1].stopped
    finally:
        server.close()
        await server.wait_closed()


class _FakeSpeech:
    def __init__(self, chunks, fail=False):
        self.chunks, self.fail, self.kwargs = chunks, fail, None
        self.with_streaming_response = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        outer = self

        class Resp:
            async def __aenter__(self):
                if outer.fail:
                    raise RuntimeError("401 bad key")
                return self

            async def __aexit__(self, *a):
                return False

            async def iter_bytes(self):
                for c in outer.chunks:
                    yield c
        return Resp()


class _FakeClient:
    def __init__(self, speech):
        self.audio = type("A", (), {"speech": speech})()


async def test_openai_tts_keeps_samples_whole_and_wraps_errors():
    speech = _FakeSpeech([b"\x01\x02\x03", b"\x04\x05", b"\x06"])
    tts = OpenAITTS(client=_FakeClient(speech))
    out = [c async for c in tts.stream("Hello there.", Style(speed=1.2, emotion="calm"))]
    assert all(len(c) % 2 == 0 for c in out) and b"".join(out) == b"\x01\x02\x03\x04\x05\x06"
    assert tts.chars == len("Hello there.")
    instr = speech.kwargs["instructions"]
    assert speech.kwargs["response_format"] == "pcm" and "quicker" in instr
    assert instr.startswith(OpenAITTS.PERSONA) and "Tone: calm" not in instr  # one persona, no raw labels

    with pytest.raises(TTSError, match="bad key"):
        [c async for c in OpenAITTS(client=_FakeClient(_FakeSpeech([], fail=True))).stream("Hi")]


def test_openai_tts_is_billed_to_openai():
    p = Prices()
    cost = run_cost({"tts_chars": 2000}, Providers(tts="openai"), p)
    assert cost["openai_usd"] == pytest.approx(2 * p.openai_tts_usd_per_1k_chars) and cost["tts_chars"] == 2000
    assert estimate(["enhanced"], 1, 1, Providers(tts="openai"), p) > estimate(["enhanced"], 1, 1, Providers(), p)


def test_a_backlog_of_mic_audio_is_caught_up_by_skipping_pauses_not_words():
    # Live failure: after a stall (or a network burst) the oldest 300 ms of audio, "Buy", was evicted and
    # "Buy Nvidia shares" was heard as "Nvidia shares".
    from backend.voice.audio import speech_like

    s = DemoSession(EchoAgent(), clock=None, send=None, max_ms=1000)
    words = speech_like(400) + bytes(FRAME_BYTES * 10) + speech_like(400, seed=1)  # 1 s arrives at once
    s.feed(words)
    out = b"".join(s._next_frame() for _ in range(40))
    speech = [words[i:i + FRAME_BYTES] for i in range(0, len(words), FRAME_BYTES) if any(words[i:i + FRAME_BYTES])]
    assert all(f in out for f in speech) and s.skipped == 10 and not s.mic
