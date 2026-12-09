"""Unit tests for the voice building blocks (no network, simulated time)."""

import asyncio

import numpy as np
import pytest

from backend.voice.audio import (
    FRAME_BYTES, SILENCE_FRAME, apply_gain, duration_ms, interleave, ms_to_bytes, normalize, read_wav, rms_db,
    speech_like, split_frames, to_bytes, write_wav,
)
from backend.voice.clock import VirtualClock
from backend.voice.endpoint import SemanticEndpoint, SilenceEndpoint, looks_complete
from backend.voice.playback import Speaker
from backend.voice.prosody import restates, split_sentences, style_for
from backend.voice.stt import FakeSTT, ScriptOracle, TimedText
from backend.voice.tts import FakeTTS, Style, synthesize_all
from backend.voice.vad import EnergyVAD, SpeechTracker


# ---------------------------------------------------------------- audio
def test_audio_levels_and_framing(tmp_path):
    pcm = speech_like(1000, seed=1, level_db=-20)
    assert duration_ms(pcm) == pytest.approx(1000, abs=1)
    assert rms_db(pcm) == pytest.approx(-20, abs=1.5)
    assert rms_db(apply_gain(pcm, -15)) == pytest.approx(-35, abs=1.5)
    assert rms_db(SILENCE_FRAME) < -100
    frames = split_frames(pcm[:-10])
    assert all(len(f) == FRAME_BYTES for f in frames) and len(frames) == 50
    stereo = interleave(pcm, SILENCE_FRAME)
    write_wav(tmp_path / "x.wav", stereo, channels=2)
    mono = read_wav(tmp_path / "x.wav")  # downmixed to mono at 24 kHz
    assert len(mono) == len(pcm) and rms_db(mono) == pytest.approx(rms_db(pcm) - 6, abs=1.5)


def test_speech_like_is_deterministic():
    assert speech_like(200, seed=7) == speech_like(200, seed=7)
    assert speech_like(200, seed=7) != speech_like(200, seed=8)


# ---------------------------------------------------------------- VAD
def test_echo_guard_raises_threshold_only_while_playing():
    vad = EnergyVAD(-40, echo_guard_db=10)
    echo = apply_gain(speech_like(20, seed=3, level_db=-20), -15)  # ~ -35 dBFS
    assert EnergyVAD(-40).is_speech(echo, playback_db=-20)  # naive VAD hears its own echo
    assert not vad.is_speech(echo, playback_db=-20)
    assert vad.is_speech(echo, playback_db=-120)  # same level counts as speech when the agent is silent
    user = speech_like(20, seed=4, level_db=-18)
    assert vad.is_speech(user, playback_db=-20)


def test_noise_floor_ignores_steady_room_noise_but_not_speech():
    vad = EnergyVAD(-40, noise_margin_db=10)
    hum = normalize(to_bytes(np.random.default_rng(5).normal(0, 1000, 48000)), -32)  # a fan boosted by auto-gain
    assert all(EnergyVAD(-40).is_speech(f) for f in split_frames(hum))  # a fixed gate hears it as speech
    heard = [vad.is_speech(f) for f in split_frames(hum)]
    assert not any(heard[25:])  # after the half-second calibration
    speech = [vad.is_speech(f) for f in split_frames(speech_like(1000, seed=6, level_db=-15))]
    assert sum(speech) > 0.8 * len(speech)


def test_speech_tracker_debounces_onset():
    tr = SpeechTracker(onset_ms=60)
    assert [tr.update(v) for v in (True, True, False, True, True, True)] == [False] * 5 + [True]
    tr.update(False)
    tr.update(False)
    assert tr.in_speech and tr.silence_ms == 40 and tr.speech_ms == 60


# ---------------------------------------------------------------- endpointing
@pytest.mark.parametrize("text,done", [
    ("Tell me about Nvidia.", True),
    ("Can you tell me about", False),
    ("What about Apple?", True),
    ("Yes, class A.", True),
    ("I want the numbers for", False),
    ("so um", False),
    ("", False),
    ("Nvidia and,", False),
])
def test_looks_complete(text, done):
    assert looks_complete(text) is done


def test_endpoint_policies():
    assert SilenceEndpoint(800).decide(799, None) == "wait"
    assert SilenceEndpoint(800).decide(800, None) == "end"
    sem = SemanticEndpoint(250, 1500)
    assert sem.decide(100, None) == "wait"
    assert sem.decide(260, None) == "probe"
    assert sem.decide(260, "Tell me about Nvidia.") == "end"
    assert sem.decide(900, "Can you tell me about") == "wait"
    assert sem.decide(1500, "Can you tell me about") == "end"


# ---------------------------------------------------------------- prosody
def test_split_sentences_keeps_abbreviations_and_merges_fragments():
    text = ("Here's NVIDIA Corp. based on filings. Revenue was $96.2 billion, up 105.3%. Ok. "
            "Net income was $59.7 billion.")
    parts = split_sentences(text)
    assert parts[0].startswith("Here's NVIDIA Corp. based")
    assert "Ok." in parts[1] or "Ok." in parts[2]  # short fragment merged, not spoken alone
    assert " ".join(parts) == text
    assert split_sentences("") == []


def test_style_for_kinds():
    assert style_for("Sure.", "ack").speed > 1
    assert style_for("Revenue was $96.2 billion.", "answer").speed < 1
    assert style_for("I couldn't find that.", "answer").emotion is not None
    assert style_for("Which one did you mean?", "question").speed == 1.0
    assert Style().generation_config() == {} or Style().generation_config() is None


def test_restates_detects_repeated_preface():
    assert restates("Here's NVIDIA Corporation, based on its SEC filings.",
                    "Pulling up NVIDIA Corporation's SEC filings.")
    assert not restates("Revenue for the quarter was $96.2 billion.", "Pulling up NVIDIA Corporation's SEC filings.")
    assert not restates("", "anything")


# ---------------------------------------------------------------- STT oracle / fake STT
def test_oracle_assigns_each_span_once():
    o = ScriptOracle([TimedText(0, 1000, "Can you tell me about"), TimedText(2100, 3000, "AMD?")])
    assert o.text_for(0, 1500) == "Can you tell me about"
    assert o.text_for(1500, 3500) == "AMD?"
    assert o.text_for(0, 3500) == "Can you tell me about AMD?"
    assert o.text_for(3500, 4000) == ""


async def test_fake_stt_commit_window_and_latency():
    clock = VirtualClock()
    clock.reset()
    stt = FakeSTT(ScriptOracle([TimedText(0, 400, "hello there")]), clock, latency_ms=250)
    for t in range(0, 500, 20):
        stt.send(SILENCE_FRAME, t)
    task = asyncio.ensure_future(stt.commit())
    await clock.advance_to(240)
    assert not task.done()
    await clock.advance_to(260)
    assert task.result() == "hello there"
    stt.send(SILENCE_FRAME, 600)
    assert await stt.commit() == ""  # < 100 ms of audio is not committed
    clock.release()


# ---------------------------------------------------------------- clocks / TTS
async def test_virtual_clock_orders_timers_and_releases():
    clock = VirtualClock()
    clock.reset()
    seen = []

    async def sleeper(ms, tag):
        await clock.sleep_ms(ms)
        seen.append((tag, clock.now_ms()))

    tasks = [asyncio.ensure_future(sleeper(ms, tag)) for ms, tag in ((300, "c"), (100, "a"), (200, "b"))]
    await clock.advance_to(250)
    assert seen == [("a", 100), ("b", 200)]
    assert clock.now_ms() == 250
    clock.release()
    await asyncio.gather(*tasks)
    assert [s[0] for s in seen] == ["a", "b", "c"]
    await clock.sleep_ms(10_000)  # released: no longer blocks


async def test_virtual_clock_waits_for_executor_work():
    clock = VirtualClock()
    clock.reset()
    loop = asyncio.get_running_loop()
    done_at = []

    async def worker():
        await loop.run_in_executor(None, lambda: sum(range(10_000)))
        done_at.append(clock.now_ms())

    task = asyncio.ensure_future(worker())
    await clock.advance_to(20)
    assert done_at == [0.0]  # thread work finished before simulated time moved on
    await task
    clock.release()


async def test_fake_tts_streams_faster_than_realtime():
    clock = VirtualClock()
    clock.reset()
    tts = FakeTTS(clock, ms_per_char=62, first_chunk_ms=180, realtime_factor=0.2)
    text = "x" * 100  # 6.2 s of audio
    task = asyncio.ensure_future(synthesize_all(tts, text, None))
    t = 0
    while not task.done():
        t += 20
        await clock.advance_to(t)
    assert duration_ms(task.result()) == pytest.approx(6200, abs=25)
    assert 180 + 0.2 * 6000 - 40 <= t <= 180 + 0.2 * 6200 + 40
    assert tts.chars == 100
    clock.release()


# ---------------------------------------------------------------- speaker
def _drain(spk: Speaker, t0: int, n: int) -> list[bytes]:
    return [spk.read_frame(t0 + 20 * i) for i in range(n)]


def test_speaker_plays_in_order_and_logs_text():
    spk = Speaker()
    a = spk.play("ack", "Sure.", speech_like(100, seed=1))
    b = spk.play("answer", "Revenue rose.", speech_like(200, seed=2))
    assert spk.holding_floor
    frames = _drain(spk, 0, 20)
    assert all(rms_db(f) > -60 for f in frames[:15]) and all(f == SILENCE_FRAME for f in frames[16:])
    assert (a.start_ms, b.start_ms) == (0, 100)
    assert [(e.t_ms, e.text, e.end_ms) for e in spk.text_log] == [(0, "Sure.", 100), (100, "Revenue rose.", 300)]
    assert not spk.holding_floor


def test_speaker_flush_truncates_heard_text():
    spk = Speaker()
    text = "one two three four five six seven eight nine ten"
    seg = spk.play("answer", text, speech_like(2000, seed=1))
    spk.play("answer", "never heard", speech_like(500, seed=2))
    _drain(spk, 0, 50)  # 1000 ms of 2000
    cut = spk.flush(1000)
    assert len(cut) == 2 and seg.interrupted and seg.end_ms == 1000
    heard = seg.played_text()
    assert heard and text.startswith(heard) and len(heard) < len(text)
    assert [e.text for e in spk.text_log] == [heard] and spk.text_log[0].end_ms == 1000
    assert spk.read_frame(1020) == SILENCE_FRAME and not spk.holding_floor


def test_speaker_kinds_flush_keeps_others_and_underrun_is_silent():
    spk = Speaker()
    bc = spk.play("backchannel", "Mm-hmm.", speech_like(200, seed=1))
    streaming = spk.open("answer", "streaming text")
    assert spk.read_frame(0) != SILENCE_FRAME
    spk.flush(20, kinds={"answer"})
    assert streaming.interrupted and not bc.interrupted
    spk2 = Speaker()
    seg = spk2.open("answer", "slow tts")
    assert spk2.read_frame(0) == SILENCE_FRAME and seg.start_ms is None  # nothing buffered yet
    spk2.append(seg, speech_like(40, seed=1))
    assert spk2.read_frame(20) != SILENCE_FRAME and seg.start_ms == 20
    assert ms_to_bytes(20) == FRAME_BYTES
