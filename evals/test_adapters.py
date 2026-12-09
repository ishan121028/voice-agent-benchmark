"""Real-provider adapters exercised against local mock WebSocket servers (no network, no credits)."""

import asyncio
import base64
import json

import pytest
from websockets.asyncio.server import serve

from backend.voice.audio import ms_to_bytes, speech_like
from backend.voice.clock import Clock
from backend.voice.gpt_live import GPTLiveAgent, WebSocketLiveConnection, commentary_chunks, session_config
from backend.voice.prosody import Style
from backend.voice.stt import OpenAIRealtimeSTT
from backend.voice.tts import CartesiaTTS, TTSError


class MockServer:
    """Runs `handler(ws, server)` per connection; records every received JSON message and request headers."""

    def __init__(self, handler):
        self.handler, self.received, self.headers, self.paths = handler, [], [], []

    async def __aenter__(self):
        async def wrapped(ws):
            self.headers.append(dict(ws.request.headers))
            self.paths.append(ws.request.path)
            await self.handler(ws, self)

        self._server = await serve(wrapped, "127.0.0.1", 0)
        self.url = f"ws://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/ws"
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    async def recv(self, ws):
        msg = json.loads(await ws.recv())
        self.received.append(msg)
        return msg

    def of_type(self, kind):
        return [m for m in self.received if m.get("type") == kind]


# ---------------------------------------------------------------- OpenAI realtime transcription
async def _stt_server(ws, srv):
    first = await srv.recv(ws)
    assert first["type"] == "session.update"
    await ws.send(json.dumps({"type": "session.updated"}))
    n = 0
    async for raw in ws:
        msg = json.loads(raw)
        srv.received.append(msg)
        if msg["type"] != "input_audio_buffer.commit":
            continue
        n += 1
        item = f"item_{n}"
        if n == 1:  # normal order
            await ws.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": item, "transcript": " How is Nvidia doing? "}))
        elif n == 2:  # transcript arrives before the commit ack
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": item, "transcript": "Tell me about AMD."}))
            await ws.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))
        elif n == 3:
            await ws.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.failed",
                                      "item_id": item}))
        else:
            await ws.send(json.dumps({"type": "error", "error": {"code": "input_audio_buffer_commit_empty",
                                                                  "message": "buffer too small"}}))


async def _feed(stt, ms):
    pcm = speech_like(ms)
    for i in range(0, len(pcm), ms_to_bytes(20)):
        stt.send(pcm[i:i + ms_to_bytes(20)], 0)


async def test_openai_stt_commit_roundtrips_in_any_order():
    async with MockServer(_stt_server) as srv:
        stt = OpenAIRealtimeSTT(api_key="sk-test", url=srv.url, commit_timeout_s=3)
        await stt.start()
        try:
            texts = []
            for _ in range(4):
                await _feed(stt, 400)
                texts.append(await stt.commit())
            await _feed(stt, 40)  # too short to commit: cleared locally, never sent
            assert await stt.commit() == ""
            await asyncio.sleep(0.05)
        finally:
            await stt.close()
    assert texts == ["How is Nvidia doing?", "Tell me about AMD.", "", ""]
    assert srv.headers[0]["authorization"] == "Bearer sk-test"
    cfg = srv.received[0]["session"]["audio"]["input"]
    assert cfg["turn_detection"] is None and cfg["format"]["rate"] == 24000
    sent = b"".join(base64.b64decode(m["audio"]) for m in srv.of_type("input_audio_buffer.append"))
    assert len(sent) == 4 * ms_to_bytes(400)  # the 40 ms tail was cleared, not appended
    assert len(srv.of_type("input_audio_buffer.commit")) == 4 and srv.of_type("input_audio_buffer.clear")
    assert stt.errors and stt.audio_seconds == pytest.approx(1.64)


async def test_openai_stt_rejected_session_and_dropped_socket():
    async def reject(ws, srv):
        await srv.recv(ws)
        await ws.send(json.dumps({"type": "error", "error": {"message": "bad model"}}))

    async with MockServer(reject) as srv:
        with pytest.raises(RuntimeError, match="rejected"):
            await OpenAIRealtimeSTT(api_key="k", url=srv.url).start()

    async def drop_after_commit(ws, srv):
        await srv.recv(ws)
        await ws.send(json.dumps({"type": "session.updated"}))
        async for raw in ws:
            if json.loads(raw)["type"] == "input_audio_buffer.commit":
                await ws.close()

    async with MockServer(drop_after_commit) as srv:
        stt = OpenAIRealtimeSTT(api_key="k", url=srv.url, commit_timeout_s=5)
        await stt.start()
        await _feed(stt, 300)
        assert await asyncio.wait_for(stt.commit(), 2) == ""  # unblocked by the drop, not the timeout
        await stt.close()

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await OpenAIRealtimeSTT(api_key="", url="ws://unused").start()


# ---------------------------------------------------------------- Cartesia
def _cartesia_server(script):
    """script(text) -> list of response dicts (context_id filled in), or None to stay silent."""

    async def handler(ws, srv):
        async for raw in ws:
            msg = json.loads(raw)
            srv.received.append(msg)
            if "transcript" not in msg:
                continue
            for r in script(msg["transcript"]) or []:
                await ws.send(json.dumps({"context_id": msg["context_id"], **r}))
                await asyncio.sleep(0.01)

    return handler


def _chunk(ms):
    return {"type": "chunk", "data": base64.b64encode(speech_like(ms)).decode()}


async def test_cartesia_streams_chunks_with_style_and_headers():
    def script(text):
        if text == "boom":
            return [{"type": "error", "error": "invalid voice"}]
        return [_chunk(100), _chunk(60), {"type": "done", "done": True}]

    async with MockServer(_cartesia_server(script)) as srv:
        tts = CartesiaTTS(api_key="ck", voice_id="v1", version="2025-04-16", url=srv.url, timeout_s=2)
        await tts.start()
        try:
            audio = b"".join([c async for c in tts.stream("Hello there.", Style(speed=0.9, emotion="calm"))])
            with pytest.raises(TTSError, match="invalid voice"):
                async for _ in tts.stream("boom"):
                    pass
        finally:
            await tts.close()
    assert len(audio) == ms_to_bytes(160)
    req = srv.received[0]
    assert req["voice"] == {"mode": "id", "id": "v1"} and req["continue"] is False
    assert req["output_format"] == {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000}
    assert req["generation_config"] == Style(speed=0.9, emotion="calm").generation_config()
    assert "generation_config" not in srv.received[1]  # no style -> no config
    assert srv.headers[0]["x-api-key"] == "ck" and srv.headers[0]["cartesia-version"] == "2025-04-16"
    assert "cartesia_version=2025-04-16" in srv.paths[0]
    assert tts.chars == len("Hello there.") + len("boom")
    assert not any(m.get("cancel") for m in srv.received)  # completed streams are not cancelled


async def test_cartesia_cancels_abandoned_stream_and_times_out():
    async with MockServer(_cartesia_server(lambda t: None if t == "silent" else [_chunk(20)] * 10)) as srv:
        tts = CartesiaTTS(api_key="ck", voice_id="v1", url=srv.url, timeout_s=0.3)
        await tts.start()
        try:
            stream = tts.stream("A long answer.")
            assert await anext(stream)
            await stream.aclose()  # barge-in: playback stopped after the first chunk
            with pytest.raises(TTSError, match="no audio"):
                async for _ in tts.stream("silent"):
                    pass
            await asyncio.sleep(0.05)
        finally:
            await tts.close()
    cancels = [m for m in srv.received if m.get("cancel")]
    assert [c["context_id"] for c in cancels] == [srv.received[0]["context_id"], srv.received[2]["context_id"]]

    with pytest.raises(RuntimeError, match="CARTESIA"):
        await CartesiaTTS(api_key="ck", voice_id="", url="ws://unused").start()


async def test_cartesia_reconnects_after_server_drop():
    async def handler(ws, srv):
        async for raw in ws:
            msg = json.loads(raw)
            srv.received.append(msg)
            if len(srv.headers) == 1:
                await ws.close()  # first connection dies mid-request
                return
            await ws.send(json.dumps({"context_id": msg["context_id"], **_chunk(40)}))
            await ws.send(json.dumps({"context_id": msg["context_id"], "type": "done"}))

    async with MockServer(handler) as srv:
        tts = CartesiaTTS(api_key="ck", voice_id="v1", url=srv.url, timeout_s=2)
        await tts.start()
        try:
            with pytest.raises(TTSError, match="connection closed"):
                async for _ in tts.stream("first"):
                    pass
            await asyncio.sleep(0.05)
            audio = b"".join([c async for c in tts.stream("second")])
        finally:
            await tts.close()
    assert len(audio) == ms_to_bytes(40) and len(srv.headers) == 2


# ---------------------------------------------------------------- GPT-Live
async def test_gpt_live_delegation_roundtrip(make_service):
    """session.start -> early event -> user speech -> delegation -> grounded commentary -> audio + transcript."""
    commentary = asyncio.get_running_loop().create_future()

    async def handler(ws, srv):
        start = await srv.recv(ws)
        assert start["type"] == "session.start"
        await ws.send(json.dumps({"type": "session.rate_limits", "early": True}))
        await ws.send(json.dumps({"type": "session.started"}))
        while len(srv.of_type("session.input_audio.append")) < 1:
            await srv.recv(ws)
        await ws.send(json.dumps({"type": "session.input_transcript.delta", "delta": "How is "}))
        await ws.send(json.dumps({"type": "session.delegation.created", "delegation": {"id": "d1"}}))
        await ws.send(json.dumps({"type": "session.input_transcript.delta", "delta": "Nvidia doing?"}))
        while True:
            msg = await srv.recv(ws)
            if msg["type"] == "session.commentary.append":
                commentary.set_result(msg)
                break
        await ws.send(json.dumps({"type": "session.output_audio.delta",
                                  "delta": base64.b64encode(speech_like(50)).decode()}))
        await ws.send(json.dumps({"type": "session.output_transcript.delta", "delta": "NVIDIA revenue grew."}))
        await ws.send(json.dumps({"type": "session.usage.updated", "usage": {"seconds": 4.5}}))
        while (await srv.recv(ws))["type"] != "session.close":
            pass
        await ws.send(json.dumps({"type": "session.closed", "reason": "client", "usage": {"seconds": 5.0}}))

    async with MockServer(handler) as srv:
        conn = WebSocketLiveConnection(url=srv.url, api_key="sk-live", timeout_s=3)
        agent = GPTLiveAgent(conn, service_factory=lambda on_event: make_service(), clock=Clock(),
                             transcript_wait_ms=100, session=session_config(model="gpt-live-test", voice="v"))
        await agent.start()
        for i in range(3):
            agent.push_input(speech_like(20, seed=i), i * 20)
        msg = await asyncio.wait_for(commentary, 10)
        await asyncio.sleep(0.1)
        frames = [agent.read_output(0) for _ in range(3)]
        await agent.stop()
        await asyncio.sleep(0.05)

    assert srv.received[0]["session"]["model"] == "gpt-live-test"
    assert srv.headers[0]["authorization"] == "Bearer sk-live"
    assert msg["delegation_id"] == "d1" and "NVIDIA" in msg["content"] and msg["content"].startswith("NVIDIA's revenue")
    task = next(e for e in agent.events if e.kind == "delegation_task")
    assert task.data["text"] == "How is Nvidia doing?"  # the late transcript delta was waited for
    assert frames[0] != frames[2]  # 50 ms of audio = two whole frames then silence
    assert agent.text_log[0].text == "NVIDIA revenue grew."
    stats = agent.stats()
    assert stats["live_usage_seconds"] == 5.0 and stats["live_usage_confirmed"]  # final usage from session.closed
    assert stats["live_input_seconds"] == pytest.approx(0.06)
    assert stats["errors"] == [] and stats["live_max_buffer_ms"] == 50
    assert msg["event_id"].startswith("commentary_") and len(srv.of_type("session.close")) == 1


async def test_gpt_live_unheard_request_and_rejected_start(make_service):
    got = asyncio.get_running_loop().create_future()

    async def handler(ws, srv):
        await srv.recv(ws)
        await ws.send(json.dumps({"type": "session.started"}))
        await ws.send(json.dumps({"type": "session.delegation.created", "delegation": {"id": "d9"}}))
        await ws.send(json.dumps({"type": "error", "error": {"code": "rate_limit"}}))
        got.set_result(await srv.recv(ws))
        await ws.wait_closed()

    async with MockServer(handler):
        agent = GPTLiveAgent(WebSocketLiveConnection(url=f"ws://127.0.0.1:1/", api_key="k"),
                             service_factory=lambda on_event: make_service(), clock=Clock(), transcript_wait_ms=10)
        with pytest.raises(OSError):
            await agent.start()

    async with MockServer(handler) as srv:
        agent = GPTLiveAgent(WebSocketLiveConnection(url=srv.url, api_key="k"),
                             service_factory=lambda on_event: make_service(), clock=Clock(), transcript_wait_ms=10)
        await agent.start()
        msg = await asyncio.wait_for(got, 5)
        await agent.stop(close_timeout_s=0.3)  # server never sends session.closed
    assert msg["type"] == "session.thinking.append" and msg["delegation_id"] == "d9"
    assert agent.stats()["live_usage_confirmed"] is False
    assert "rate_limit" in agent.errors[0]

    async def reject(ws, srv):
        await srv.recv(ws)
        await ws.send(json.dumps({"type": "error", "error": {"message": "unknown model"}}))

    async with MockServer(reject) as srv:
        with pytest.raises(RuntimeError, match="unknown model"):
            await WebSocketLiveConnection(url=srv.url, api_key="k").start(session_config())


def test_commentary_is_split_under_the_append_limit():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(80))
    chunks = commentary_chunks(text, max_chars=300)
    assert all(len(c) <= 300 for c in chunks) and " ".join(chunks) == text
    assert all(c.endswith(".") for c in chunks)  # sentence-aligned
    assert commentary_chunks("Short answer.") == ["Short answer."]
    long_word_run = "word " * 200
    assert all(len(c) <= 100 for c in commentary_chunks(long_word_run, max_chars=100))


async def _echo_server(ws, srv):
    srv.received.append(await srv.recv(ws))
    await ws.send(json.dumps({"type": "session.updated"}))
    replies = iter(["Nvidia, AMD, Palantir.", "Buy Nvidia shares."])
    async for raw in ws:
        if json.loads(raw)["type"] == "input_audio_buffer.commit":
            item = f"item_{len(srv.received)}"
            srv.received.append(item)
            await ws.send(json.dumps({"type": "input_audio_buffer.committed", "item_id": item}))
            await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                      "item_id": item, "transcript": next(replies)}))


async def test_openai_stt_sends_its_prompt_and_drops_transcripts_that_recite_it():
    # On noise, a prompted transcriber recites the prompt's company names instead of returning nothing.
    async with MockServer(_echo_server) as srv:
        stt = OpenAIRealtimeSTT(api_key="k", url=srv.url, prompt="Names: Nvidia, AMD, Palantir, Tesla.")
        await stt.start()
        try:
            texts = []
            for _ in range(2):
                await _feed(stt, 400)
                texts.append(await stt.commit())
        finally:
            await stt.close()
    assert srv.received[0]["session"]["audio"]["input"]["transcription"]["prompt"].startswith("Names:")
    assert texts == ["", "Buy Nvidia shares."]
