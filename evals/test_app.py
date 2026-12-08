"""ParalinGPT-style tone tags, per-user memory, and the founder web app (sign-in, memory API, call socket)."""

import json

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.app.server import Settings, create_app
from backend.core import paralinguistics as para
from backend.core.llm import RuleBasedLLM
from backend.core.memory import MemoryStore, UserMemory, connect
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer
from backend.voice.audio import SILENCE_FRAME
from backend.voice.clock import VirtualClock
from backend.voice.playback import TextEvent
from backend.voice.stt import ScriptOracle
from backend.voice.tts import OpenAITTS, Style
from benchmarks.arms import build_agent
from benchmarks.cost import Providers
from benchmarks.harness import run_scenario
from benchmarks.scenario import scenario_from_dict
from benchmarks.user_audio import SyntheticVoice


# ---------------------------------------------------------------- paralinguistic tags
def test_parse_reads_the_tag_and_maps_unknown_labels_to_neutral():
    attrs, rest = para.parse("<<user=anxious; reply=reassuring>> It's okay.")
    assert (attrs.user, attrs.reply, rest) == ("anxious", "reassuring", "It's okay.")
    attrs, rest = para.parse("<<user=ecstatic; reply=giddy>>Hi")
    assert (attrs.user, attrs.reply, rest) == ("neutral", "neutral", "Hi")
    assert para.parse("No tag here.") == (None, "No tag here.")


@pytest.mark.parametrize("chunks", [["<<user=happy; reply=upbeat>> Revenue grew."],
                                    ["<<us", "er=happy; re", "ply=upbeat>", "> Revenue", " grew."]])
def test_tag_stripper_hides_the_tag_from_streamed_text(chunks):
    out, seen = [], []
    s = para.TagStripper(out.append, seen.append)
    for c in chunks:
        s.feed(c)
    s.finish()
    assert "".join(out) == "Revenue grew." and seen == [para.Attributes("happy", "upbeat")]


def test_tag_stripper_passes_untagged_text_through():
    out, seen = [], []
    s = para.TagStripper(out.append, seen.append)
    s.feed("Revenue grew.")
    s.finish()
    assert "".join(out) == "Revenue grew." and seen == []


async def test_service_strips_tags_and_reports_tone(snapshot):
    events = []
    provider = FixtureProvider(snapshot)
    svc = ResearchService(RuleBasedLLM(), provider, today=provider.today, tracer=Tracer(),
                          on_event=lambda k, p: events.append((k, p)), paralinguistic=True)
    resp = await svc.handle_utterance("s", "Ugh, this is confusing. Tell me about Nvidia.")
    assert "<<" not in resp["spoken_text"] and resp["citations"]
    tones = [p for k, p in events if k == "tone"]
    assert tones and tones[-1]["user"] in para.USER_STATES and tones[-1]["reply"] in para.REPLY_STYLES
    assert resp["tone"]["reply"] == tones[-1]["reply"]


def test_openai_tts_uses_one_feeling_note_for_the_whole_reply():
    text = OpenAITTS.instructions(Style(feeling="reassuring", tone="sounds rushed"))
    assert OpenAITTS.FEELING_NOTES["reassuring"] in text and "rushed" not in text


async def test_enhanced_cascade_speaks_the_reply_with_its_predicted_feeling(snapshot):
    scn = scenario_from_dict({"id": "tone", "description": "tone tag reaches TTS", "turns": [
        {"id": "a", "trigger": {"on": "start", "delay_ms": 200}, "segments": [{"text": "Tell me about Nvidia."}],
         "expect": {"mentions": ["NVIDIA"]}}]})
    clock, oracle = VirtualClock(), ScriptOracle()
    agent = build_agent("enhanced", providers=Providers(), clock=clock, oracle=oracle, snapshot=snapshot)
    await run_scenario(scn, agent, clock=clock, oracle=oracle, voice=SyntheticVoice())
    feelings = {style.feeling for _, style in agent.tts.requests if style}
    assert feelings & set(para.REPLY_STYLES)
    assert all("<<" not in text for text, _ in agent.tts.requests)


# ---------------------------------------------------------------- memory
@pytest.fixture
def memory(tmp_path):
    return MemoryStore(connect(tmp_path / "m.db"))


def test_memory_is_per_user_deduplicated_and_forgettable(memory):
    sam, other = UserMemory(memory, 1), UserMemory(memory, 2)
    assert sam.prompt() is None
    sam.remember("I own AMD and Apple")
    sam.remember("i own amd and apple")
    sam.note_topics(["NVIDIA Corporation"])
    assert len(memory.recall(1, "note")) == 1
    assert "own amd and apple" in sam.prompt().lower() and "NVIDIA Corporation" in sam.prompt()
    assert other.prompt() is None
    assert len(sam.forget("that I own Apple")) == 1
    assert memory.recall(1, "note") == []


async def test_agent_remembers_across_calls(snapshot, memory):
    provider = FixtureProvider(snapshot)
    user = UserMemory(memory, 7)
    first = ResearchService(RuleBasedLLM(), provider, today=provider.today, memory=user)
    await first.handle_utterance("a", "Remember I own AMD and Apple.")
    assert any("AMD" in m.text for m in memory.recall(7, "note"))
    second = ResearchService(RuleBasedLLM(), provider, today=provider.today, memory=user)
    await second.handle_utterance("b", "Tell me about Nvidia.")
    assert await second.companies("b") == ["NVIDIA Corporation"]


# ---------------------------------------------------------------- web app
class QuietAgent:
    """Stands in for the voice stack: says one line, then waits."""

    def __init__(self) -> None:
        self.text_log = [TextEvent(0, "Hi, what would you like to know?", "answer")]
        self.session_id = "call"
        self.service = self
        self.heard = 0

    async def companies(self, session_id):
        return ["Apple Inc."]

    async def start(self):
        pass

    async def stop(self):
        pass

    def push_input(self, frame, t_ms):
        self.heard += frame != SILENCE_FRAME

    def read_output(self, t_ms):
        return SILENCE_FRAME


@pytest.fixture
def app(tmp_path):
    made = []

    def factory(arm, clock, memory):
        made.append((arm, memory))
        return QuietAgent()

    settings = Settings(db_path=str(tmp_path / "app.db"), invite_code="let-me-in", max_call_minutes=0.01,
                        minutes_per_day={"cascade": 60, "live": 20})
    client = TestClient(create_app(factory, settings), base_url="http://testserver")
    client.made = made
    return client


def _signup(client, email="sam@example.com", invite=None):
    return client.post("/api/signup", json={"email": email, "name": "Sam", "password": "correct horse",
                                            "invite": invite})


def test_first_account_needs_no_invite_and_later_ones_do(app):
    assert app.get("/api/signup").json()["first_account"] is True
    assert _signup(app).status_code == 200
    assert app.get("/api/me").json()["name"] == "Sam"
    other = TestClient(app.app, base_url="http://testserver")
    assert _signup(other, "kim@example.com").status_code == 403
    assert _signup(other, "kim@example.com", invite="let-me-in").status_code == 200


def test_sign_in_sign_out_and_pages(app):
    assert app.get("/", follow_redirects=False).headers["location"] == "/login"
    _signup(app)
    assert app.get("/").status_code == 200 and "Cascade" in app.get("/").text
    app.post("/api/logout")
    assert app.get("/api/me").status_code == 401
    assert app.post("/api/login", json={"email": "sam@example.com", "password": "wrong pass"}).status_code == 401
    r = app.post("/api/login", json={"email": "SAM@example.com", "password": "correct horse"})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()


def test_repeated_wrong_passwords_are_slowed_down(app):
    _signup(app)
    codes = [app.post("/api/login", json={"email": "sam@example.com", "password": "nope-nope"}).status_code
             for _ in range(11)]
    assert codes[-1] == 429


def test_memory_api_adds_lists_and_forgets(app):
    _signup(app)
    mem = app.post("/api/memories", json={"text": "I run a fintech startup"}).json()
    assert [n["text"] for n in mem["notes"]] == ["I run a fintech startup"]
    mem = app.delete(f"/api/memories/{mem['notes'][0]['id']}").json()
    assert mem["notes"] == []
    assert app.delete("/api/memories/999").status_code == 404


def test_call_needs_sign_in(app):
    with app.websocket_connect("/ws?mode=cascade") as ws:
        assert json.loads(ws.receive_text()) == {"type": "error", "message": "Please sign in again."}
    assert app.made == []


def test_call_rejects_other_sites(app):
    _signup(app)
    with pytest.raises(WebSocketDisconnect):
        with app.websocket_connect("/ws?mode=live", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()


def test_call_runs_the_right_agent_and_saves_topics(app):
    _signup(app)
    with app.websocket_connect("/ws?mode=cascade") as ws:
        ws.send_bytes(b"\x01\x00" * 480)
        seen = []
        while True:
            msg = ws.receive()
            if msg.get("text"):
                seen.append(json.loads(msg["text"]))
                if seen[-1]["type"] == "ended":
                    break
    assert seen[0]["type"] == "ready" and any(m["type"] == "text" for m in seen)
    arm, memory = app.made[0]
    assert arm == "enhanced" and isinstance(memory, UserMemory)
    calls = app.get("/api/calls").json()["calls"]
    assert calls[0]["mode"] == "cascade" and calls[0]["topics"] == ["Apple Inc."]
    assert [t["text"] for t in app.get("/api/memories").json()["topics"]] == ["Apple Inc."]
