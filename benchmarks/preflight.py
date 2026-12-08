"""Free pre-flight checks before spending credits: keys present, models visible to this key, Cartesia voice exists.

    uv run python -m benchmarks.preflight            # metadata GETs only; costs nothing
    uv run python -m benchmarks.preflight --smoke    # also opens each real socket for a few seconds (~$0.01)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Callable

import httpx

from backend.voice.audio import SILENCE_FRAME, speech_like, split_frames

from .env import load_env

OPENAI_BASE = "https://api.openai.com/v1"
CARTESIA_BASE = "https://api.cartesia.ai"

Check = tuple[str, bool, str]


def _models() -> dict[str, str]:
    return {
        "OPENAI_LLM_MODEL": os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini"),
        "OPENAI_STT_MODEL": os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
        "GPT_LIVE_MODEL": os.getenv("GPT_LIVE_MODEL", "gpt-live-1.1"),
    }


def check_env() -> list[Check]:
    out = []
    for key in ("OPENAI_API_KEY", "CARTESIA_API_KEY", "CARTESIA_VOICE_ID"):
        out.append((f"env {key}", bool(os.getenv(key)), "set" if os.getenv(key) else "missing"))
    return out


def check_remote(client: httpx.Client) -> list[Check]:
    out: list[Check] = []
    key = os.getenv("OPENAI_API_KEY", "")
    if key:
        for name, model in _models().items():
            try:
                r = client.get(f"{OPENAI_BASE}/models/{model}", headers={"Authorization": f"Bearer {key}"})
                out.append((f"{name}={model}", r.status_code == 200, _detail(r)))
            except httpx.HTTPError as exc:
                out.append((f"{name}={model}", False, repr(exc)))
    ck, voice = os.getenv("CARTESIA_API_KEY", ""), os.getenv("CARTESIA_VOICE_ID", "")
    if ck and voice:
        version = os.getenv("CARTESIA_VERSION", "2025-04-16")
        try:
            r = client.get(f"{CARTESIA_BASE}/voices/{voice}",
                           headers={"Authorization": f"Bearer {ck}", "X-API-Key": ck, "Cartesia-Version": version})
            out.append((f"Cartesia voice {voice} (version {version})", r.status_code == 200, _detail(r)))
        except httpx.HTTPError as exc:
            out.append(("Cartesia voice", False, repr(exc)))
    return out


def _detail(r: httpx.Response) -> str:
    if r.status_code == 200:
        return "ok"
    try:
        err = r.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else err
    except Exception:
        msg = r.text[:200]
    return f"HTTP {r.status_code}: {msg}"


async def smoke() -> list[Check]:
    """Open each real socket briefly. Each step is bounded; total spend is about one cent."""
    from backend.voice.gpt_live import WebSocketLiveConnection, session_config
    from backend.voice.stt import OpenAIRealtimeSTT
    from backend.voice.tts import CartesiaTTS

    out: list[Check] = []

    async def step(name: str, fn: Callable[[], object]) -> None:
        try:
            detail = await asyncio.wait_for(fn(), timeout=20)  # type: ignore[arg-type]
            out.append((name, True, str(detail)))
        except Exception as exc:
            out.append((name, False, repr(exc)[:300]))

    async def tts() -> str:
        t = CartesiaTTS()
        await t.start()
        try:
            n = 0
            async for chunk in t.stream("Preflight check."):
                n += len(chunk)
        finally:
            await t.close()
        if not n:
            raise RuntimeError("no audio")
        return f"{n} bytes of audio"

    async def stt() -> str:
        s = OpenAIRealtimeSTT()
        await s.start()
        try:
            for f in split_frames(speech_like(600)):
                s.send(f, 0)
            text = await s.commit()
        finally:
            await s.close()
        return f"session ok, commit returned {text!r} (synthetic buzz, empty text is fine)"

    async def live() -> str:
        conn = WebSocketLiveConnection()
        await conn.start(session_config())
        try:
            import base64
            await conn.send({"type": "session.input_audio.append",
                             "audio": base64.b64encode(SILENCE_FRAME * 25).decode()})
            seen: list[str] = []

            async def collect() -> None:
                async for ev in conn.events():
                    seen.append(ev.get("type", "?"))
                    if ev.get("type") == "error":
                        raise RuntimeError(ev)

            try:
                await asyncio.wait_for(collect(), timeout=3)
            except asyncio.TimeoutError:
                pass
        finally:
            await conn.close()
        return f"session started; events: {sorted(set(seen)) or 'none'}"

    await step("Cartesia TTS stream", tts)
    await step("OpenAI realtime transcription session", stt)
    await step("GPT-Live session.start", live)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="also open each real socket briefly (~$0.01)")
    args = p.parse_args(argv)
    load_env()
    checks = check_env()
    with httpx.Client(timeout=15) as client:
        checks += check_remote(client)
    if args.smoke:
        if all(ok for _, ok, _ in checks):
            checks += asyncio.run(smoke())
        else:
            checks.append(("smoke", False, "skipped: fix the failures above first"))
    for name, ok, detail in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    failed = [c for c in checks if not c[1]]
    print("\nAll checks passed." if not failed else f"\n{len(failed)} check(s) failed.")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
