"""Score how each arm *felt* to talk to, from saved runs, after the fact.

    uv run python -m benchmarks.feel results/NAME [--judge]

Two signals, the same for every arm:

* **Voice**: emotion2vec+ (the model the cascade uses to hear the caller) listens to the agent's own channel of
  the recording for each turn that lists `expect.voice`, and checks the label is one the turn allows. This sees
  prosody, which the transcript can't, so a cheerful voice reading out losses to an anxious caller fails.
* **Words** (`--judge`, about $0.0005 a turn): a small text model rates each reply to a caller with
  `expect.caller_feels` from 1 to 5 on acknowledging the feeling, fitting tone, and sounding like a person rather
  than a script. It sees only the caller's words, their feeling, and the reply, never which arm made it.

Writes `feel.json` next to `runs.jsonl` and prints a per-arm table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .harness import RunRecord
from .metrics import _spoken, _window_end

JUDGE_MODEL = os.getenv("FEEL_JUDGE_MODEL", "gpt-4.1-mini")
JUDGE_PROMPT = """You rate one reply from a voice assistant that helps people with their stocks.
The caller said: "{said}"
The caller sounded: {feels}
The assistant replied (spoken aloud): "{reply}"

Rate each from 1 (poor) to 5 (excellent):
- acknowledges: does it notice how the caller feels, briefly and sincerely, without dwelling or lecturing?
- tone: does the wording suit that feeling (calm for worry, steady for frustration, warm for excitement)?
- human: does it sound like a thoughtful person talking, not a script, a disclaimer, or forced cheerfulness?
Return JSON only: {{"acknowledges": n, "tone": n, "human": n, "note": "<= 12 words"}}"""


def agent_audio(wav: str, t0_ms: float, t1_ms: float) -> np.ndarray:
    """The agent channel of a stereo run recording between two times, at 16 kHz, silence trimmed."""
    import soundfile as sf

    data, rate = sf.read(wav, dtype="float32", always_2d=True)
    seg = data[int(t0_ms * rate / 1000): int(t1_ms * rate / 1000), 1]
    if len(seg) == 0:
        return seg
    frame = rate // 50
    keep = [seg[i:i + frame] for i in range(0, len(seg), frame) if np.sqrt(np.mean(seg[i:i + frame] ** 2)) > 0.003]
    seg = np.concatenate(keep) if keep else seg[:0]
    n = int(len(seg) * 16000 / rate)
    return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg).astype(np.float32) if n else seg


async def judge(client: Any, said: str, feels: str, reply: str) -> dict[str, Any]:
    r = await client.chat.completions.create(
        model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(said=said, feels=feels, reply=reply.strip())}])
    out = json.loads(r.choices[0].message.content)
    out["usage"] = {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens}
    return out


async def score(out_dir: Path, *, use_judge: bool, emotion: Any | None) -> list[dict[str, Any]]:
    client = None
    if use_judge:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()
    rows = []
    for line in (out_dir / "runs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = RunRecord.from_json(row["record"])
        for i, turn in enumerate(rec.turns):
            voice, feels = turn.expect.get("voice") or [], turn.expect.get("caller_feels")
            if not voice and not feels:
                continue
            end = _window_end(rec, i)
            reply, _ = _spoken(rec, turn.end_ms, end)
            item: dict[str, Any] = {"arm": rec.arm, "scenario": rec.scenario, "rep": rec.rep, "turn": turn.id,
                                    "feels": feels, "reply": reply.strip()}
            if voice and emotion is not None and rec.wav and Path(rec.wav).exists():
                heard = emotion.classify_sync(agent_audio(rec.wav, turn.end_ms, end))
                if heard is not None:
                    item.update(voice_label=heard.label, voice_score=heard.score, voice_fit=heard.label in voice)
            if feels and client is not None and reply.strip():
                item["judge"] = await judge(client, turn.text, feels, reply)
            rows.append(item)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    out = {}
    for arm, items in by_arm.items():
        fits = [r["voice_fit"] for r in items if "voice_fit" in r]
        judged = [r["judge"] for r in items if "judge" in r]
        out[arm] = {"turns": len(items),
                    "voice_fit": f"{sum(fits)}/{len(fits)}" if fits else "-",
                    "voice_labels": dict(Counter(r["voice_label"] for r in items if "voice_label" in r))}
        for k in ("acknowledges", "tone", "human"):
            vals = [j[k] for j in judged if isinstance(j.get(k), (int, float))]
            out[arm][k] = round(statistics.mean(vals), 2) if vals else None
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--judge", action="store_true", help="also rate the words with a small OpenAI model (paid)")
    p.add_argument("--no-voice", action="store_true", help="skip emotion2vec on the agent's audio")
    args = p.parse_args(argv)
    from .env import load_env
    load_env()
    emotion = None
    if not args.no_voice:
        from backend.voice.emotion import Emotion2Vec
        emotion = Emotion2Vec()
    rows = asyncio.run(score(args.out_dir, use_judge=args.judge, emotion=emotion))
    summary = summarize(rows)
    (args.out_dir / "feel.json").write_text(json.dumps({"summary": summary, "turns": rows}, indent=2))
    print(f"{'arm':<16}{'turns':>6}{'voice fit':>11}{'acknowledges':>14}{'tone':>6}{'human':>7}  voice labels")
    for arm, s in summary.items():
        print(f"{arm:<16}{s['turns']:>6}{s['voice_fit']:>11}{str(s['acknowledges']):>14}{str(s['tone']):>6}"
              f"{str(s['human']):>7}  {s['voice_labels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
