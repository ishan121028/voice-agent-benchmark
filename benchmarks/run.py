"""Benchmark runner.

    uv run python -m benchmarks.run --arms baseline,enhanced,gpt_live --reps 1            # offline, free
    uv run python -m benchmarks.run --mode live --arms gpt_live --scenarios simple_question --max-usd 0.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from backend.core.broker import BrokerStore
from backend.core.evidence import Snapshot
from backend.core.memory import connect
from backend.voice.clock import Clock, VirtualClock
from backend.voice.stt import ScriptOracle

from . import report
from .env import load_env

from .arms import ARMS, FakeTimings, build_agent
from .cost import Prices, Providers, estimate, run_cost
from .harness import run_scenario
from .metrics import aggregate, run_metrics
from .scenario import Scenario, load_scenarios
from .user_audio import make_voice

RESULTS_DIR = Path(__file__).parent / "results"


class RunAborted(RuntimeError):
    """The run stopped early; summary.json/report.md still cover the runs completed so far."""


class BudgetExceeded(RunAborted):
    pass


class ProviderExhausted(RunAborted):
    """A provider is out of credit/quota, so every further run would fail the same way."""


_EXHAUSTED = re.compile(r"insufficient credits|insufficient_quota|exceeded your current quota", re.I)


def _check_exhausted(errors: list[Any]) -> None:
    for e in errors:
        if _EXHAUSTED.search(str(e)):
            raise ProviderExhausted(f"provider out of credit, stopping: {str(e)[:200]}")


def resolve_providers(args: argparse.Namespace) -> Providers:
    live = args.mode == "live"
    return Providers(
        stt=args.stt or ("openai" if live else "fake"),
        tts=args.tts or ("cartesia" if live else "fake"),
        llm=args.llm or ("openai" if live else "rule"),
        live=args.live or ("openai" if live else "fake"),
        turn=args.turn,
        emotion=args.emotion,
    )


def uses_paid_api(p: Providers) -> bool:
    return p.stt == "openai" or p.tts in ("cartesia", "openai") or p.llm == "openai" or p.live == "openai"


async def run_all(*, arms: list[str], scenarios: list[Scenario], reps: int, providers: Providers, speed: float,
                  audio: str, out_dir: Path, max_usd: float, wav: bool, timings: FakeTimings | None = None,
                  prices: Prices | None = None, log: Any = print) -> dict[str, Any]:
    prices = prices or Prices.from_env()
    snapshot = Snapshot.load()
    voice = make_voice(audio)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    spent, chars = 0.0, 0
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    aborted: str | None = None
    try:
        with (out_dir / "runs.jsonl").open("w") as fh:
            for rep in range(reps):
                for scn in scenarios:
                    for arm in arms:
                        if spent >= max_usd:
                            raise BudgetExceeded(f"spent ${spent:.4f} >= --max-usd {max_usd}; stopping")
                        clock, oracle = (VirtualClock() if speed == 0 else Clock(speed)), ScriptOracle()
                        agent = build_agent(arm, providers=providers, clock=clock, oracle=oracle, snapshot=snapshot,
                                            timings=timings, broker=(BrokerStore(connect(":memory:")), 1),
                                            trace_path=str(out_dir / "traces" / f"{arm}_{scn.id}_{rep}.jsonl"))
                        t0 = time.monotonic()
                        try:
                            rec = await run_scenario(
                                scn, agent, clock=clock, oracle=oracle, voice=voice, rep=rep,
                                wav_path=(out_dir / "wav" / f"{arm}_{scn.id}_{rep}.wav") if wav else None)
                        except Exception as exc:
                            _check_exhausted([exc])
                            raise
                        m = run_metrics(rec)
                        m["cost"] = run_cost(rec.stats, providers, prices)
                        spent += m["cost"]["openai_usd"]
                        chars += m["cost"]["tts_chars"]
                        _check_exhausted(m["errors"])  # don't let a credit failure pose as an arm failure
                        results.append(m)
                        fh.write(json.dumps({**m, "record": rec.to_json()}, default=_json_default) + "\n")
                        fh.flush()
                        log(f"[{rep}] {scn.id:<28} {arm:<9} {time.monotonic() - t0:5.1f}s  "
                            f"${m['cost']['openai_usd']:.4f}  {_one_line(m)}")
    except RunAborted as exc:
        aborted = str(exc)
        raise
    finally:
        summary = aggregate(results)
        meta = {"started": started, "mode": "live" if uses_paid_api(providers) else "fake",
                "providers": asdict(providers), "scenarios": [s.id for s in scenarios], "reps": reps,
                "audio": audio, "speed": speed, "openai_usd": round(spent, 4),
                "openai_inr": round(spent * prices.usd_inr, 2), "tts_chars": chars, "prices": asdict(prices),
                "completed_runs": len(results), "aborted": aborted}
        (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2,
                                                         default=_json_default))
        (out_dir / "report.md").write_text(report.render(summary, results, meta))
    return {"meta": meta, "summary": summary, "results": results}


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _one_line(m: dict[str, Any]) -> str:
    bits = []
    for t in m["turns"]:
        for k in ("first_audio_ms", "answer_ms", "content_ok", "cutoff", "false_interrupt", "stop_ms"):
            if k in t:
                bits.append(f"{t['turn']}.{k}={t[k]}")
    if m["errors"]:
        bits.append(f"errors={len(m['errors'])}")
    return " ".join(bits)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--scenarios", default="all")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--mode", choices=["fake", "live"], default="fake")
    p.add_argument("--stt", choices=["fake", "openai"])
    p.add_argument("--tts", choices=["fake", "cartesia", "openai"])
    p.add_argument("--llm", choices=["rule", "openai"])
    p.add_argument("--live", choices=["fake", "openai"])
    p.add_argument("--turn", choices=["text", "smart"], default="text",
                   help="enhanced end-of-turn: word rule, or Smart Turn audio model fused with it (extra: smart-turn)")
    p.add_argument("--emotion", choices=["none", "emotion2vec"], default="none",
                   help="enhanced voice cues: add emotion2vec emotion from audio (extra: emotion)")
    p.add_argument("--audio", choices=["synthetic", "say"], default=None,
                   help="user voice; default synthetic offline, macOS `say` when real STT/GPT-Live must hear it")
    p.add_argument("--speed", type=float, default=None,
                   help="wall-clock speed-up for fake providers; 0 (default offline) = deterministic simulated time")
    p.add_argument("--max-usd", type=float, default=2.0, help="abort before/while exceeding this OpenAI spend")
    p.add_argument("--wav", action=argparse.BooleanOptionalAction, default=None, help="save stereo recordings")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt for paid runs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        print(f"unknown arms {bad}; choose from {ARMS}", file=sys.stderr)
        return 2
    scenarios = load_scenarios(args.scenarios)
    providers = resolve_providers(args)
    paid = uses_paid_api(providers)
    speed = args.speed if args.speed is not None else (1.0 if paid else 0.0)
    if speed < 0:
        print("--speed must be >= 0", file=sys.stderr)
        return 2
    if paid and speed != 1.0:
        print("real providers run in real time; --speed must be 1", file=sys.stderr)
        return 2
    hears_audio = providers.stt == "openai" or (providers.live == "openai" and any(a.startswith("gpt_live") for a in arms))
    audio = args.audio or ("say" if hears_audio else "synthetic")
    if hears_audio and audio == "synthetic":
        print("real STT/GPT-Live cannot transcribe the synthetic tone; use --audio say", file=sys.stderr)
        return 2
    prices = Prices.from_env()
    est = estimate(arms, len(scenarios), args.reps, providers, prices)
    print(f"Providers: {asdict(providers)}")
    print(f"Estimated OpenAI cost: ${est:.4f} (≈ ₹{est * prices.usd_inr:.2f}); budget --max-usd {args.max_usd}")
    if est > args.max_usd:
        print("Estimate exceeds the budget; reduce --reps/--scenarios/--arms or raise --max-usd.", file=sys.stderr)
        return 3
    if paid and not args.yes:
        if input("This run calls paid APIs. Continue? [y/N] ").strip().lower() != "y":
            return 1
    out = args.out or RESULTS_DIR / time.strftime("%Y%m%d-%H%M%S")
    try:
        res = asyncio.run(run_all(arms=arms, scenarios=scenarios, reps=args.reps, providers=providers, speed=speed,
                                  audio=audio, out_dir=out, max_usd=args.max_usd,
                                  wav=args.wav if args.wav is not None else paid, prices=prices))
    except RunAborted as exc:
        print(f"{exc}\nPartial report ({out / 'report.md'}) covers the runs completed before stopping.",
              file=sys.stderr)
        return 4
    print(f"\nSpent ${res['meta']['openai_usd']:.4f} OpenAI. Report: {out / 'report.md'}")
    for arm, s in res["summary"].items():
        print(f"  {arm:<9} first_audio_p50={s['first_audio_p50_ms']} answer_p50={s['answer_p50_ms']} "
              f"content={s['content_ok']} cutoffs={s['cutoffs']} false_int={s['false_interrupts']} "
              f"stop_p50={s['stop_p50_ms']} errors={s['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
