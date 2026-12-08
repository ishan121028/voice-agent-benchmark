"""Markdown report."""

from __future__ import annotations

from typing import Any

COLUMNS = [
    ("first_audio_p50_ms", "First audio p50 (ms)"),
    ("answer_p50_ms", "Answer p50 (ms)"),
    ("answer_p95_ms", "Answer p95 (ms)"),
    ("content_ok", "Content OK"),
    ("cutoffs", "Cut-offs"),
    ("false_interrupts", "False interrupts"),
    ("stop_p50_ms", "Stop p50 (ms)"),
    ("stop_missed", "Stop missed"),
    ("overlap_ms_mean", "Overlap mean (ms)"),
    ("ungrounded_numbers", "Ungrounded numbers"),
    ("errors", "Errors"),
    ("timeouts", "Timeouts"),
]


def _fmt(v: Any) -> str:
    return "-" if v is None else str(v)


def render(summary: dict[str, dict[str, Any]], results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    arms = list(summary)
    lines = [f"# Voice agent benchmark — {meta.get('started', '')}", ""]
    lines += [f"- Mode: `{meta.get('mode')}` (providers: {meta.get('providers')})",
              f"- Scenarios: {', '.join(meta.get('scenarios', []))} × {meta.get('reps')} reps; audio: {meta.get('audio')}",
              f"- Spend: ${meta.get('openai_usd', 0):.4f} OpenAI (≈ ₹{meta.get('openai_inr', 0):.2f}); "
              f"TTS chars ({(meta.get('providers') or {}).get('tts', '-')}): {meta.get('tts_chars', 0)}"]
    if meta.get("aborted"):
        lines.append(f"- **Stopped early** after {meta.get('completed_runs')} runs: {meta['aborted']}")
    if meta.get("mode") == "fake":
        lines.append("- **Offline simulation**: latencies come from fake providers; GPT-Live numbers describe the "
                     "simulator, not the real model. Use these to validate plumbing, not to draw conclusions.")
    lines += ["", "## Summary", "", "| Metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for key, label in COLUMNS:
        lines.append(f"| {label} | " + " | ".join(_fmt(summary[a].get(key)) for a in arms) + " |")
    lines += ["", "## Per scenario", "", "| Scenario | Arm | Rep | Turn | Details |", "|---|---|---|---|---|"]
    for r in results:
        for t in r["turns"]:
            details = ", ".join(f"{k}={v}" for k, v in t.items() if k not in ("turn", "kind", "trigger_timeout")
                                and v is not None)
            if t.get("trigger_timeout"):
                details += " (trigger timed out)"
            lines.append(f"| {r['scenario']} | {r['arm']} | {r['rep']} | {t['turn']} | {details} |")
    lines += ["", "Definitions: *first audio* = user end → any agent audio; *answer* = user end → the answer's "
              "marker phrase is audible; *cut-off* = the agent took the turn during a mid-sentence pause; "
              "*false interrupt* = agent mostly stopped after a backchannel; *stop* = interruption onset → agent "
              f"silent for 250 ms (missed if > 3 s).", ""]
    return "\n".join(lines)
