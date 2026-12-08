"""Re-score saved runs with the current metrics, without calling any API.

    uv run python -m benchmarks.rescore results/NAME [--reps 0,1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import report
from .harness import RunRecord
from .metrics import aggregate, run_metrics


def rescore(out_dir: Path, reps: set[int] | None = None) -> dict:
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines() if line.strip()]
    old = json.loads((out_dir / "summary.json").read_text()) if (out_dir / "summary.json").exists() else {}
    results = []
    for row in rows:
        if reps is not None and row["rep"] not in reps:
            continue
        m = run_metrics(RunRecord.from_json(row["record"]))
        m["cost"] = row.get("cost", {})
        results.append(m)
    summary = aggregate(results)
    meta = {**old.get("meta", {}), "rescored": True, "completed_runs": len(results)}
    if reps is not None:
        meta["reps_included"] = sorted(reps)
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    (out_dir / "report.md").write_text(report.render(summary, results, meta))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--reps", default=None, help="comma-separated reps to include (default: all)")
    args = p.parse_args(argv)
    reps = {int(r) for r in args.reps.split(",")} if args.reps else None
    for arm, s in rescore(args.out_dir, reps).items():
        print(f"  {arm:<9} first_audio_p50={s['first_audio_p50_ms']} answer_p50={s['answer_p50_ms']} "
              f"content={s['content_ok']} cutoffs={s['cutoffs']} false_int={s['false_interrupts']} "
              f"stop_p50={s['stop_p50_ms']} errors={s['errors']}")
    print(f"Report: {args.out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
