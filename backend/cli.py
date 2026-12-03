"""Text REPL for the research flow (build step 1: text first).

    uv run python -m backend.cli                 # offline rule-based LLM, frozen SEC fixtures
    uv run python -m backend.cli --llm openai    # real OpenAI model (spends credits)
    uv run python -m backend.cli --delay 1.5     # inject the reproducible tool delay
"""

from __future__ import annotations

import argparse
import asyncio
import uuid
from pathlib import Path

from .core.llm import OpenAIChatLLM, RuleBasedLLM
from .core.service import ResearchService
from .core.tools import FixtureProvider
from .core.trace import Tracer


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["rule", "openai"], default="rule")
    parser.add_argument("--model", help="OpenAI model ID (default: $OPENAI_LLM_MODEL)")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds of injected fetch latency")
    parser.add_argument("--trace", default="benchmarks/traces/cli.jsonl")
    args = parser.parse_args()

    provider = FixtureProvider(fetch_delay_s=args.delay)
    llm = OpenAIChatLLM(args.model) if args.llm == "openai" else RuleBasedLLM()
    service = ResearchService(
        llm, provider, today=provider.today, tracer=Tracer(Path(args.trace)),
        on_event=lambda kind, payload: print(f"  ({kind}: {payload['text']})"),
    )
    session = f"cli-{uuid.uuid4().hex[:6]}"
    print(f"model={llm.model} snapshot={provider.today} session={session}. Ctrl-D to quit.")
    while True:
        try:
            text = await asyncio.to_thread(input, "you> ")
        except EOFError:
            break
        resp = await service.handle_utterance(session, text)
        if resp is None:
            print("  (backchannel ignored)")
            continue
        print(f"agent> {resp['spoken_text']}")
        for ev in resp["citations"]:
            print(f"  [{ev['id']}] {ev['source']} filed {ev['filed']} {ev['url']}")


if __name__ == "__main__":
    asyncio.run(main())
