# Voice Agent Benchmark

A voice agent for **company research over voice**: a streaming, full-duplex cascade (STT → text LLM → TTS) in front of a traceable LangGraph backend that validates every tool call and refuses answers not grounded in fetched evidence. See [PLAN.md](PLAN.md).

Inference allowlist: Baseten, Modal, AWS, OpenAI, Cartesia, ElevenLabs, Anthropic.

## Status

| Build step | State |
|---|---|
| 1. Text first: research flow, frozen evidence, typed tools, citations, traces | ✅ runs offline |
| 2. Make it talk (Pipecat, OpenAI STT, Cartesia TTS) | not started |
| 3. Make it duplex | not started |
| 4. Benchmark and tune | not started |

## Quick start (no API keys needed)

```bash
uv sync
uv run pytest                      # Tier 1 workflow tests
uv run python -m backend.cli       # text REPL, offline rule-based LLM
uv run python -m backend.cli --delay 1.5            # injected tool latency
uv run python -m backend.cli --llm openai --model <id>   # real model; spends credits
```

Traces go to `benchmarks/traces/*.jsonl`.

## How step 1 works

`RESOLVE_COMPANY → FETCH_EVIDENCE → SYNTHESIZE → RESPOND`, in `backend/core/`:

- `evidence.py`, `tools.py`: frozen SEC EDGAR snapshot (`evals/fixtures/evidence/sec_snapshot.json`, built by `evals/build_evidence_fixtures.py`), typed `resolve_company` / `fetch_evidence` tools, staleness flags, and injectable delay or failures.
- `policy.py`: the workflow validates every LLM tool proposal (known tool, valid JSON and schema, ticker resolved first, per-turn budget) before anything runs.
- `jobs.py`: server-issued request IDs per revision, retries reuse the ID, duplicate events run once, independent requests are never deduped, and a pivot cancels old jobs and suppresses late results.
- `grounding.py`: every figure and date in an answer must match a cited evidence ID at the stated rounding precision; personalized buy/sell advice is rejected. A failed draft gets one rewrite, then a deterministic grounded fallback (`answers.py`).
- `turns.py`, `service.py`: backchannels ("mm-hmm") never start or cancel work, superseded turns return nothing, and `record_playback` truncates history to what was actually heard.
- `trace.py`: JSONL of observable decisions (model, proposals, validation, request IDs, timing, evidence IDs, output) with secrets redacted.

The offline `RuleBasedLLM` stands in for the model so the whole pipeline, and later the voice layer, can be developed without spending credits.

## Fixtures

The evidence snapshot covers NVDA, AMD, AAPL, MSFT, INTC, GOOGL/GOOG (deliberately ambiguous "Alphabet") and TSM (IFRS filer with no US-GAAP facts, the missing-data case). No share prices. Refresh only on purpose: `uv run python -m evals.build_evidence_fixtures`.
