# Voice Agent Benchmark

A voice agent for **company research over voice**: a streaming, full-duplex cascade (STT → text LLM → TTS) in front of a traceable LangGraph backend that validates every tool call and refuses answers not grounded in fetched evidence. See [PLAN.md](PLAN.md).

Inference allowlist: Baseten, Modal, AWS, OpenAI, Cartesia, ElevenLabs, Anthropic.

## Status

| Build step | State |
|---|---|
| 1. Text first: research flow, frozen evidence, typed tools, citations, traces | ✅ runs offline |
| 2–3. Voice: baseline cascade, enhanced cascade, GPT-Live arm | ✅ built; tested offline and against mock servers |
| 4. Benchmark | ✅ offline harness; one full live pass done (see [First live results](#first-live-results)); 3-rep run blocked on Cartesia credits |

## Quick start (no API keys needed)

```bash
uv sync
uv run pytest                      # all tests: workflow, voice, adapters (mock servers), end-to-end benchmark
uv run python -m backend.cli       # text REPL, offline rule-based LLM
uv run python -m backend.cli --delay 1.5            # injected tool latency
uv run python -m backend.cli --llm openai --model <id>   # real model; spends credits
uv run python -m benchmarks.run    # full benchmark on simulated providers, ~40 s, $0
```

Traces go to `benchmarks/traces/*.jsonl`; benchmark output goes to `benchmarks/results/<timestamp>/`
(`report.md`, `summary.json`, `runs.jsonl`, and stereo WAVs with `--wav`, user on the left and agent on the right).

## The experiment: three voice arms, one backend

All arms call the same grounded `ResearchService`, so differences come from the voice layer only.

| Arm | Listening and turn-taking | Speaking |
|---|---|---|
| `baseline` | energy VAD; 800 ms silence ends the turn; any 200 ms of speech stops playback | one streamed TTS request per reply |
| `enhanced` | ideas from [docs/research-cascade-naturalness.md](docs/research-cascade-naturalness.md) (listed below) | sentence-streamed TTS with per-sentence prosody |
| `gpt_live` | GPT-Live's native full-duplex model (`gpt-live-1.1`, client delegation) | GPT-Live voice; research results are passed back with `session.commentary.append` |

Enhanced cascade (`backend/voice/cascade.py`, `ENHANCED`):

- **Semantic endpointing**: a short silence probe (200 ms, Pipecat's suggested stop time with Smart Turn), then an early STT commit. A transcript that sounds unfinished ("about…", "and") waits for more speech, up to 1.5 s.
- **Gated barge-in**: playback is ducked by 12 dB on speech onset. Backchannels ("mm-hmm", under 700 ms) resume playback; real interruptions flush it.
- **Echo guard**: the VAD threshold follows the agent's own playback level, so it doesn't interrupt itself.
- **Tool-call preambles, not canned fillers**: the LLM writes a short, varied spoken preamble alongside its first tool call ("Sure, pulling up Nvidia's numbers"), the pattern OpenAI Realtime recommends. If the model omits one, the workflow's template acknowledgement is spoken instead. A "still working" line plays only after 3 s of silence, and each phrase is used at most once per session.
- **Streamed, grounded answers**: LLM tokens stream through a per-sentence grounding gate (`SentenceGate`). Each sentence is spoken as soon as it is complete and verified, and the gate closes at the first unverified sentence, so speech starts before the full answer is generated. Sentence-level TTS keeps two sentences of lookahead. An opening sentence that repeats the acknowledgement is dropped.
- **Voice cues** (`backend/voice/cues.py`): speaking rate, loudness against the user's earlier turns, interruptions, and frustrated or hesitant wording are passed to the LLM ("How the user sounded…") and to TTS as a delivery tone (gpt-4o-mini-tts `instructions`).
- **Prosody**: per-sentence speed and emotion (slower for figures, calmer for caveats) via Cartesia `generation_config`.
- **Preemptive generation** (LiveKit-style): at the endpoint probe, the whole turn (LLM, tools, grounding) starts on a scratch copy of the session, and its speech is held back. If the final transcript and cues match, it is adopted; otherwise it is discarded without touching the session (`ResearchService.speculate/adopt/discard`).
- **Fast relay prefix** (after RelayS2S): a small, non-reasoning model (`gpt-4o-mini`, `OPENAI_PREFIX_MODEL`) writes a few opening words ("Alright, Apple's margins."). They are generated during the probe, and their speech streams into playback from the first chunk. A cached **instant opener** ("Okay.", "Right.", "Sure.", "Alright.", rotating) plays the moment the turn ends, covering the prefix model's 0.7–1.2 s; the model is told it was said and writes only what follows ("Okay." → "Nvidia."; "Sure." → "AMD it is."). A rule verifier rejects figures, questions, stalling phrases and anything over eight words. The main LLM is told an opener was spoken, so it skips its preamble and leads with the headline. Offline, a rule-based stand-in is used.
- **Smart Turn** (optional, `--turn smart`): Pipecat's Smart Turn v3.2 audio model (about 7 ms on CPU) is *fused* with the text rule. Text that sounds unfinished always waits; otherwise the audio must reach P(done) ≥ 0.15. On its own it was unreliable on our test speech, so it only vetoes.
- **emotion2vec** (optional, `--emotion emotion2vec`): emotion2vec+ base classifies the turn audio (about 45 ms on CPU). It runs while STT finishes, and confident angry, sad or happy labels are added to the voice cues.
- **Emotion from the model that writes the words** (after ParalinGPT, Lin et al., ICASSP 2024, [arXiv:2312.15316](https://arxiv.org/abs/2312.15316)): every LLM message starts with a serialized tag `<<user=STATE; reply=STYLE>>`. The model first judges how the user feels (from their words, the history and the voice cues), then picks how its reply should sound, then writes the reply. Earlier turns keep their tags in the history. The tag is stripped before grounding and speech, and TTS speaks the whole reply in that one style (`backend/core/paralinguistics.py`). This replaced per-sentence emotion guesses, which made one answer swing between moods. The paper fine-tunes one model on all three tasks; we prompt instead.
- **Agent backchannels**: "mm-hmm" during long user turns.
- **History truncation**: after an interruption, the assistant's history keeps only the words actually heard.

Deviations from PLAN.md, all deliberate: no Pipecat; the loop is small and must run on a simulated clock for deterministic tests. Smart Turn and emotion2vec are optional extras, off in the offline benchmark: synthetic audio makes them meaningless, and the text rule keeps runs deterministic. The simulated LLM now charges generation time (300 chars/s), so offline answer latencies are higher than in earlier runs, and the first live results below predate streaming. The baseline streams TTS so it is a fair comparison, not a straw man; `tts_mode="full"` is still available.

### Scenarios and metrics

Nine scripted conversations live in `benchmarks/scenarios/`: simple question, pause mid-turn, backchannel during the answer, correction interrupt, clarification, missing data, echo robustness, a two-company comparison (multi-tool) and a share-price question. Each run streams user audio in 20 ms frames, records both channels, and scores:

- first-audio and answer latency;
- content correctness, with forbidden words checked;
- cut-offs, false interrupts, stop latency and overlap;
- ungrounded numbers, i.e. figures spoken that the backend never produced.

Offline (`--mode fake`, the default) uses fake STT, TTS and LLM providers on a **virtual clock**, so runs are fast and bit-for-bit reproducible. The GPT-Live arm uses a simulator in this mode, so its offline numbers say nothing about GPT-Live itself.

Latest offline run (simulated providers; this checks the plumbing and the expected differences, it does not measure real latency). Preemptive generation and the relay prefix cut enhanced answer time from 4387 to 2995 ms. The instant opener, the streamed prefix and the 200 ms probe cut first audio from 1100 to 460 ms, which is now the 200 ms probe plus the STT commit:

| Metric | baseline | enhanced | gpt_live (simulator) |
|---|---|---|---|
| First audio p50 (ms) | 4300 | 460 | 500 |
| Answer p50 (ms) | 7790 | 2995 | 7274 |
| Content OK | 10/11 (echo) | 11/11 | 11/11 |
| Cut user off on a pause | yes | no | yes |
| Stopped on a backchannel | yes | no | yes |

### Running against real APIs (spends credits)

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`, `CARTESIA_API_KEY` and `CARTESIA_VOICE_ID`.
2. `uv run python -m benchmarks.preflight`: free checks that the keys work, that the models are visible to your key, and that the voice exists. Add `--smoke` to open each socket briefly, about $0.01.
3. Start small. Every live run prints an estimate, asks for confirmation, and aborts if `--max-usd` would be exceeded:

```bash
uv run python -m benchmarks.run --mode live --arms gpt_live --scenarios simple_question --max-usd 0.5
uv run python -m benchmarks.run --mode live --arms baseline,enhanced --scenarios simple_question --max-usd 0.5
uv run python -m benchmarks.run --mode live --reps 3 --max-usd 5     # full matrix, macOS `say` voices
```

`--mode live` uses OpenAI realtime transcription, Cartesia TTS, GPT-Live and gpt-4.1-mini for the shared research service (`--llm rule` keeps the deterministic rule-based planner instead). Override single components with `--stt/--tts/--llm/--live`. Real runs always use real-time pacing. When real STT or GPT-Live must hear the user, `--audio` defaults to macOS `say` voices (synthetic tones are refused, since they would waste paid minutes).

Cost, using list prices that can be overridden in `.env`: GPT-Live costs $0.05/min while the session is open. The estimator assumes 60 s per scenario, so about $0.45 for one pass over all 9 scenarios. Transcription costs $0.003/min. Cartesia bills its own credits. The full matrix (3 arms × 9 scenarios × 3 reps) is estimated at about $1.40 of OpenAI spend. One pass of the two cascade arms over all 9 scenarios uses about 13k Cartesia characters (≈ credits).

`--tts openai` swaps Cartesia for OpenAI `gpt-4o-mini-tts` (about $0.015 per 1k characters, billed to OpenAI and counted in `--max-usd`). Prosody is then passed as a spoken-style instruction. Because this changes the cascade voice, don't mix runs that use Cartesia and runs that use OpenAI TTS in one comparison.

If a provider runs out of credit or quota, the run stops instead of scoring every later run as a failure. `report.md` and `summary.json` are still written for the runs completed so far. To re-score saved runs after a metric change, with no API calls: `uv run python -m benchmarks.rescore results/NAME [--reps 0]`.

### First live results

One full live pass on 2026-12-08: 7 scenarios × 3 arms × 1 rep, about $0.57 of OpenAI spend. The 3-rep run stopped in rep 1 when the Cartesia credits ran out. The numbers come from a single repetition, so treat them as indicative. This pass predates the comparison and share-price scenarios and the extra tools, which also changed the system prompt, so rerun all arms before comparing with new results.

| Metric | baseline | enhanced | gpt_live |
|---|---|---|---|
| First audio p50 (ms) | 10980 | 1840 | 2120 |
| Answer p50 (ms) | 14366 | 15533 | 18071 |
| Content OK | 8/9 | 8/9 | 9/9 |
| Cut user off during a pause | 1/1 | 0/1 | 0/1 |
| Stopped for a "mm-hmm" (false interrupt) | 1/1 | 0/1 | 0/1 |
| Stop latency p50 after a real interruption (ms) | 180 | 960 | 2040 |
| Ungrounded numbers | 0 | 0 | 0 |

- **First audio:** the enhanced cascade and GPT-Live both acknowledge within about 2 s. The baseline is silent for about 11 s while the research runs.
- **Answer time:** the time to the grounded answer is 14–18 s for every arm. The shared research service dominates it, with 2–5 sequential gpt-4.1-mini calls.
- **Turn-taking:** the enhanced cascade matched GPT-Live on pauses, backchannels and echo. The baseline cut the user off, stopped for "mm-hmm", and interrupted itself on its own echo.
- **Transcription:** the cascade failures that remain are mishearings of short clips ("Is Apple a buy?" was heard as "Is Ava a boy?").

## The founder app (sign-in, memory, Cascade vs Live)

```bash
uv run python -m backend.app      # then open http://127.0.0.1:8080
```

A small website for using the agent day to day. Sign in, choose **Cascade** (the enhanced arm) or **Live** (GPT-Live), and talk.

- **Accounts:** the first account needs no invite. After that, sign-up needs `INVITE_CODE`. Passwords are stored as scrypt hashes, and repeated failed sign-ins are slowed down.
- **Memory:** say "Remember I own AMD" during a call, or add notes on the page. The agent reads them at the start of every call (both modes) and can update them with `remember` and `forget` tools. Companies discussed are saved when a call ends. Memory is context only, never evidence: figures still come from SEC data or prices with citations.
- **Limits:** `MAX_CALL_MINUTES`, `CASCADE_MINUTES_PER_DAY` and `LIVE_MINUTES_PER_DAY` per person.
- Data lives in `APP_DB` (SQLite, default `data/app.db`). See [docs/deploy.md](docs/deploy.md) for Docker and HTTPS.

## Try it in the browser (benchmark demo)

```bash
uv run python -m backend.demo --tts openai   # then open http://127.0.0.1:8765
```

Choose an arm, press **Start call**, wait for "speak now", and talk. The page streams your mic to the same `VoiceAgent` code that the benchmark uses. It plays the reply and shows a live transcript. Use headphones, because speaker echo can trigger barge-in.

- `--tts openai` is needed for the cascade arms while Cartesia has no credit. Omit it to use Cartesia.
- `--llm rule` uses the deterministic planner for research, which costs nothing. Speech recognition and GPT-Live still use OpenAI.
- `--turn smart --emotion emotion2vec` turns on the local Smart Turn and emotion2vec models for the enhanced arm. Install them first with `uv sync --extra smart-turn --extra emotion` (about 1 GB, CPU only). The models download from Hugging Face on first use.
- `--max-minutes N` hard-caps each call (default 3). GPT-Live costs about $0.05/min.
- `--market live` answers price questions from live Yahoo Finance daily bars (free, no key). The default is the frozen price snapshot, which matches the SEC data date.
- The server listens on localhost only. Traces go to `results/demo/`.

## How step 1 works

`RESOLVE_COMPANY → FETCH_EVIDENCE → SYNTHESIZE → RESPOND`, in `backend/core/`:

- `evidence.py`, `tools.py`, `market.py`: frozen SEC EDGAR snapshot (`evals/fixtures/evidence/sec_snapshot.json`), daily share prices, staleness flags, and injectable delay or failures. The agent has seven typed tools:

  | Tool | What it returns |
  |---|---|
  | `resolve_company` | spoken name → ticker, or ambiguous / not found |
  | `fetch_evidence` | SEC figures for one ticker: revenue, income, margins, EPS, cash |
  | `compare_companies` | one SEC metric for two to four tickers |
  | `calculate` | ratio, difference or percent change of two retrieved evidence IDs, as new citable evidence |
  | `explain_metric` | plain definition of a financial term |
  | `get_quote` | latest daily close, change, volume, day range, 52-week range |
  | `get_price_history` | return, high, low and average volume over the last N trading days |

  Every figure a tool returns is an evidence record, so prices and calculated ratios go through the same grounding check as filings.
- `policy.py`: the workflow validates every LLM tool proposal before anything runs: known tool, valid JSON and schema, every ticker resolved first, `calculate` only on retrieved evidence with matching units and no division by zero, and at most six calls per turn.
- `jobs.py`: server-issued request IDs per revision, retries reuse the ID, duplicate events run once, independent requests are never deduped, and a pivot cancels old jobs and suppresses late results.
- `grounding.py`: every figure and date in an answer must match a cited evidence ID at the stated rounding precision; personalized buy/sell advice is rejected. A failed draft gets one rewrite, then a deterministic grounded fallback (`answers.py`).
- `turns.py`, `service.py`: backchannels ("mm-hmm") never start or cancel work, superseded turns return nothing, and `record_playback` truncates history to what was actually heard.
- `trace.py`: JSONL of observable decisions (model, proposals, validation, request IDs, timing, evidence IDs, output) with secrets redacted.

The offline `RuleBasedLLM` stands in for the model so the whole pipeline, and later the voice layer, can be developed without spending credits.

## Fixtures

The evidence snapshot covers NVDA, AMD, AAPL, MSFT, INTC, GOOGL/GOOG (deliberately ambiguous "Alphabet") and TSM (IFRS filer with no US-GAAP facts, the missing-data case). Refresh only on purpose: `uv run python -m evals.build_evidence_fixtures`.

The price snapshot (`evals/fixtures/market/daily_bars.json`) holds about a year of Yahoo Finance daily bars for the same tickers, cut off at the SEC snapshot date so the benchmark never sees future prices. TSM has prices but no SEC figures. Refresh with `uv run python -m evals.build_market_fixtures`.
