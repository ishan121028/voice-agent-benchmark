# Voice Agent Benchmark

A **personal stock agent you talk to**: research from SEC filings and daily prices, a practice (paper-money) brokerage account, a watchlist, price alerts and memory. It runs as a streaming, near-full-duplex cascade (STT → text LLM → TTS) in front of a traceable LangGraph backend that validates every tool call, asks before any trade, and refuses answers not grounded in fetched evidence. Its empathetic delivery follows PRISM (arXiv 2606.12902, June 2026). See [PLAN.md](PLAN.md).

Inference allowlist: Baseten, Modal, AWS, OpenAI, Cartesia, ElevenLabs, Anthropic.

## Status

| Build step | State |
|---|---|
| 1. Text first: research flow, frozen evidence, typed tools, citations, traces | ✅ runs offline |
| 2–3. Voice: baseline cascade, enhanced cascade, GPT-Live arm | ✅ built; tested offline and against mock servers |
| 4. Benchmark | ✅ offline harness; live passes done (see [Live results](#live-results)) |
| 5. Personal stock agent: paper trading, watchlist, alerts, memory, PRISM delivery; tool-accuracy and emotion comparison vs GPT-Live | ✅ (see [Stock agent: cascade vs GPT-Live](#stock-agent-cascade-vs-gpt-live)) |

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
| `gpt_live_tools` | GPT-Live full duplex, with its own **native Responses delegation**: the backend model (gpt-4.1-mini, same as the cascade) calls our 20 tools as function calls | GPT-Live voice; it speaks the backend's text in its own words |

`gpt_live_tools` is what the founder app's **Live** mode uses. It runs the same tools, validation and paper account as the cascade, but without the per-sentence grounding gate: GPT-Live's voice paraphrases the backend's text, so it cannot be gated sentence by sentence.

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
- **PRISM empathetic delivery** (Zhang et al., "PRISM: Prosody-Integrated Multi-Agent Reasoning Framework for Empathetic Spoken Dialogue", [arXiv:2606.12902](https://arxiv.org/abs/2606.12902), June 2026; `backend/core/prism.py`). The four PRISM roles, adapted for live calls:
  - *Perceiver*: a structured state from the caller's audio: the emotion2vec label and confidence, speaking rate, pause ratio, loudness and its spread, filler rate, and the paper's certainty score (0.55 rate + 0.25 fluency + 0.20 no-fillers).
  - *Manager, prosody to language*: the numbers become labels, and the labels become one sentence the LLM reads ("They sound unsure: slow, with long pauses and fillers."). The paper's extra LLM rewrite is replaced by a template to save a model call.
  - *Responder*: the reasoning LLM predicts the reply's emotion and its intensity in the tag `<<user=…; reply=…; intensity=0.0-1.0>>`.
  - *Manager, verification*: a rule check that the reply fits the caller, fixed in place because the reply is already streaming. For example, it is never upbeat to an anxious caller, and stays brief and low-key for a rushed one.
  - *Vocalizer*: base speed and expressiveness come from (emotion, intensity), then are refined by the caller's state (unsure → slower and more patient; strong negative emotion → warmer). Text is shaped too (no exclamation marks in calm styles). gpt-4o-mini-tts has no StyleTTS2 knobs, so the decision is rendered as speed plus a spoken-style instruction.
- **Agent backchannels**: "mm-hmm" during long user turns.
- **History truncation**: after an interruption, the assistant's history keeps only the words actually heard.

Deviations from PLAN.md, all deliberate: no Pipecat; the loop is small and must run on a simulated clock for deterministic tests. Smart Turn and emotion2vec are optional extras, off in the offline benchmark: synthetic audio makes them meaningless, and the text rule keeps runs deterministic. The simulated LLM now charges generation time (300 chars/s), so offline answer latencies are higher than in earlier runs, and the first live results below predate streaming. The baseline streams TTS so it is a fair comparison, not a straw man; `tts_mode="full"` is still available.

### Scenarios and metrics

Seventeen scripted conversations live in `benchmarks/scenarios/`. Nine test conversation mechanics: simple question, pause mid-turn, backchannel during the answer, correction interrupt, clarification, missing data, echo robustness, a two-company comparison (multi-tool) and a share-price question. Eight test the stock agent's tools and emotional fit: buy then confirm, decline an order, an anxious portfolio check, a watchlist, a price alert, valuation, an excited "what moved today?", and a frustrated sell of shares the caller doesn't own. Each run streams user audio in 20 ms frames, records both channels, and scores:

- first-audio and answer latency;
- content correctness, with forbidden words checked;
- cut-offs, false interrupts, stop latency and overlap;
- ungrounded numbers, i.e. figures spoken that the backend never produced;
- **tool-call accuracy** (`expect.tools`, such as `place_order(ticker=NVDA, side=buy, quantity=10)`): recall of expected calls with matching arguments, scenarios where every expected call was exact, calls the validator rejected, and **unexpected writes** (any order, cancel, watchlist or alert change the script didn't ask for, e.g. confirming an order the caller declined).

`uv run python -m benchmarks.feel results/NAME [--judge]` scores emotional fit on saved runs: emotion2vec on the agent's own voice (is it an allowed emotion for that moment, e.g. not "happy" to an anxious caller), and, with `--judge`, a gpt-4.1-mini rating from 1 to 5 of whether the reply acknowledged how the caller felt, fit their mood, and sounded human (about $0.01 per run).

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

Cost, using list prices that can be overridden in `.env`: GPT-Live costs $0.05/min while the session is open. The estimator assumes 60 s per scenario, so about $0.45 for one pass over all 9 scenarios. Transcription (gpt-live-transcribe) costs $0.017/min. Cartesia bills its own credits. The full matrix (3 arms × 9 scenarios × 3 reps) is estimated at about $1.40 of OpenAI spend. One pass of the two cascade arms over all 9 scenarios uses about 13k Cartesia characters (≈ credits).

`--tts openai` swaps Cartesia for OpenAI `gpt-4o-mini-tts` (about $0.015 per 1k characters, billed to OpenAI and counted in `--max-usd`). Prosody is then passed as a spoken-style instruction. Because this changes the cascade voice, don't mix runs that use Cartesia and runs that use OpenAI TTS in one comparison.

If a provider runs out of credit or quota, the run stops instead of scoring every later run as a failure. `report.md` and `summary.json` are still written for the runs completed so far. To re-score saved runs after a metric change, with no API calls: `uv run python -m benchmarks.rescore results/NAME [--reps 0]`.

### Live results

Second full live pass on 2026-12-08: 9 scenarios × 3 arms × 1 rep, with OpenAI TTS for the cascades, the streaming answers, the relay prefix and preemptive generation, and $0.68 of OpenAI spend. It ran before the ParalinGPT tone tags and memory were added. One repetition, so treat the numbers as indicative.

| Metric | baseline | enhanced | gpt_live |
|---|---|---|---|
| First audio p50 (ms) | 13020 | **1140** | 1920 |
| Answer p50 (ms) | 15487 | 13274 | 13546 |
| Content OK | 10/11 | 7/11 | 10/11 |
| Cut user off during a pause | 1/1 | 0/1 | 0/1 |
| Stopped for a "mm-hmm" (false interrupt) | 1/1 | 0/1 | 1/1 |
| Stop latency p50 after a real interruption (ms) | 180 | 880 | 2080 |

- **First audio:** the enhanced cascade now speaks first, about 0.8 s before GPT-Live (it was 1840 ms in the first pass).
- **Content:** the enhanced misses are speech recognition and the fast opener. "Class A" was heard as "Las Vegas". The opener said "Alphabet" before the agent asked which share class. After the AMD correction, the answer did not finish in time.
- **Turn-taking:** the enhanced cascade was the only arm that neither cut the user off nor stopped for "mm-hmm".
- The first pass (7 scenarios, Cartesia TTS, before streaming) had first audio of 10980 / 1840 / 2120 ms.

### Stock agent: cascade vs GPT-Live

Run on 2026-12-09: all 17 scenarios × {`enhanced` cascade, `gpt_live_tools`} × 1 rep, with the same 20 tools on both sides, OpenAI TTS, Smart Turn and emotion2vec. Results are in `results/live7_tools` ($0.84). After the fixes listed below, the affected scenarios were re-run live: `results/live7b_tools` (both arms, $0.31), `live7c_tools` and `live7d_feel` (cascade only, $0.06). One repetition, so treat these as indicative.

| Metric | Cascade (enhanced) | GPT-Live with tools |
|---|---|---|
| First audio p50 / p95 (ms) | **1210** / 2127 | 1670 / 2317 |
| Answer p50 (ms) | 13360 | 12954 |
| Expected tool calls made (recall) | **11/11** | 10/11 |
| Scenarios with exactly the right tool calls | **8/8** | 7/8 |
| Rejected calls / unexpected writes (orders, alerts) | 0 / 0 | 0 / 0 |
| Numbers not traceable to a tool result | 1 (the user's own "fifty") | 1 ("150 57") |
| Content OK: first pass, then the re-run of affected scenarios | 16/22, then 7/9; both misses fixed and re-verified | 19/22, then 9/9 |
| Stop latency p50 after a real interruption (ms) | 860 | **560** |
| Mean talk-over (ms) | **116** | 302 |
| Cut user off / stopped for "mm-hmm" | 0/1 / 0/1 | 0/1 / 0/1 |

Emotion (`benchmarks.feel`): on the anxious, excited and frustrated turns, a gpt-4.1-mini judge rates the reply from 1 to 5. The judge sees only the caller's words and feeling, and never which arm made the reply. emotion2vec also checks that the agent's voice fit the caller (no cheerful voice for a worried caller).

| | Acknowledges the feeling | Fitting tone | Sounds human | Voice fit |
|---|---|---|---|---|
| Cascade, first pass | 2 | 3 | 3 | 3/3 |
| Cascade, after the affect-first opener | 3.7 | 3.7 | 3.7 | 3/3 |
| GPT-Live | 4 | 4 | 4 | 3/3 |

What the runs showed, and what was fixed:

- **Tools.**
  - Both arms are accurate.
  - GPT-Live once checked the portfolio instead of placing the sell it was asked for. That was reasonable, but it is not what was asked.
  - `gpt_live_tools` has no grounding gate. Its voice paraphrases the backend's text, which the cascade never does.
- **Ungrounded numbers were mostly a scoring artifact.** The first count was 26 for GPT-Live, because it says "thirty four point six" and "January twenty fifth, twenty twenty six".
  - The metric now converts spoken figures, cents, years and ordinals back to digits.
  - A rounding of a grounded figure now counts as grounded.
  - Pronoun "one" ("one moment", "which one?") is no longer read as a number.
  - Both arms are near zero.
- **Real cascade bugs, fixed and re-verified live.**
  - An order turn whose draft failed the citation check fell back to a research answer. It now falls back to the order readback, through `account_fallback` in `workflow.py`.
  - After "no" to an order, the cascade said "cancelled" without calling `cancel_order`.
  - Speech recognition heard "Class A" as "Vlasé". A vocabulary prompt fixed that but was later removed: on background noise the transcriber wrote out its stock words, and the agent answered questions nobody asked.
  - The fast opener said "Selling fifty shares of Microsoft." before the broker had checked. The opener verifier now rejects spelled-out numbers and claimed trades.
- **Emotion.**
  - GPT-Live opens with "I hear you." or "Yeah, pretty wild." The cascade opened with a bare "Okay.".
  - Following PRISM's affect-first delivery, the cascade now plays a pre-synthesized opener that matches the feeling the caller states: "I hear you." in a calm voice, or "Oh, wow." It is not used twice in a row.
  - The fast prefix model then meets the feeling ("Let's take a calm look.").
  - This adds no latency. The gap to GPT-Live narrowed from about 1.5 points to about 0.3.
- **Harness.** The "yes" / "no" / "Class A" follow-ups were sometimes sent before the agent finished its readback, because of a 20 s trigger timeout. They now wait up to 45 s. Content checks also accept spelled-out numbers.

## The founder app (sign-in, memory, Cascade vs Live)

```bash
uv run python -m backend.app      # then open http://127.0.0.1:8080
```

A small website for using the agent day to day. Sign in, choose **Cascade** (the enhanced arm with PRISM delivery) or **Live** (GPT-Live with native tools), and talk. The page shows your practice portfolio, orders, watchlist and alerts, updated during the call, and short use cases in plain language.

- **Accounts:** the first account needs no invite. After that, sign-up needs `INVITE_CODE`. Passwords are stored as scrypt hashes, and repeated failed sign-ins are slowed down.
- **Memory:** say "Remember I own AMD" during a call, or add notes on the page. The agent reads them at the start of every call (both modes) and can update them with `remember` and `forget` tools. Companies discussed are saved when a call ends. Memory is context only, never evidence: figures still come from SEC data or prices with citations.
- **Limits:** `MAX_CALL_MINUTES`, `CASCADE_MINUTES_PER_DAY` and `LIVE_MINUTES_PER_DAY` per person.
- Data lives in `APP_DB` (SQLite, default `data/app.db`). See [docs/deploy.md](docs/deploy.md) for Docker and HTTPS.
- **Free hosting in one command:** add `RENDER_API_KEY` (free Render account, no card) to `.env`, then `uv run python deploy/render.py`. It deploys to Render's free plan, which sleeps when idle and suits one person. To share from this Mac instead, run `deploy/share.sh` (needs `brew install cloudflared`). For always-on hosting with the local models, use `deploy/hf_space.py` (needs HF PRO, $9/month) ([details](docs/deploy.md)).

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

- `evidence.py`, `tools.py`, `market.py`, `broker.py`: frozen SEC EDGAR snapshot (`evals/fixtures/evidence/sec_snapshot.json`), daily share prices, a paper brokerage account, staleness flags, and injectable delay or failures. The agent has twenty typed tools. Research:

  | Tool | What it returns |
  |---|---|
  | `resolve_company` | spoken name → ticker, or ambiguous / not found |
  | `fetch_evidence` | SEC figures for one ticker: revenue, income, margins, EPS, cash |
  | `compare_companies` | one SEC metric for two to four tickers |
  | `calculate` | ratio, difference or percent change of two retrieved evidence IDs, as new citable evidence |
  | `explain_metric` | plain definition of a financial term |
  | `get_quote` | latest daily close, change, volume, day range, 52-week range |
  | `get_price_history` | return, high, low and average volume over the last N trading days |
  | `get_valuation` | P/E, price-to-sales and market value from the latest close and SEC figures |
  | `get_market_movers` | biggest gainers and losers among covered companies on the latest day |

  Personal account (pretend money, $100,000 to start; `backend/core/broker.py`, one SQLite account per user):

  | Tool | What it does |
  |---|---|
  | `get_portfolio` | cash, holdings, value and gain per holding |
  | `place_order` | market or limit buy/sell; **only drafts it** and returns "Shall I place it?" |
  | `confirm_order` / `cancel_order` | place a drafted order after the caller says yes, or cancel a draft or open limit order |
  | `list_orders` | recent orders and their status |
  | `get_watchlist` / `update_watchlist` | see, add or remove watched companies |
  | `set_price_alert` / `list_alerts` | "tell me if Nvidia drops below 140" |
  | `remember` / `forget` | update what the agent knows about the caller |

  The broker refuses an unconfirmed order, a sell of shares you don't hold, or a buy beyond your cash, and explains why in plain words. Market orders fill at the latest close; limit orders fill when the price allows.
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
