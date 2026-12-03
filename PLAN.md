# Voice agent plan: full-duplex cascade with a traceable LLM backend

## 1. What we're building

Build one voice agent that sounds natural during a live call and answers with verifiable facts. Start with a **streaming cascade that supports full-duplex interaction**: it keeps listening and processing speech while it is speaking. Use a separate text LLM for reasoning and tool selection. The application validates and executes tool calls.

Drop the standalone fused, turn-based speech-to-speech arm. Also drop the three-mode frontend and model router for v1. A sequential, stop-and-listen version of the **same** cascade can serve as a benchmark control behind a flag. That isolates the effect of full-duplex behavior without changing models, tools, or prompts.

**Inference allowlist:** Baseten, Modal, AWS, OpenAI, Cartesia, ElevenLabs, Anthropic only. Start with OpenAI streaming STT and a tool-capable OpenAI text LLM, plus Cartesia streaming TTS, subject to account access and a smoke test. Keep model IDs configurable; pin the tested IDs and regions in every run. No Deepgram, Groq or off-list fallbacks. Local replay, audio processing, and pre-recorded fixtures are not inference providers.

## 2. Demo: company research over voice

Start with one public company per call. The agent resolves the company/ticker, fetches current public evidence, then gives a short spoken assessment with the strongest reason on each side and what would change its view. Show sources and dates in the UI. If a price or financial figure is unavailable or stale, say so. Distinguish sourced facts from the agent's opinion. No personalized recommendation or trade execution.

Use SEC filings and company investor-relations releases for US stocks, and a timestamped price source only if needed. First benchmark against frozen source fixtures so runs are comparable; then run a small live-search smoke test for retrieval failures and stale data. Keep refunds out of v1; a seeded refund FSM is a later test for high-risk mutations, not a second demo.

Research flow: `RESOLVE_COMPANY → FETCH_EVIDENCE → SYNTHESIZE → RESPOND`. Ask for clarification if the ticker is ambiguous. On retrieval failure, report what's missing or offer to retry, rather than filling in numbers. Avoid blocking the voice session while research runs. A short acknowledgement is fine if it accurately reflects what is happening.

## 3. Architecture

```text
Mic → Pipecat transport → continuous VAD/STT → turn coordinator
    → backend text LLM → typed tool requests → policy and async tool runner
    → LLM answer with evidence IDs → streaming TTS → playback
```

**Voice layer:** Start with Pipecat and a browser WebRTC transport with echo cancellation. Keep inbound audio active during outbound playback. Distinguish a brief backchannel from a substantive interruption using streaming speech evidence, not VAD alone. On a real interruption, stop and flush playback, mark the audible boundary, and use only the assistant text actually played in subsequent context. Tag audio and messages by turn so canceled output cannot leak back into playback. Use a timeout or latest partial only under an explicit policy; don't treat unstable partials as final instructions.

**Backend:** Keep LangGraph, FastAPI and SQLite checkpoints. The text LLM handles intent, evidence synthesis and typed tool proposals. The workflow owns state, validates tool calls and decides whether they can run. Record model/version, finalized user text, proposed tool and arguments, validation result, request ID, timing, evidence IDs, and user-facing output. Trace observable decisions and outcomes, not private chain-of-thought. Keep credentials and sensitive payloads out of logs.

**Async tools:** Assign each job a server-issued request ID and revision tied to the current turn. Retries reuse the ID. On a pivot such as “No, I meant AMD,” invalidate or cancel the old job and suppress its late results, even if the network request cannot be stopped. A backchannel must not start a job or invalidate an active one. Two independent requests must not be deduplicated just because they use the same tool. Keep a configurable 1.5-second injected delay for reproducible tests. The backend owns all facts, action decisions, and tool results.

**Optional voice spike, not an MVP dependency:** If the cascade misses the naturalness target, test a delegated full-duplex voice adapter against the *same* backend. Pipecat documents OpenAI Live client delegation. Verify account access, model compatibility, interruption events, and whether the adapter can speak only approved facts or safe acknowledgements before including it. Do not infer ChatGPT Voice's private architecture from the public API. Skip the spike if it cannot preserve backend traceability or if the cascade meets the goal.

## 4. Evaluation

| Question | Test and measurement |
|---|---|
| Does it sound natural? | Blind-listen to matched clips for phrasing, pace, pauses, stress, and overall conversational flow. Rated separately from factual quality. |
| Is it responsive? | Measure from the end of user speech to **first audible reply** and to **first substantive answer**. Report p50/p95, sample count, tool time and transport RTT separately. Don't claim stable p99 from ten trials. |
| Does it understand overlap? | Replay “mm-hmm,” “wait,” a correction, background speech and echo at fixed offsets after playback starts. Track false cutoffs, missed interruptions, and time from interruption onset to audible stop. |
| Does reasoning stay grounded? | Verify ticker resolution, evidence retrieval, numerical/date accuracy and citations. Include stale or conflicting data, no results, and claims unsupported by the supplied evidence. |
| Is tool execution reliable? | Test wrong arguments, duplicate events, retries, provider timeout, delayed results, and mid-call topic changes. Require zero duplicate executions or stale results surfaced on the scripted cases. |
| What does it cost? | Record provider usage and rates for matched five-minute active and ten-minute mixed-idle calls. Separate measured usage from estimated cost; report cost in INR with the exchange-rate date. |

Run workflow unit tests first, then replay pre-recorded PCM audio for end-to-end regressions, and finally do a small live headset/speaker test from India. Compare duplex-on vs. sequential control with identical STT, LLM, TTS, fixtures, prompts and provider region. Inject the same timing relative to audible playback in both. Export one JSONL trace per run and a short Markdown report with representative failures, not just averages.

## 5. Build order

1. **Text first:** One research flow, frozen evidence fixtures, typed tools, citations, and trace output. Verify ambiguous ticker, missing data and stale result cases.
2. **Make it talk:** Stream STT and TTS through Pipecat; get one browser call working with measured audible latency.
3. **Make it duplex:** Keep listening while speaking. Add backchannel handling, playback cancellation, audible context truncation and stale job suppression.
4. **Benchmark and tune:** Run matched replay tests and blind listening. Change turn-taking, prompts or policies based on observed failures; defer fine-tuning until errors are repeatable and there is enough labeled data.
5. **Only if needed:** Spike the delegated voice adapter without modifying reasoning or tool authorization.

```text
voice-agent-benchmark/
├── backend/
│   ├── main.py                 # FastAPI; session and metrics endpoints
│   ├── core/                   # LangGraph workflow, typed tools, evidence, jobs, checkpoints
│   ├── voice/                  # Pipecat cascade, turn coordinator, playback tracking
│   └── metrics.py              # Timing, usage, and structured trace events
├── frontend/                   # Mic, transcript, evidence links, and basic live metrics
├── evals/                      # Workflow tests, frozen evidence, WAV fixtures, replay runner
├── benchmarks/                 # JSONL traces and summary report
├── .env.example
└── README.md
```

## Implementation references

- [Pipecat transport options](https://docs.pipecat.ai/client/concepts/choosing-a-transport)
- [Pipecat OpenAI Live delegation API](https://reference-server.pipecat.ai/en/stable/api/pipecat.services.openai.live.llm.html)
- [LangGraph durable execution](https://docs.langchain.com/oss/python/langgraph/durable-execution)
