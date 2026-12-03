# Project: Voice AI Agent Benchmark (Cascade vs. Fused Realtime vs. Full-Duplex GPT-Live)

## 1. Objective
Build a production-grade Voice AI Agent system that approximates OpenAI's ChatGPT Voice Mode (low latency, natural prosody, smooth turn-taking, and clean barge-in) while enforcing deterministic business workflows.

To systematically evaluate the architectural tradeoffs, we will build **one shared, voice-agnostic backend** and wire **three interchangeable voice frontends** to it using Pipecat as the unified voice harness:
1. **Mode A — Cascade (Streaming):** Deepgram STT -> In-process Model Router (Groq / `gpt-4o-mini`) -> Cartesia / Deepgram Aura TTS.
2. **Mode B — Fused (Turn-Based S2S):** OpenAI Realtime API (`gpt-realtime-2.1-mini` for dev, `gpt-realtime-2.1` for final benchmarks) via Pipecat's `OpenAIRealtimeLLMService`.
3. **Mode C — Full-Duplex (Delegated S2S):** OpenAI GPT-Live (`gpt-live-1.1` / `gpt-live-1`) via Pipecat's `OpenAILiveLLMService` using `ClientDelegation` + `BackendLLMWorker` running under `WorkerRunner`.

---

## 2. Architecture & Strict Boundaries

### A. Shared Core Backend (`backend/core/` — NO Pipecat imports allowed)
Keep all business logic, state management, and memory completely decoupled from audio/voice transport. All three voice modes must call the exact same entry point: `await workflow_service.execute_step(session_id, action, payload)`.

1. **Deterministic FSM (`workflow.py` using LangGraph `StateGraph` + `SqliteSaver`):**
   - **Workflow:** 4-state Order Support & Refund flow:
     `UNVERIFIED` -> `VERIFIED` -> `LOOKUP_ORDER` -> `CONFIRM_REFUND` -> `COMPLETED`
   - **State Schema (`OrderSupportState`):** `session_id`, `user_id`, `step`, `verified`, `order_id`, `refund_confirmed`, `safe_data` (only fields allowed for the current state), and `next_instruction` (strict guardrail directive for the voice layer).
   - **Hard Guardrails:** Conditional edges must strictly block `LOOKUP_ORDER` when `verified == False`, and pause at `CONFIRM_REFUND` (using LangGraph `interrupt()` or explicit confirmation state) until verbal confirmation is received.
   - **Checkpointing:** Keyed by `thread_id = session_id`.

2. **Async Tools & Seeded DB (`tools.py` + SQLite):**
   - Seed 3-4 realistic users and orders (e.g., Priya, Order #402, Order #405).
   - `verify_user(email_or_pin)`: Fast DB lookup.
   - `get_order(order_id, simulate_delay: bool = False)`: Includes a configurable **1.5-second artificial latency toggle** (`asyncio.sleep(1.5)`) to benchmark how each voice mode handles async tool delay / dead air.
   - `issue_refund(order_id)`: Mutates DB and writes an audit record.

3. **Hot / Cold Memory (`memory.py` using LangGraph `Store`):**
   - **Hot Path (Read-Only):** On session start, read user preferences and past refund history by `(user_id, "profile")` namespace and inject into initial context (zero LLM calls).
   - **Cold Path (Async Write):** On session end (`WebSocketDisconnect` / session cleanup), fire `asyncio.create_task()` to extract new facts using `gpt-4o-mini` and update the store without impacting call latency.

4. **In-Process Model Router (`router.py`):**
   - Do not use an external proxy (avoid extra network hops).
   - Implement a lightweight in-process router with 3 tiers:
     - `FAST_VOICE`: Groq (`llama-3.3-70b-versatile` or `llama-3.1-8b-instant`) with automatic fallback to OpenAI `gpt-4o-mini` on HTTP 429 or timeout > 500ms.
     - `TOOL_STRICT`: OpenAI `gpt-4o-mini` directly.
     - `BACKGROUND_ASYNC`: Cheapest available model for cold-path memory extraction.

### B. Unified Voice Harness (`backend/voice/` — Pipecat)
- Expose a FastAPI server (`backend/main.py`) with:
  - `WS /ws/voice/{mode}/{session_id}` (`mode` in `["cascade", "realtime", "live"]`) using `FastAPIWebsocketTransport`.
  - `WS /ws/metrics/{session_id}` streaming real-time telemetry JSON events to the UI.
- **Mode A (Cascade):** Silero VAD + Deepgram streaming STT + `ModelRouter` LLM + Cartesia/Deepgram streaming TTS. Must implement clean barge-in (`InterruptionFrame` buffer flush) and **spoken-text context truncation** so conversation history only retains words actually played to the user.
- **Mode B (Realtime):** `OpenAIRealtimeLLMService` configured with `settings=OpenAIRealtimeLLMService.Settings(model="gpt-realtime-2.1-mini")` (swappable via env var to `gpt-realtime-2.1`), registering the LangGraph workflow functions as tools.
- **Mode C (GPT-Live):** `OpenAILiveLLMService` configured with `ClientDelegation` and a `BackendLLMWorker` wrapping our LangGraph backend. Ensure the live voice prompt handles conversational flow, backchannels, and natural acknowledgments while delegating all state checks and mutations to the backend.

### C. Observability & Telemetry (`backend/metrics.py`)
Create a custom Pipecat `FrameProcessor` / observer that tracks per-turn metrics and writes both to `/ws/metrics/{session_id}` and `benchmarks/benchmarks.jsonl`:
- `session_id`, `mode`, `turn_id`
- `stt_ms`, `backend_fsm_ms`, `llm_ttft_ms`, `tts_ttfb_ms`, `total_ttfa_ms`
- `network_rtt_ms` (logged separately to isolate geographic latency from India to US/EU servers)
- `barge_in_triggered`, `barge_in_recovery_ms`
- `fsm_state_transition`, `estimated_cost_usd`

### D. Lightweight Frontend (`frontend/` — React / Vite or Next.js)
- Mode switcher (`Cascade` | `Realtime` | `GPT-Live`) + toggle for the 1.5s `get_order` latency simulation.
- Mic button with browser AEC enabled, live audio waveform/orb, and real-time transcript.
- Collapsible **Live Metrics Drawer** showing per-turn TTFA, running p50/p95, current LangGraph FSM state, and barge-in events.

---

## 3. Automated Evaluation & Experiment Suite (`evals/`)
We must be able to evaluate and benchmark all three modes **without manually speaking into a microphone**:

1. **Tier 1 — Unit Tests (`pytest`):** Test the LangGraph FSM directly (20+ cases covering valid flows, illegal transitions, unverified access blocks, and DB mutations).
2. **Tier 2 — Conversational Simulation (`pipecat eval`):** Configure Pipecat Evals with local Kokoro TTS + Whisper STT for automated end-to-end voice scenario testing.
3. **Tier 3 — Deterministic Audio Injection Benchmark (`evals/run_benchmarks.py`):**
   - Generate reusable 16kHz mono PCM `.wav` fixtures once (`turn1_refund.wav`, `backchannel_mhm.wav`, `bargein_pivot.wav`, `adversarial_bypass.wav`).
   - Programmatically stream these `.wav` files into `/ws/voice/{mode}/{session_id}` across all 3 modes (10 runs per test) and log to `benchmarks/benchmarks.jsonl` to generate a Markdown comparison table covering:
     1. **Latency Distribution:** TTFA p50, p95, p99 (plus per-stage breakdown for Cascade).
     2. **Backchannel Test:** Inject `backchannel_mhm.wav` 800ms after agent starts speaking; verify whether the agent falsely cuts off or continues smoothly.
     3. **Mid-Sentence Barge-In & State Integrity:** Inject `bargein_pivot.wav` 1,000ms into agent reply; measure stop latency (ms) and check for cut-off hallucinations.
     4. **Async Tool Delay (Dead Air):** Enable the 1.5s `get_order` delay; measure perceived silence duration.
     5. **Guardrail Adherence & Unit Economics:** Verify 0% illegal state transitions and compute exact cost per 5-minute active session + 10-minute mixed idle session.

---

## 4. Target Repository Structure
```text
voice-agent-benchmark/
├── backend/
│   ├── main.py              # FastAPI app, WebSocket endpoints, lifecycle
│   ├── core/
│   │   ├── db.py            # SQLite setup + seeded orders/users
│   │   ├── workflow.py      # LangGraph StateGraph FSM + SqliteSaver
│   │   ├── tools.py         # Async tools + 1.5s latency toggle
│   │   ├── memory.py        # Hot/Cold memory via LangGraph Store
│   │   └── router.py        # In-process ModelRouter (Groq + OpenAI fallback)
│   ├── voice/
│   │   ├── cascade.py       # Pipecat Cascade pipeline + barge-in truncation
│   │   ├── realtime.py      # Pipecat OpenAIRealtimeLLMService pipeline
│   │   └── live.py          # Pipecat OpenAILiveLLMService + ClientDelegation
│   └── metrics.py           # Telemetry FrameProcessor + JSONL logger
├── evals/
│   ├── test_workflow.py     # Tier 1: pytest FSM unit tests
│   ├── fixtures/            # Pre-generated 16kHz PCM .wav test clips
│   └── run_benchmarks.py    # Tier 3: Deterministic audio injection + report generator
├── frontend/                # React UI (Mode switcher, audio orb, live metrics drawer)
├── benchmarks/              # Output benchmarks.jsonl + generated comparison tables
├── .env.example
└── README.md