# Voice Agent Benchmark

Benchmarking voice-agent architectures against one shared, voice-agnostic backend (LangGraph FSM for an order-support/refund flow):

- **Mode A — Cascade:** Deepgram STT → model router (Groq / gpt-4o-mini) → Cartesia/Aura TTS
- **Mode B — Fused realtime:** OpenAI Realtime (`gpt-realtime-2.1-mini` / `gpt-realtime-2.1`)
- **Mode C — Full-duplex:** OpenAI GPT-Live (`gpt-live-1`) with client delegation
- **Mode D — Open-source full-duplex:** NVIDIA PersonaPlex 7B, run locally on Apple Silicon via MLX ([personaplex-mlx](https://github.com/mu-hashmi/personaplex-mlx)); speech-only, no tool calling

See [PLAN.md](PLAN.md) for the full design.
