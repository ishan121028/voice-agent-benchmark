# Research: making the cascade approach full-duplex naturalness

Goal: close the gap between our streaming cascade (OpenAI STT → LLM via LangGraph → Cartesia/ElevenLabs TTS, Pipecat, WebRTC) and end-to-end full-duplex models (Moshi, dGSLM, PersonaPlex, Freeze-Omni) on turn-taking, backchannels, barge-in, latency and prosody.

**Verification.** All arXiv IDs were checked against the arXiv API (title, authors, year). Findings are abstract-level, not from full-text reads. 26xx IDs are 2026 preprints of unknown quality.

**Cost key:** Local = tiny CPU model (allowed). Self-host = Baseten, Modal or AWS. API = OpenAI, Cartesia, ElevenLabs or Anthropic credits.

## 1. Turn-taking and end-of-turn (EOT)

| Paper | Finding | Apply | Cost |
|---|---|---|---|
| [TurnGPT](https://arxiv.org/abs/2010.10874) (Ekstedt & Skantze, 2020) | A text LM predicts turn-completion points from words alone. | Score "is the utterance complete?" on partial STT. | Small LM |
| [Voice Activity Projection](https://arxiv.org/abs/2205.09812) (Ekstedt & Skantze, 2022) | Predicts both speakers' future voice activity from audio (shift/hold, backchannels). | Audio EOT probability instead of a fixed silence timeout. | Local |
| [Multilingual VAP](https://arxiv.org/abs/2403.06487) (Inoue et al., 2024) | Public VAP checkpoints that work across languages. | Off-the-shelf audio EOT head. | Local |
| [Acoustic + LLM fusion](https://arxiv.org/abs/2401.14717) (Wang et al., 2024) | Fusing audio and text features beats either alone for turn and backchannel prediction. | Combine the audio EOT score with transcript semantics. | Small model |
| [Easy Turn](https://arxiv.org/abs/2509.23938) (Li et al., 2025) | Acoustic plus linguistic turn-state classifier. | Candidate open EOT model. | Self-host (small) |
| [FlexDuo](https://arxiv.org/abs/2502.13472) (Liao et al., 2025) | A pluggable duplex controller in front of a half-duplex pipeline, filtering noise and side-talk. | Template for our Pipecat speak/listen/ignore controller. | Local logic |
| [FireRedChat](https://arxiv.org/abs/2509.06502) (Chen et al., 2025) | A full-duplex system built from cascaded modules plus a turn controller. | Reference implementation. | Self-host |
| [DuplexCascade](https://arxiv.org/abs/2603.09180) (2026) | A VAD-free cascade using "micro-turns". | Feed the LLM in micro-turns. | API tokens |
| [Voice-Light](https://arxiv.org/abs/2609.20995) (2026) | Cascaded duplex agent with causal turn-taking and speculative generation. | Speculative start (see section 3). | API tokens |
| [Pipecat smart-turn](https://github.com/pipecat-ai/smart-turn) | Open audio turn-completion model on CPU, native to Pipecat. | Add it after Silero VAD. Highest ROI. | Local, free |
| [Semantic EOT](https://arxiv.org/abs/2510.04016) (2025) | Recipe for a small semantic EOT classifier. | Fine-tune if smart-turn falls short. | Cheap |

## 2. Backchannels

- [Yeah, Un, Oh](https://arxiv.org/abs/2410.15929) (Inoue et al., 2024): VAP fine-tuned to predict backchannel timing and type in real time. Apply: play pre-rendered "mm-hm" clips (one-time TTS cost) during long user turns, rate-limited.
- [Controlling backchannels in full-duplex models](https://arxiv.org/abs/2609.29418) (2026): backchannel-rate control. Use it as a tuning knob and metric.
- [Window likelihood for interruptions and backchannels](https://arxiv.org/abs/2610.35581) (2026): separating a user backchannel from a real barge-in.
- References: [Moshi](https://arxiv.org/abs/2410.00037) and [dGSLM](https://arxiv.org/abs/2203.16502), which do native overlap and backchannels.
- Ignoring user backchannels: never cancel TTS on "yeah" or "uh-huh". Gate barge-in on duration, transcript content and the turn model. Our `turns.classify_utterance` is the text-side half of this.

## 3. Incremental processing and latency hiding

- [LLaMA-Omni](https://arxiv.org/abs/2409.06666): speech generation starts before the text is finished. Apply: flush LLM tokens to TTS at clause boundaries.
- [Freeze-Omni](https://arxiv.org/abs/2411.00774): a frozen text LLM keeps its intelligence at low latency. Supports keeping our text LLM.
- [Listening while speaking](https://arxiv.org/abs/2408.02622) and [OmniFlatten](https://arxiv.org/abs/2410.17799): references for duplex behaviour.
- Speculative start: begin the LLM on the partial transcript when EOT probability is high, and cancel if the user continues. Our revisioned `JobManager` already supports this cancellation.
- Fillers and acknowledgements: play a cached "Pulling up the filings…" while retrieval runs. This is already emitted as the workflow `ack` event.
- Unverified leads, no ID captured: LTS-VoiceAgent, RelayS2S, Speculative Interaction Agents.

## 4. Prosody and context-aware TTS

- [Generative Expressive Conversational Speech Synthesis](https://arxiv.org/abs/2407.21491) (Liu et al., 2024): conditioning TTS on dialogue history and user style improves naturalness. Apply: pass the previous turn and the user's affect into the TTS style controls.
- Cartesia Sonic emotion and speed controls; [ElevenLabs best practices](https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices). Apply: the LLM emits a constrained set of tags (pace, emotion, pause), which are stripped from the displayed text and mapped to API parameters. No extra cost.
- [PersonaPlex](https://arxiv.org/abs/2602.06053): reference only for persona consistency.

## 5. Paralinguistic input (lost when audio becomes text)

- [Paralinguistics-enhanced spoken dialogue LLM](https://arxiv.org/abs/2312.15316) (Lin et al., 2023): adding paralinguistic features to LLM input improves responses.
- [emotion2vec](https://arxiv.org/abs/2312.15185): small open emotion embeddings. Apply: annotate the prompt, e.g. `[user: hesitant, fast]`.
- [ParaS2S](https://arxiv.org/abs/2511.08723), [S2S-Arena](https://arxiv.org/abs/2503.05085), [Paralinguistic evidence audit](https://arxiv.org/abs/2608.06718): evaluation, to check that injected cues actually change responses.

## 6. Evaluation

- [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721): pause handling, backchannel, turn-taking, interruption. Also [v1.5](https://arxiv.org/abs/2507.23159) (overlap), [v2](https://arxiv.org/abs/2510.07838) (multi-turn) and [v3](https://arxiv.org/abs/2604.04847) (tool use under disfluency; closest to our agent).
- [Talking Turns](https://arxiv.org/abs/2503.01174): a turn-taking evaluator; finds that end-to-end models often miss interruptions.
- [VoiceBench](https://arxiv.org/abs/2410.17196), [IHBench](https://arxiv.org/abs/2606.19595) (interruption recovery), and a survey: [Spoken Language Models landscape](https://arxiv.org/abs/2504.08528).

## 7. Where the cascade gap actually is

No single verified cascade-vs-end-to-end head-to-head was found. Across sources:
- **Where cascades win:** reasoning and tool use, which end-to-end duplex models struggle with (Full-Duplex-Bench v3, Freeze-Omni).
- **Where cascades lose:** turn timing, overlap, backchannels and paralinguistics. Controller-plus-cascade papers (FlexDuo, FireRedChat, DuplexCascade) claim most of the turn-taking gap is closable.

## Prioritized improvements for our plan

| # | Improvement | Gain | Cost | Plan step |
|---|---|---|---|---|
| 1 | Smart-turn plus Silero VAD, adaptive silence timeout | High | Free, local | 2 |
| 2 | Barge-in gating (ignore backchannels), flush TTS, truncate history to what was heard (`record_playback`) | High | Low | 3 |
| 3 | Clause-level LLM→TTS streaming, plus cached ack and filler during retrieval | High (perceived) | Low | 2 |
| 4 | Speculative LLM start on high EOT probability, with capped extra tokens | Medium-high | Some tokens | 4 |
| 5 | LLM-emitted prosody tags mapped to Cartesia or ElevenLabs controls | Medium | Free | 3 |
| 6 | Pre-rendered agent backchannels from a VAP-style predictor, rate-limited | Medium | Medium effort | 3 |
| 7 | Paralinguistic annotation (emotion2vec, speaking rate) in the prompt | Medium | Medium | Later |
| 8 | Full-Duplex-Bench-style harness on replay audio | Required to prove 1–7 | Low (replay) | 4 |

## Production practices

How shipping voice stacks avoid the canned "One moment" and hide latency:

- **Model-written tool preambles.** OpenAI's Realtime prompting guide asks the model to say one short, *varied* sentence before a tool call ("VARY YOUR RESPONSES"), instead of a fixed filler. Implemented: LLM preamble in the tool-call message, with the template ack as a fallback.
- **Delayed "still working" messages.** Vapi's `request-start` and `request-response-delayed` messages are spoken only past a timing threshold. Implemented: a non-repeating line after 3 s of silence.
- **Streaming everything.** LLM tokens go to TTS clause by clause (Pipecat, LiveKit). Implemented with a grounding gate per sentence.
- **Preemptive generation.** LiveKit `preemptive_generation` starts the LLM on the interim transcript and discards it if the final differs; its turn delays are 0.5/3.0 s, or 0.3/2.5 s with the turn detector. **Implemented:** the whole turn runs on a scratch session at the probe, with speech held back, and is adopted or discarded.
- **Learned end of turn.** Pipecat Smart Turn v3 and the LiveKit turn detector. **Implemented** (optional): Smart Turn v3.2 ONNX, fused with the text probe. On macOS `say` speech it scored a finished "Tell me about Nvidia." at only 0.25, so it vetoes rather than decides.
- **Backchannels.** Retell exposes backchannel frequency and words. Implemented as rate-limited "mm-hmm".
- **Expressive TTS.** gpt-4o-mini-tts `instructions`, Cartesia emotion tags, ElevenLabs v3 audio tags. Implemented: per-sentence speed and emotion plus a mood-driven tone.
- **Paralinguistics.** Production stacks mostly drop them; research uses emotion2vec (arXiv 2312.15185). Implemented: cheap heuristic cues (rate, loudness, interruption, wording). **Implemented** (optional): emotion2vec+ base on the turn audio, about 45 ms on CPU, only when confidence is ≥ 0.6.

Recent research for further TTFT cuts (next steps):

- **RelayS2S** (arXiv 2603.23346): a small speech-to-speech model speaks a fast prefix while the cascade generates the rest; it reports P90 first audio of about 81 ms against about 1 s. **Implemented, text-model variant:** gpt-4o-mini writes the prefix (0.7–1.1 s measured, started at the probe, so it overlaps the end of the turn), TTS speaks it, and a rule verifier gates it. Because that model is slow, a cached acknowledgement word ("Okay.") plays the instant the turn ends and the prefix continues from it, streamed from its first TTS chunk; first audio is then bounded by the probe and the STT commit (460 ms offline). A true speech-to-speech prefix model would be faster still.
- **LTS-VoiceAgent** (arXiv 2601.19952): listen while thinking, with incremental reasoning on partial input.
- **SpeakStream** (arXiv 2505.19206): TTS that streams on incremental text.

## Humane delivery: PRISM (implemented)

**PRISM** (Zhang et al., [arXiv:2606.12902](https://arxiv.org/abs/2606.12902), June 2026) is an empathetic spoken-dialogue cascade built from four agents. The Perceiver extracts structured paralinguistics (emotion, speaking rate, pauses, energy, fillers and a certainty score). The Manager translates them into language and later checks that the planned response fits the user. The Responder plans the content plus the reply's emotion and intensity. The Vocalizer turns (emotion, intensity) into TTS controls, refined by the user's state. It reports gains over text-only and end-to-end baselines in empathy and naturalness ratings.

We picked it over ParalinGPT-style tagging alone because it closes the loop: it perceives how the caller sounds, plans an emotion, *verifies* the plan against the caller, then renders it. That loop is what made our earlier replies sound off (upbeat to a worried caller, one answer swinging between moods). `backend/core/prism.py` implements all four roles. Two changes keep it real-time: the prosody-to-language step is a template instead of an LLM call, and verification fixes the tag in place instead of asking the Responder to regenerate. See the README for details and the live comparison.

The first live comparison found one gap that PRISM's later stages could not close: the reply started with a bare "Okay." while GPT-Live opened with "I hear you." So the cascade now applies PRISM's affect-first idea right at the instant opener. When the caller's words state a feeling (worried, frustrated or excited), the pre-synthesized opener acknowledges it: "I hear you." in a calm voice, or "Oh, wow.". The RelayS2S prefix model then meets the feeling in a few words. This costs no latency. The judge's acknowledgement score went from 2 to 3.7, against 4 for GPT-Live.

## Metrics

- Gap from user end-of-turn to first agent audio (p50 and p95).
- Premature cut-off rate and late-response rate.
- Barge-in stop latency, interruption success rate, post-interruption recovery.
- False-interrupt rate on user backchannels; agent backchannel rate and timing.
- Overlap duration and takeover rate.
- Paralinguistic response accuracy; naturalness MOS or A/B preference.
- Cost per conversation minute (INR).
