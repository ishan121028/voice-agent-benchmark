# Stock Voice Agent: a natural, grounded voice cascade

A stock assistant you talk to. Ask it about any US-listed company and it answers from live SEC filings and today's prices. It can also check your portfolio, place buy and sell orders (always after a spoken "yes"), and manage a watchlist and price alerts.

It started as a question: **can a cascade of separate models (speech-to-text → text LLM → text-to-speech) feel as natural as OpenAI's speech-to-speech model, GPT-Live, while staying accurate and auditable?** This README gives the final architecture first, then the seven experiments that got there: what each one measured, what worked, what didn't, and why it led to the next.

Live demo: https://stock-voice-agent.onrender.com (free hosting, so the first load can take a minute to wake up).

### A note on latency

A research answer starts 3.6–5.5 s after the caller stops speaking. That is slower than production voice agents, and most of the gap comes from one constraint: **the project had to use OpenAI models only**, on a budget of about $90 in credits.

- **Hearing that the caller has finished (about 1.2 s).** `gpt-live-transcribe` gives an accurate transcript but no built-in end-of-turn signal. The app has to wait for a stretch of silence, check that the words sound finished, and then wait for the final transcript. A speech-to-text model with built-in turn detection, such as Deepgram Flux, reports end of turn in about 260 ms (Deepgram's median at default settings). It can also send an early "probably done" signal so the LLM starts before the caller has fully stopped. That alone would save close to a second.
- **The first spoken words (about 0.5 s).** `gpt-4o-mini-tts` takes about half a second to return its first audio. Dedicated streaming voices such as Cartesia Sonic start in well under 200 ms.
- **Choosing tools (1.4–2.3 s).** This part is the LLM itself, and a faster-hosted model would shrink it.

With a turn-aware speech-to-text model and a low-latency voice, the same design should land at roughly 2–3 s for research questions and under 1 s for order confirmations. Nothing in the design is tied to OpenAI. Speech-to-text and text-to-speech each sit behind a small interface. A Cartesia voice is already built in and switched by one setting (`VOICE_TTS=cartesia`), and adding Deepgram would mean writing one more speech-to-text adapter.

---

## Final architecture

```mermaid
flowchart LR
  Mic[Browser mic] --> VAD[Voice detection<br/>noise floor, echo guard]
  VAD --> STT[gpt-live-transcribe<br/>streaming STT]
  STT --> Turn[End-of-turn decision<br/>pause + wording check]
  Turn --> Brain[gpt-4.1-mini<br/>with 20 tools]
  Brain <--> Data[Live SEC filings<br/>Live prices<br/>Brokerage ledger]
  Brain --> Lead[Spoken lead-in<br/>written by the model]
  Brain --> Check[Fact check<br/>every number must come from a tool]
  Lead --> TTS[gpt-4o-mini-tts<br/>voice: marin]
  Check --> TTS
  TTS --> Speaker
```

**Listening**
- Voice detection with an adaptive noise floor, so room noise and the agent's own voice don't start a turn.
- Speech-to-text with `gpt-live-transcribe`, prompted with common company names.
- A short pause ends the turn, unless the words sound unfinished ("tell me about…"). Smart Turn v3, an audio model that judges this from tone, is available as an option but is off on the free host.
- "Mm-hmm" while the agent is talking pauses it, and it then carries on. A real interruption stops it in under a second, and its memory keeps only what you actually heard.

**Thinking**
- gpt-4.1-mini with 20 tools:
  - Research: company lookup, SEC figures, comparisons, calculations, quotes, price history, valuation, market movers.
  - Account: portfolio, orders, watchlist, alerts, memory.
- Company data comes live from SEC EDGAR, so any listed company works. Prices come from Yahoo Finance.
- Every number spoken must trace back to a tool result. Unverified sentences are never spoken.
- Orders are a two-step flow: the agent reads the order back, and places it only on an explicit yes. A plain "yes" or "no" skips the model entirely and takes 4 ms.
- Orders go to a built-in brokerage ledger; there is no real exchange connection yet.

**Speaking**
- The model writes a short spoken line with each tool call ("Comparing Apple and Nvidia valuations now."). It plays as soon as it is generated, while the tools run.
- The answer is spoken sentence by sentence as it is written, in one steady voice (`marin`, the same voice GPT-Live uses).
- Tone follows the caller's mood: calmer for a worried caller, never upbeat. This adapts the PRISM paper (arXiv 2606.12902).

### Where it stands

Live calls through the real app, measured from the moment the caller stops speaking:

| Metric | Now |
|---|---|
| First audio, research question | 3.6–5.5 s |
| First audio, order read-back or confirmation | 1.1–2.4 s |
| Gap between spoken sentences | 0.3–0.5 s |
| Noise clips that became made-up questions | 0 of 12 |
| Tool-call accuracy (stock agent benchmark) | 11/11 expected calls; 0 wrong orders |
| Scripted benchmark, content correct | 22/22 |
| OpenAI cost per minute of call, Cascade | about $0.018 (≈ 2.8× cheaper than GPT-Live at $0.050) |

Where the first-audio time goes on a research question:
- About 1.2 s to decide the turn is over and finish the transcript.
- 1.4–2.3 s for the model to choose its tools and write the lead-in.
- About 0.5 s for the first audio to synthesize.

For comparison:
- Vendors such as Vapi and Retell advertise 0.7–0.9 s, usually timed from their own end-of-turn guess.
- Independent real-call tests put the best systems at about 1.3 s.
- This is the main gap left. "What's next" at the end lists how I'd close it.

---

## Experiments

### 1. Text first: can it answer from SEC filings without making numbers up?

Before any audio, I built the research flow as a plain text agent. It works out the company, fetches SEC figures, writes an answer and checks it. Every figure and date in the answer has to match a cited piece of evidence, or the answer is rewritten once and then replaced with a safe template. Tool calls are validated before they run: known tool, valid arguments, the company resolved first, at most six calls per turn. Late results from an abandoned question are dropped.

**Metrics**
- Ambiguous names ("Alphabet": Class A or C?), missing data and stale data all handled correctly.
- Zero unsupported numbers in the scripted cases.
- Everything ran offline with a rule-based stand-in for the LLM, so it cost nothing.

**Outcome:** the backend was trustworthy. The open question was whether it could hold a natural spoken conversation, which is where cascades usually fail.

### 2. Three voice arms, same backend

I put three voice front-ends on the same backend, so any difference came from the voice layer alone:
- **Baseline cascade:** 800 ms of silence ends a turn, and any sound stops the agent.
- **Enhanced cascade:** smarter turn-taking. It waits when the sentence sounds unfinished, ignores "mm-hmm", guards against its own echo, and streams the answer sentence by sentence.
- **GPT-Live:** OpenAI's native full-duplex speech model, calling the same backend.

I also built a benchmark harness that plays scripted callers into each arm and records both sides of the call. The scripts cover a pause mid-question, "mm-hmm" during the answer, a mid-answer correction, an ambiguous company, missing data and echo. The harness has a virtual clock, so the logic can be tested for free before spending on real APIs.

**Metrics (first live pass, 9 scenarios)**

| | Baseline | Enhanced | GPT-Live |
|---|---|---|---|
| First audio (median) | 10.98 s | 1.84 s | 2.12 s |
| Content correct | 8/9 | 8/9 | 9/9 |
| Cut the caller off mid-pause | yes | no | no |
| Stopped for "mm-hmm" | yes | no | no |
| Time to stop when interrupted | 0.18 s | 0.96 s | 2.04 s |

**What worked:** the enhanced cascade's turn-taking matched GPT-Live. It already started speaking sooner than GPT-Live, and it stopped faster when interrupted.

**What didn't:** full answers took 14–18 s on every arm, and the cascade's errors were mishearings ("Is Apple a buy?" became "Is Ava a boy?").

**Why it led to experiment 3:** about 15 s of near-silence while it researched doesn't feel like a conversation.

### 3. Cutting latency

Four changes:
- **Preemptive generation:** start the whole answer during the pause, and throw it away if the caller keeps talking.
- **Streaming:** speak each verified sentence as soon as it is written.
- **Instant opener:** a cached opener ("Okay.", "Sure.") the moment the turn ends.
- **Fast first words:** a small model writes the first few words while the main model works.

I also tried two local audio models: Smart Turn v3 for end-of-turn and emotion2vec for the caller's mood.

**Metrics**

Offline, the enhanced cascade's first audio dropped from 1.10 s to 0.46 s. On the second live pass (11 checks):

| | Baseline | Enhanced | GPT-Live |
|---|---|---|---|
| First audio (median) | 13.02 s | **1.14 s** | 1.92 s |
| Content correct | 10/11 | 7/11 | 10/11 |
| Time to stop when interrupted | 0.18 s | 0.88 s | 2.08 s |

**What worked:** the cascade now started speaking about 0.8 s before GPT-Live.

**What didn't:**
- Accuracy dropped. The fast opener committed to things the agent didn't know yet, such as saying "Alphabet" before asking which share class.
- Speech recognition heard "Class A" as "Las Vegas".
- Smart Turn wasn't reliable on its own: it scored "Tell me about Nvidia." only 25% likely to be finished. I used it only to veto a turn ending, alongside the wording check.
- The voice's emotion swung from sentence to sentence, because each sentence was synthesized with its own guessed mood.

**Why it led to experiments 4 and 5:** the voice was fast but didn't feel human. The product was also only research, not something someone would use every day.

### 4. A real product: a stock agent with 20 tools, against GPT-Live

I turned the research agent into a personal stock agent:
- portfolio, orders with a spoken confirmation, watchlist, price alerts and memory;
- a small web app with sign-in;
- a switch between Cascade and GPT-Live.

Both arms used the same 20 tools and the same model behind them. I added scoring for tool accuracy, using checks like "did it call `place_order(NVDA, buy, 10)`?" and "did it change anything it wasn't asked to?".

**Metrics (17 scenarios)**

| | Cascade | GPT-Live with tools |
|---|---|---|
| First audio (median / 95th percentile) | **1.21 s** / 2.13 s | 1.67 s / 2.32 s |
| Expected tool calls made | **11/11** | 10/11 |
| Scenarios with exactly the right calls | **8/8** | 7/8 |
| Unexpected orders or changes | 0 | 0 |
| Time to stop when interrupted | 0.86 s | **0.56 s** |
| Average talk-over | **0.12 s** | 0.30 s |

**What worked:**
- The cascade was at least as accurate with tools as GPT-Live.
- It never placed an order the caller declined.
- It's fully traceable: every tool call and number is logged.

**What didn't:**
- Content checks failed on 6 of 22 cascade runs, against 3 for GPT-Live. The cause was an order read-back that fell back to a research answer, plus mishearings. I fixed both and re-ran.

### 5. Emotion: from per-sentence guesses to PRISM

First attempt, after the ParalinGPT paper: the model tags each reply with how the caller feels and how the reply should sound. The whole reply is then spoken in that one style, which ended the sentence-to-sentence mood swings.

Second, PRISM (June 2026):
1. Read the caller's voice: mood, pace, pauses, loudness, filler words.
2. Describe it to the model in one sentence ("They sound unsure.").
3. Let the model choose the reply's emotion.
4. Check that choice against the caller, e.g. never upbeat to someone anxious.
5. Turn it into voice speed and style.

**Metrics:** a separate model rated replies to anxious, excited and frustrated callers from 1 to 5, without knowing which arm produced them.

| | Acknowledges feeling | Fitting tone | Sounds human |
|---|---|---|---|
| Cascade, before | 2 | 3 | 3 |
| Cascade, with PRISM + mood-matched opener | 3.7 | 3.7 | 3.7 |
| GPT-Live | 4 | 4 | 4 |

**What worked:** the gap to GPT-Live narrowed from about 1.5 points to about 0.3.

**What didn't, and why it led to experiment 6:** these were scripted callers using synthetic voices. When I deployed the app and used it myself, it felt robotic. The benchmark wasn't measuring what a real caller experiences.

### 6. Real calls: what the benchmark missed

I deployed the app on Render's free tier and used it like a real customer. I also wrote a caller that rings the real server with several synthetic voices, room noise, TV in the background, hesitations, mumbled yeses, split sentences and interruptions.

**What real calls showed**

| Problem | Measured |
|---|---|
| Room noise became an invented question | 5 of 5 noise clips became text. The speech-to-text read back its own prompt word list ("NVIDIA, AMD…"). |
| Too much filler talk before the answer | "Okay." + "Let's take a calm look." + "Still pulling that together" + "Nearly there" + then the answer |
| Slow orders | "Buy 10 Nvidia": about 11 s. Confirming: about 6.5 s. |
| Choppy voice | 1–1.5 s gaps between sentences |
| Short replies misheard | "Yes." heard as "Guess."; 7 of 14 short replies wrong with gpt-4o-mini-transcribe |
| Split turns | "Yeah, sure, go ahead." … "Place it." lost the yes, so the agent asked again |
| Limited coverage | Only 8 companies (frozen data), so Tesla and Amazon were "not found" |

**What I changed:** a redesign rather than patches.
- **Live SEC data** for any listed company, with company names spoken naturally ("Nvidia", not "NVIDIA CORP").
- **Removed the instant opener and fast first words.** They were the main source of the stacked, robotic talk.
- **Orders without the model:** the read-back is a fixed sentence, and a plain yes or no is handled directly, including "mm, yeah" or "do it". Confirming went from 6.5 s to 4 ms.
- **One unbroken voice:** sentences are joined into fewer speech requests, and the voice is GPT-Live's `marin`.
- **Turn merge:** if the caller keeps talking before the answer starts, the two parts are answered together.
- "Mm-hmm" pauses the answer instead of cancelling it. Words that can't come from the caller's short burst of sound, like a TV, are ignored.
- Market movers are fetched in parallel: 14 s down to 0.6 s.

**Metrics after the redesign**
- Order read-back: 1.7–2.8 s; yes/no: 4 ms.
- Gaps between sentences: 0.3–0.5 s.
- Background TV ignored, and mumbled yeses accepted.

**What didn't:**
- With the instant opener gone, honest first audio was 2–4 s or more.
- On the live site, "Buy Nvidia shares" was sometimes heard as just "Nvidia", so the agent researched instead of buying.
- The lead-ins were fixed templates. On "compare Apple with Nvidia" it said "Working out Nvidia's valuation", naming only one company.

### 7. Better listening, natural lead-ins

**Lost first word.** The server dropped the start of speech: it kept only about 80 ms before speech was detected, and discarded microphone audio when it fell behind. I kept 600 ms of audio before speech and made catch-up skip only pauses.

**Speech-to-text bake-off.** I gave the transcriber a short list of company names. That fixed names like "Palantir", but most models then recited the list on silence. I tested OpenAI's transcription models on real speech and noise clips:

| Model | Noise clips turned into text | Names and short replies |
|---|---|---|
| gpt-4o-mini-transcribe + names | all (recited the names) | good |
| gpt-4o-transcribe, no names | 0 | "Palantir" heard as "Balanta" |
| gpt-transcribe + names | invented "Yeah." and recited names | good |
| gpt-realtime-whisper | did not accept a names list | n/a |
| **gpt-live-transcribe + names** | **0 of 12** | **correct**, apart from one very short "Is it?" |

gpt-live-transcribe takes about 0.3 s longer to finalise (1.2–1.4 s against 0.9 s), which was worth it for accuracy.

**Natural lead-ins.** I looked at how production voice platforms handle this. Vapi's approach is to make the model write the spoken line itself, as a required field on each tool call. I did the same:
- one line per turn, covering every tool in that turn;
- spoken the moment the model writes it, before the tools finish;
- no numbers allowed in the lead-in, since they haven't been checked yet;
- orders keep their fixed wording.

**Metrics**
- Lead-ins became specific and correct: "Comparing Apple and Nvidia valuations now." and "Checking your watchlist now."
- 0 of 12 noise clips turned into questions.
- First audio is 3.6–5.5 s for research and 1.1–2.4 s for orders.
- The scripted benchmark is still 22/22, and all 240 automated tests pass.

**What's still open:** latency. Of the 3.6–5.5 s, the model choosing tools and writing the lead-in is the biggest part.

---

## What's next

Ordered by expected gain:

1. **A small, fast model for the lead-in, run in parallel with the main model:** about −1.5 s.
2. **Streaming speech-to-text with built-in end-of-turn detection:** about −0.8 s.
3. **Start the main model on the near-final transcript:** about −0.5 s.
4. **Streaming text-to-speech over a persistent connection:** about −0.3 s.
5. **Run Smart Turn and the emotion model in production:** this needs a host with more than the free 512 MB.

---

## Run it

```bash
uv sync
uv run pytest                                   # 240 tests, no API keys needed
uv run python -m benchmarks.run                 # scripted benchmark on simulated providers, free
uv run python -m backend.app                    # the web app at http://127.0.0.1:8080 (needs OPENAI_API_KEY)
uv run python -m benchmarks.run --mode live --arms enhanced --scenarios simple_question --max-usd 0.5
uv run python deploy/render.py                  # deploy to Render's free tier (needs RENDER_API_KEY)
```

Copy `.env.example` to `.env` first. Live runs print a cost estimate and stop at `--max-usd`. Optional local models: `uv sync --extra smart-turn --extra emotion`, then set `VOICE_TURN=smart` and `VOICE_EMOTION=emotion2vec`.

**Where things live**
- `backend/voice/`: the cascade (`cascade.py`), speech-to-text, text-to-speech, voice detection, turn detection, the GPT-Live arm.
- `backend/core/`: the workflow, prompts, tools, live SEC data (`sec.py`), fact check (`grounding.py`), PRISM (`prism.py`), the brokerage ledger.
- `backend/app/`: the web app (sign-in, memory, calls).
- `benchmarks/`: scripted scenarios, harness, metrics, emotion scoring.
- `docs/`: [research notes](docs/research-cascade-naturalness.md) and [deployment](docs/deploy.md).
