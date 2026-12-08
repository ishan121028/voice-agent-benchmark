"""PRISM-style empathetic delivery for the cascade, after Zhang et al., "PRISM: Prosody-Integrated Multi-Agent
Reasoning Framework for Empathetic Spoken Dialogue" (arXiv:2606.12902, June 2026).

PRISM splits an empathetic cascade into four parts. We implement each one, with a few changes for live calls and
our domain (spoken stock research, not emotional support):

- Perceiver (section 2.1): a structured paralinguistic state from the user's audio. Affect is the emotion2vec label
  and its confidence; temporal cues are speaking rate (tokens per second of speech) and pause ratio; intensity is
  frame energy mean and spread; disfluency is filler rate plus the paper's certainty score (equations 3 to 6).
  We add two cues the paper does not use: loudness against this caller's own earlier turns, and interruptions.
- Manager, prosody-to-language translation (2.2): numbers become labels by thresholds, and the labels become one
  short sentence the LLM reads. The paper's second stage rewrites the labels with a few-shot LLM call; we use a
  template instead, because an extra model call would add hundreds of milliseconds to every turn.
- Responder (2.3): the reasoning LLM, which already plans tool calls, also predicts the reply's emotion e and its
  intensity lambda. It does this through the serialized tag in paralinguistics.py:
  `<<user=STATE; reply=STYLE; intensity=0.0-1.0>>`.
- Manager, response-level verification (2.2): a lightweight check that the predicted emotion and intensity fit
  the perceived state, with minimal fixes. For example, never upbeat to an anxious caller, and keep it short and
  low-key for a rushed one. The paper sends suggestions back to the Responder. We fix the tag directly, because
  the reply is already streaming to speech when the tag arrives.
- Vocalizer (2.4): two stages. First, base controls come from (e, lambda). Then they are refined by the user's
  state: low certainty or many pauses give a gentler, slower and more patient delivery, and strong negative
  emotion raises empathetic expressiveness. Text-side shaping follows the paper: no exclamation marks in calm
  styles, a little more expressive punctuation for upbeat ones, and patient phrasing for halting callers.
  StyleTTS2's knobs (alpha, beta, diffusion steps, kappa) do not exist in gpt-4o-mini-tts, so we render the same
  decision as speed plus a natural-language delivery instruction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

FILLERS = re.compile(r"\b(?:um+|uh+|er+|erm|hmm+|ah+|like|you know|i mean|kind of|sort of|i guess|well)\b", re.I)
_TOKENS = re.compile(r"[A-Za-z0-9][A-Za-z0-9']*")
NEGATIVE = {"angry", "disgusted", "fearful", "sad"}
EMOTION_MIN_CONFIDENCE = 0.6  # below this the emotion2vec label is too uncertain to act on

# Reply styles, from paralinguistics.REPLY_STYLES.
CALM_STYLES = {"reassuring", "serious", "apologetic", "neutral"}


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def tokens(text: str) -> int:
    return len(_TOKENS.findall(text))


def filler_rate(text: str) -> float:
    """Equation 2: filler expressions per token."""
    return len(FILLERS.findall(text)) / max(tokens(text), 1)


def certainty_score(rate: float | None, pause_ratio: float | None, fillers: float) -> float:
    """Equations 3-6: c = 0.55 r~ + 0.25 (1 - p~) + 0.20 (1 - f~). Missing timing counts as neutral (0.5)."""
    r = clip((rate - 2) / 4) if rate is not None else 0.5
    p = clip(pause_ratio) if pause_ratio is not None else 0.5
    f = clip(fillers / 0.2)
    return round(clip(0.55 * r + 0.25 * (1 - p) + 0.20 * (1 - f)), 3)


@dataclass(frozen=True)
class ParalinguisticState:
    """The Perceiver's output `a` for one user turn."""

    emotion: str | None = None  # emotion2vec label
    confidence: float | None = None
    rate: float | None = None  # tokens per second of voiced speech
    pause_ratio: float | None = None  # silence / utterance duration
    energy_db: float | None = None  # mean frame RMS (dBFS)
    energy_std_db: float | None = None
    loudness_delta_db: float | None = None  # vs this caller's earlier turns (our addition)
    filler_rate: float = 0.0
    certainty: float | None = None
    interrupted: bool = False  # cut the agent off (our addition)
    worded: str | None = None  # what the words alone signal: frustrated | hesitant | rushed | worried | excited

    @property
    def heard_emotion(self) -> str | None:
        """The emotion label, if confident enough to act on."""
        if self.emotion and self.confidence is not None and self.confidence >= EMOTION_MIN_CONFIDENCE:
            return self.emotion
        return None

    @property
    def negative_arousal(self) -> float:
        """0-1: how strongly negative the caller sounds (voice emotion, loudness, wording)."""
        score = 0.0
        if self.heard_emotion in NEGATIVE:
            score += 0.5 * (self.confidence or 0)
        if self.loudness_delta_db is not None and self.loudness_delta_db >= 6:
            score += 0.25
        if self.worded in ("frustrated", "worried"):
            score += 0.35
        if self.interrupted:
            score += 0.1
        return round(clip(score), 3)


def perceive(text: str, *, voiced_ms: float | None, span_ms: float | None = None, energy_db: float | None = None,
             energy_std_db: float | None = None, loudness_delta_db: float | None = None, emotion: str | None = None,
             confidence: float | None = None, interrupted: bool = False, worded: str | None = None
             ) -> ParalinguisticState:
    n = tokens(text)
    rate = n / (voiced_ms / 1000) if voiced_ms and voiced_ms >= 800 and n >= 3 else None
    pause = None
    if span_ms and voiced_ms and span_ms >= voiced_ms and span_ms >= 800:
        pause = round(1 - voiced_ms / span_ms, 3)
    fillers = round(filler_rate(text), 3)
    return ParalinguisticState(
        emotion=emotion, confidence=None if confidence is None else round(confidence, 3),
        rate=None if rate is None else round(rate, 2), pause_ratio=pause,
        energy_db=None if energy_db is None else round(energy_db, 1),
        energy_std_db=None if energy_std_db is None else round(energy_std_db, 1),
        loudness_delta_db=None if loudness_delta_db is None else round(loudness_delta_db, 1),
        filler_rate=fillers, certainty=certainty_score(rate, pause, fillers) if (rate or pause or fillers) else None,
        interrupted=interrupted, worded=worded,
    )


# --- Manager: prosody-to-language translation --------------------------------------------------------------------

_EMOTION_WORDS = {"angry": "annoyed", "disgusted": "annoyed", "fearful": "worried", "sad": "low", "happy": "upbeat",
                  "surprised": "surprised"}


def labels(s: ParalinguisticState) -> dict[str, str]:
    """Stage 1: thresholds turn numbers into stable labels."""
    out: dict[str, str] = {}
    if s.heard_emotion and s.heard_emotion in _EMOTION_WORDS:
        out["emotion"] = _EMOTION_WORDS[s.heard_emotion]
        out["emotion_strength"] = "clearly" if (s.confidence or 0) >= 0.8 else "somewhat"
    if s.rate is not None:
        out["pace"] = "fast" if s.rate >= 4.2 else "slow" if s.rate <= 2.0 else "even"
    if s.pause_ratio is not None:
        out["pauses"] = "long pauses" if s.pause_ratio >= 0.35 else "few pauses" if s.pause_ratio <= 0.1 else ""
    if s.loudness_delta_db is not None:
        out["energy"] = ("louder than before" if s.loudness_delta_db >= 6 else
                         "quieter than before" if s.loudness_delta_db <= -6 else "")
    if s.certainty is not None:
        out["certainty"] = "unsure" if s.certainty < 0.4 else "confident" if s.certainty >= 0.7 else ""
    if s.filler_rate >= 0.08:
        out["fillers"] = "many fillers"
    if s.interrupted:
        out["interrupted"] = "interrupted you"
    if s.worded:
        out["worded"] = {"frustrated": "sounds frustrated", "hesitant": "sounds hesitant", "rushed": "in a hurry",
                         "worried": "sounds worried", "excited": "sounds excited"}[s.worded]
    return {k: v for k, v in out.items() if v}


def describe(s: ParalinguisticState) -> str | None:
    """Stage 2: one plain sentence for the LLM, e.g. "The caller sounds clearly worried, speaking slowly with long
    pauses, unsure of themselves." None when nothing stands out."""
    lab = labels(s)
    if not lab:
        return None
    feel = []
    if "emotion" in lab:
        feel.append(f"{lab['emotion_strength']} {lab['emotion']}")
    if "worded" in lab:
        feel.append(lab["worded"])
    delivery = []
    if lab.get("pace") in ("fast", "slow"):
        delivery.append(f"speaking {lab['pace']}ly".replace("fastly", "fast"))
    if "pauses" in lab:
        delivery.append(f"with {lab['pauses']}")
    if "energy" in lab:
        delivery.append(lab["energy"])
    if "fillers" in lab:
        delivery.append(f"using {lab['fillers']}")
    parts = []
    if feel:
        parts.append("sounds " + " and ".join(f.removeprefix("sounds ") for f in feel))
    if delivery:
        parts.append(", ".join(delivery))
    if "certainty" in lab:
        parts.append("unsure of themselves" if lab["certainty"] == "unsure" else "confident")
    if "interrupted" in lab:
        parts.append("and interrupted you")
    return "the caller " + ", ".join(parts)


def user_state(s: ParalinguisticState | None) -> str:
    """The perceived state in the Responder's label set (paralinguistics.USER_STATES), for the alignment check."""
    if s is None:
        return "neutral"
    heard = s.heard_emotion
    if s.worded == "frustrated" or heard in ("angry", "disgusted"):
        return "frustrated"
    if s.worded == "worried" or heard == "fearful":
        return "anxious"
    if heard == "sad":
        return "sad"
    if s.worded == "rushed" or s.interrupted or (s.rate is not None and s.rate >= 4.2):
        return "rushed"
    if s.worded == "hesitant" or (s.certainty is not None and s.certainty < 0.4):
        return "confused"
    if heard == "happy" or s.worded == "excited":
        return "happy"
    return "neutral"


# --- Manager: response-level verification ------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    reply: str  # target emotion e
    intensity: float  # lambda
    fixes: tuple[str, ...] = ()


def align(user: str, reply: str, intensity: float | None, s: ParalinguisticState | None) -> Decision:
    """Check (e, lambda) against the caller's state and fix mismatches.

    `user` is the Responder's own reading of the caller. The perceived state can override it when the audio is
    clearly more negative than the words.
    """
    fixes: list[str] = []
    lam = 0.5 if intensity is None else clip(intensity)
    perceived = user_state(s)
    distressed = {user, perceived} & {"anxious", "sad", "confused"}
    if reply == "upbeat" and ({user, perceived} & {"frustrated"} or distressed):
        reply = "apologetic" if "frustrated" in {user, perceived} else "reassuring"
        fixes.append("no_upbeat_to_distressed")
    if reply in ("warm", "neutral") and distressed and perceived != "neutral":
        reply = "reassuring"
        fixes.append("reassure_distressed")
    if "rushed" in {user, perceived} and lam > 0.4:
        lam = 0.4
        fixes.append("low_key_when_rushed")
    if s is not None and s.certainty is not None and s.certainty < 0.4 and reply not in ("reassuring", "apologetic") \
            and lam > 0.5:
        lam = 0.5
        fixes.append("gentle_when_unsure")
    arousal = s.negative_arousal if s is not None else 0.0
    if reply in ("reassuring", "apologetic") and arousal >= 0.5 and lam < 0.6:
        lam = 0.6  # strong negative emotion: match it with clearer empathy (paper, 2.4)
        fixes.append("match_strong_emotion")
    if reply == "neutral":
        lam = min(lam, 0.3)
    return Decision(reply, round(lam, 2), tuple(fixes))


# --- Vocalizer ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Delivery:
    """What the TTS gets for the whole reply."""

    feeling: str
    intensity: float
    speed: float
    patient: bool  # slower, with short pauses between phrases
    note: str  # natural-language delivery instruction

    def as_dict(self) -> dict[str, object]:
        return {"feeling": self.feeling, "intensity": self.intensity, "speed": self.speed, "patient": self.patient}


_FEELING = {
    "warm": "warm and friendly, a gentle smile in the voice",
    "upbeat": "upbeat and positive, brighter",
    "reassuring": "reassuring and patient, softer and kind",
    "serious": "serious and measured, a little lower, no smile",
    "apologetic": "sincerely, gently apologetic",
    "neutral": "even and conversational",
}


def _degree(lam: float) -> str:
    return "subtly" if lam < 0.35 else "clearly" if lam < 0.7 else "strongly, though still composed and natural,"


def vocalize(reply: str, intensity: float, s: ParalinguisticState | None) -> Delivery:
    """Two-stage control (equation 7): base from (e, lambda), then refined by the caller's state."""
    lam, speed = clip(intensity), 1.0
    # Stage 1: emotion and intensity.
    if reply in ("serious", "reassuring", "apologetic"):
        speed -= 0.04 * lam
    elif reply == "upbeat":
        speed += 0.04 * lam
    # Stage 2: adapt to the caller.
    patient = False
    if s is not None:
        halting = (s.pause_ratio is not None and s.pause_ratio >= 0.35) or (s.certainty is not None and s.certainty < 0.4)
        if halting:
            patient, speed = True, speed - 0.05
            if reply not in ("reassuring", "apologetic"):
                lam *= 0.7  # gentler delivery for an unsure caller
        if user_state(s) == "rushed":
            speed += 0.07
        if s.negative_arousal >= 0.5 and reply in ("reassuring", "apologetic"):
            lam = max(lam, 0.6)
    lam, speed = round(clip(lam), 2), round(clip(speed, 0.85, 1.12), 2)
    d = Delivery(reply, lam, speed, patient, "")
    return replace(d, note=describe_delivery(d))


def describe_delivery(d: Delivery) -> str:
    note = f"Emotion for this reply: {_degree(d.intensity)} {_FEELING.get(d.feeling, _FEELING['neutral'])}."
    if d.patient:
        note += " Speak patiently, with short natural pauses between phrases; the caller is unsure, so don't rush them."
    return note


def shape_text(text: str, d: Delivery | None, *, headline: bool = False) -> str:
    """Text-side prosody shaping: calm styles never exclaim; a strongly upbeat headline may; patient delivery gets a
    breath after the opening clause."""
    if d is None:
        return text
    if d.feeling in CALM_STYLES:
        text = text.replace("!", ".")
    elif d.feeling == "upbeat" and d.intensity >= 0.6 and headline and text.endswith(".") and not text.endswith("..."):
        text = text[:-1] + "!"
    if d.patient and headline:
        text = re.sub(r",\s+", "... ", text, count=1)
    return text


def apply_to(style: object, d: Delivery) -> object:
    """Fold a delivery into a voice-layer Style (duck-typed to keep this module free of voice imports)."""
    return replace(style, feeling=d.feeling, intensity=d.intensity, patient=d.patient,  # type: ignore[arg-type]
                   speed=d.speed if d.speed != 1.0 else getattr(style, "speed", None))
