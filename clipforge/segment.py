"""Clip scoring: find the moments worth posting, and say why.

ClipForge scores without a black box. Every candidate window gets a
0-100 score built from five visible components, and every clip ships
with the reasons that earned its score, so the user can see exactly
what the machine liked:

* hook (35): the opening line asks a question, names a number, or uses
  a hook word ("secret", "mistake", "stop", "never", "free", "how to").
* energy (25): the window is louder than the video's average speech.
* density (15): the speaker is talking fast, with few dead pauses.
* completeness (15): the window starts and ends on sentence
  boundaries and does not cut a sentence in half.
* length fit (10): the window lands near the target length (45 s).

Transcript mode builds windows from sentences. Audio-only mode builds
them from speech spans (no transcript available) and scores on energy,
density and length fit only, which the report says plainly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .audio import AudioAnalysis
from .transcribe import TranscriptSegment

HOOK_WORDS = {
    "secret", "mistake", "stop", "never", "free", "exactly", "nobody",
    "everyone", "truth", "hack", "warning", "imagine", "look", "listen",
    "first", "best", "worst", "easy", "simple", "insane", "crazy",
    "actually", "finally", "believe", "nobody tells you", "here is",
    "here's", "this is", "watch this", "pay attention", "biggest",
    "worst", "amazing", "incredible", "shocking", "forbidden",
}
QUESTION_WORDS = {"how", "why", "what", "when", "where", "who", "which", "can", "should", "is", "are", "do", "does"}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")


@dataclass
class Sentence:
    start: float
    end: float
    text: str


@dataclass
class ClipCandidate:
    start: float
    end: float
    score: float  # 0-100
    reasons: list[str] = field(default_factory=list)
    components: dict[str, float] = field(default_factory=dict)
    text: str = ""
    source: str = "transcript"  # or "audio"

    @property
    def duration(self) -> float:
        return self.end - self.start


def split_sentences(segments: list[TranscriptSegment]) -> list[Sentence]:
    """Split transcript segments into sentences with timings.

    A Whisper segment usually holds one or two sentences. Long segments
    are split on sentence-ending punctuation, with the time split
    proportionally to word count, which is accurate enough for cutting.
    """
    sentences: list[Sentence] = []
    for seg in segments:
        parts = _SENTENCE_END.split(seg.text.strip())
        if len(parts) == 1:
            sentences.append(Sentence(seg.start, seg.end, seg.text.strip()))
            continue
        total_words = max(1, sum(len(p.split()) for p in parts))
        cursor = seg.start
        span = max(0.01, seg.end - seg.start)
        for part in parts:
            words = max(1, len(part.split()))
            piece = span * words / total_words
            sentences.append(Sentence(cursor, min(seg.end, cursor + piece), part.strip()))
            cursor += piece
    return [s for s in sentences if s.text]


def _hook_score(opening: str) -> tuple[float, list[str]]:
    """Score the opening line of a window, 0-1, with reasons."""
    text = opening.strip()
    lower = text.lower()
    reasons: list[str] = []
    score = 0.0
    if "?" in text:
        score += 0.45
        reasons.append("opens with a question")
    first_words = lower.split()[:3]
    if first_words and first_words[0] in QUESTION_WORDS and "?" in text:
        score += 0.15
    if _NUMBER.search(text):
        score += 0.20
        reasons.append("opens with a number")
    hits = [w for w in HOOK_WORDS if w in lower]
    if hits:
        score += min(0.30, 0.15 * len(hits))
        reasons.append(f"hook words: {', '.join(sorted(set(hits))[:3])}")
    if len(text) <= 90 and score > 0:
        score += 0.10
        reasons.append("short, punchy opener")
    return min(1.0, score), reasons


def _energy_score(mean_db: float, baseline_db: float) -> float:
    """0-1: how much louder this window is than the video average."""
    if mean_db == float("-inf"):
        return 0.0
    diff = mean_db - baseline_db
    return max(0.0, min(1.0, 0.5 + diff / 12.0))


def _length_score(duration: float, target: float, max_secs: float) -> float:
    if duration <= 0:
        return 0.0
    if duration <= target:
        return duration / target
    over = (duration - target) / max(1.0, max_secs - target)
    return max(0.0, 1.0 - over)


def build_transcript_candidates(
    sentences: list[Sentence],
    audio: AudioAnalysis | None,
    min_secs: float = 30.0,
    max_secs: float = 90.0,
    target_secs: float = 45.0,
) -> list[ClipCandidate]:
    """Slide a window over sentences and score every viable clip."""
    if not sentences:
        return []
    baseline = -30.0
    if audio is not None:
        voiced = [v for v in audio.energy if v != float("-inf")]
        if voiced:
            baseline = sum(voiced) / len(voiced)

    candidates: list[ClipCandidate] = []
    n = len(sentences)
    for i in range(n):
        words = 0
        for j in range(i, n):
            words += len(sentences[j].text.split())
            start, end = sentences[i].start, sentences[j].end
            duration = end - start
            if duration < min_secs:
                continue
            if duration > max_secs:
                break
            hook, hook_reasons = _hook_score(sentences[i].text)
            mean_db = audio.mean_energy(start, end) if audio else float("-inf")
            energy = _energy_score(mean_db, baseline)
            wpm = (words / duration) * 60 if duration else 0
            density = max(0.0, min(1.0, (wpm - 60) / 120.0))
            length = _length_score(duration, target_secs, max_secs)
            completeness = 1.0  # windows always start/end on sentences
            score = (
                35 * hook + 25 * energy + 15 * density
                + 15 * completeness + 10 * length
            )
            reasons = list(hook_reasons)
            if energy >= 0.7:
                reasons.append(f"high energy ({mean_db:.0f} dB vs {baseline:.0f} dB average)")
            if density >= 0.6:
                reasons.append(f"fast-paced delivery ({wpm:.0f} words/min)")
            if length >= 0.9:
                reasons.append(f"near target length ({duration:.0f}s)")
            if not reasons:
                reasons.append("clean sentence-boundary window")
            candidates.append(
                ClipCandidate(
                    start=start,
                    end=end,
                    score=round(score, 1),
                    reasons=reasons,
                    components={
                        "hook": round(hook, 2),
                        "energy": round(energy, 2),
                        "density": round(density, 2),
                        "completeness": round(completeness, 2),
                        "length": round(length, 2),
                    },
                    text=" ".join(s.text for s in sentences[i:j + 1]),
                    source="transcript",
                )
            )
    return candidates


def build_audio_candidates(
    audio: AudioAnalysis,
    duration: float,
    min_secs: float = 30.0,
    max_secs: float = 90.0,
    target_secs: float = 45.0,
) -> list[ClipCandidate]:
    """Build candidates from speech spans when no transcript exists.

    Speech spans are merged into windows near the target length, then
    scored on energy, speech density and length fit only.
    """
    voiced = [v for v in audio.energy if v != float("-inf")]
    baseline = sum(voiced) / len(voiced) if voiced else -30.0
    candidates: list[ClipCandidate] = []
    spans = list(audio.speech)
    for i in range(len(spans)):
        for j in range(i, len(spans)):
            start, end = spans[i][0], spans[j][1]
            length = end - start
            if length < min_secs:
                continue
            if length > max_secs:
                break
            mean_db = audio.mean_energy(start, end)
            energy = _energy_score(mean_db, baseline)
            speech_time = sum(min(e, end) - max(s, start) for s, e in spans[i:j + 1])
            density = max(0.0, min(1.0, speech_time / length))
            length_score = _length_score(length, target_secs, max_secs)
            score = 50 * energy + 25 * density + 25 * length_score
            reasons = ["audio-only pick, no transcript available"]
            if energy >= 0.7:
                reasons.append(f"high energy ({mean_db:.0f} dB vs {baseline:.0f} dB average)")
            if density >= 0.9:
                reasons.append("near-continuous speech, no dead air")
            candidates.append(
                ClipCandidate(
                    start=start,
                    end=end,
                    score=round(score, 1),
                    reasons=reasons,
                    components={
                        "hook": 0.0,
                        "energy": round(energy, 2),
                        "density": round(density, 2),
                        "completeness": 0.5,
                        "length": round(length_score, 2),
                    },
                    text="",
                    source="audio",
                )
            )
    return candidates


def pick_best(
    candidates: list[ClipCandidate],
    count: int,
    min_gap: float = 5.0,
) -> list[ClipCandidate]:
    """Greedily take the highest-scoring clips that do not overlap.

    A picked clip blocks any candidate starting within *min_gap*
    seconds of it, so the top N are genuinely different moments, not
    five versions of the same minute.
    """
    ranked = sorted(candidates, key=lambda c: (-c.score, c.start))
    picked: list[ClipCandidate] = []
    for cand in ranked:
        if len(picked) >= count:
            break
        clash = any(
            not (cand.end + min_gap <= p.start or cand.start >= p.end + min_gap)
            for p in picked
        )
        if not clash:
            picked.append(cand)
    return sorted(picked, key=lambda c: c.start)
