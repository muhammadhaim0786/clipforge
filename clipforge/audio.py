"""Audio analysis: silence detection, loudness, speech spans.

Everything here is computed from the actual audio, never guessed:

* ``extract_wav`` pulls a 16 kHz mono WAV with ffmpeg (the format
  Whisper wants, and the format the energy math reads).
* ``detect_silence`` runs ffmpeg's silencedetect filter and parses its
  output into (start, end) silence spans.
* ``energy_curve`` reads the WAV with the stdlib ``wave`` module and
  returns per-second RMS loudness in dBFS, so scoring can tell a loud,
  energetic moment from a quiet one without any model.
* ``speech_spans`` inverts the silences into the stretches where
  someone is actually talking.
"""

from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass


class AudioError(Exception):
    """Raised when audio cannot be extracted or analysed."""


def extract_wav(video_path: str, wav_path: str, sample_rate: int = 16000) -> str:
    """Extract mono audio at *sample_rate* Hz to *wav_path*."""
    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg not found on PATH. Install ffmpeg first.")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "wav", wav_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise AudioError(
            f"could not extract audio from {video_path}: "
            f"{detail[-1] if detail else 'ffmpeg failed'}"
        )
    return wav_path


_SILENCE_START = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


def detect_silence(
    video_path: str,
    noise_db: float = -35.0,
    min_silence: float = 0.4,
) -> list[tuple[float, float]]:
    """Return (start, end) spans of silence in the audio track.

    Uses ffmpeg's silencedetect filter. Anything quieter than
    *noise_db* dB for at least *min_silence* seconds counts as silence.
    """
    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg not found on PATH. Install ffmpeg first.")
    cmd = [
        "ffmpeg", "-v", "info", "-i", video_path,
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    silences: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in (proc.stderr or "").splitlines():
        m_start = _SILENCE_START.search(line)
        if m_start:
            open_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END.search(line)
        if m_end and open_start is not None:
            silences.append((open_start, float(m_end.group(1))))
            open_start = None
    if open_start is not None:
        # Trailing silence runs to the end of the file; the caller caps
        # it against the media duration.
        silences.append((open_start, float("inf")))
    return silences


def energy_curve(wav_path: str, window: float = 1.0) -> list[float]:
    """Per-*window* RMS loudness in dBFS, one value per second by default.

    Pure stdlib: reads the WAV frames and computes RMS per window.
    Silence reads as -inf; callers should treat -inf as "no energy".
    """
    with wave.open(wav_path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    if width == 2:
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    elif width == 1:
        samples = tuple((b - 128) * 256 for b in raw)
    elif width == 4:
        samples = struct.unpack(f"<{len(raw) // 4}i", raw)
        samples = tuple(s // 65536 for s in samples)
    else:
        raise AudioError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        samples = tuple(
            sum(samples[i * channels:(i + 1) * channels]) // channels
            for i in range(len(samples) // channels)
        )
    per_window = max(1, int(rate * window))
    curve: list[float] = []
    for start in range(0, len(samples), per_window):
        chunk = samples[start:start + per_window]
        if not chunk:
            break
        mean_sq = sum(s * s for s in chunk) / len(chunk)
        if mean_sq <= 0:
            curve.append(float("-inf"))
        else:
            # 16-bit full scale is 32768.
            curve.append(20 * math.log10(math.sqrt(mean_sq) / 32768.0))
    return curve


def speech_spans(
    silences: list[tuple[float, float]],
    duration: float,
    min_speech: float = 0.8,
    merge_gap: float = 0.4,
) -> list[tuple[float, float]]:
    """Invert silence spans into (start, end) spans where audio is present.

    Gaps shorter than *merge_gap* are glued together (a breath between
    words is not a new speech span), and spans shorter than
    *min_speech* are dropped as noise.
    """
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in sorted(silences):
        end = min(end, duration)
        if start > cursor:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        spans.append((cursor, duration))

    merged: list[tuple[float, float]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s >= min_speech]


@dataclass
class AudioAnalysis:
    wav_path: str
    silences: list[tuple[float, float]]
    speech: list[tuple[float, float]]
    energy: list[float]  # dBFS per second

    def mean_energy(self, start: float, end: float) -> float:
        """Mean dBFS over [start, end); -inf if the span is silent."""
        lo = max(0, int(start))
        hi = min(len(self.energy), max(lo + 1, int(end) + 1))
        values = [v for v in self.energy[lo:hi] if v != float("-inf")]
        if not values:
            return float("-inf")
        return sum(values) / len(values)
