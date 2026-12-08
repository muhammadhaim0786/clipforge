"""Transcription: local Whisper (optional) plus SRT/VTT files.

ClipForge transcribes with faster-whisper when it is installed, which
keeps everything offline on the user's own machine. When it is not
installed, the user can hand ClipForge a transcript file instead
(``--transcript``), or run in audio-only mode and still get clips from
the silence/energy analysis.

The SRT/VTT parsers are also what the caption renderer consumes, so
every format here is round-tripped by the test suite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    start: float  # seconds
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class TranscriptError(Exception):
    """Raised when a transcript cannot be read or produced."""


def _wav_to_float_array(wav_path: str) -> "object":
    """Decode a 16 kHz mono WAV to a float32 numpy array, stdlib only.

    faster-whisper decodes file paths through PyAV, and faster-whisper
    1.2.1 is incompatible with PyAV 19 (it passes a `metadata_errors`
    argument PyAV 19 no longer accepts). Decoding here with the stdlib
    `wave` module and handing Whisper raw samples avoids PyAV entirely,
    so transcription works whatever PyAV version the user has.
    """
    import struct
    import wave

    import numpy as np

    with wave.open(wav_path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise TranscriptError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        raise TranscriptError(f"expected 16 kHz audio, got {rate} Hz")
    return samples


def transcribe_with_whisper(
    wav_path: str,
    model: str = "tiny",
    language: str | None = None,
    device: str = "cpu",
) -> list[TranscriptSegment]:
    """Transcribe *wav_path* with a local faster-whisper model.

    The model is downloaded from Hugging Face on first use (tiny is
    ~75 MB) and then cached locally. Raises TranscriptError with a
    plain-English message when faster-whisper is not installed.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptError(
            "faster-whisper is not installed, so ClipForge cannot transcribe. "
            "Install it with: pip install faster-whisper "
            "or pass --transcript FILE.srt, or run without a transcript "
            "for audio-only clipping."
        ) from exc
    try:
        model_obj = WhisperModel(model, device=device, compute_type="int8")
        audio = _wav_to_float_array(wav_path)
        segments, _info = model_obj.transcribe(audio, language=language)
        out: list[TranscriptSegment] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                out.append(TranscriptSegment(float(seg.start), float(seg.end), text))
        return out
    except Exception as exc:  # model download failure, bad audio, etc.
        raise TranscriptError(f"local transcription failed: {exc}") from exc


_TS = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)


def _to_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(millis) / 1000.0
    )


def _strip_tags(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(text.split())


def parse_srt(path: str) -> list[TranscriptSegment]:
    """Parse an SRT subtitle file into transcript segments."""
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = fh.read()
    except OSError as exc:
        raise TranscriptError(f"could not read transcript {path}: {exc}") from exc
    blocks = re.split(r"\n\s*\n", raw.strip())
    segments: list[TranscriptSegment] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        stamp_idx = next((i for i, ln in enumerate(lines) if _TS.search(ln)), None)
        if stamp_idx is None:
            continue
        m = _TS.search(lines[stamp_idx])
        assert m is not None
        text = _strip_tags(" ".join(lines[stamp_idx + 1:]))
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4)),
                _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8)),
                text,
            )
        )
    if not segments:
        raise TranscriptError(f"no subtitle cues found in {path}")
    return segments


def parse_vtt(path: str) -> list[TranscriptSegment]:
    """Parse a WebVTT file into transcript segments."""
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = fh.read()
    except OSError as exc:
        raise TranscriptError(f"could not read transcript {path}: {exc}") from exc
    lines = raw.splitlines()
    segments: list[TranscriptSegment] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _TS.search(line)
        if m:
            text_parts: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_parts.append(lines[i].strip())
                i += 1
            text = _strip_tags(" ".join(text_parts))
            if text:
                segments.append(
                    TranscriptSegment(
                        _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4)),
                        _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8)),
                        text,
                    )
                )
            continue
        i += 1
    if not segments:
        raise TranscriptError(f"no subtitle cues found in {path}")
    return segments


def parse_transcript(path: str) -> list[TranscriptSegment]:
    """Parse an .srt or .vtt transcript file."""
    lower = path.lower()
    if lower.endswith(".srt"):
        return parse_srt(path)
    if lower.endswith(".vtt"):
        return parse_vtt(path)
    raise TranscriptError(f"unsupported transcript format: {path} (use .srt or .vtt)")


def split_cues(
    segments: list[TranscriptSegment],
    max_words: int = 5,
    max_secs: float = 3.0,
) -> list[TranscriptSegment]:
    """Split long transcript segments into short caption cues.

    Whisper returns one cue per breath, often a whole 20-second
    sentence, which burns in as a wall of text. Short cues of up to
    five words (about three seconds) keep captions to one or two
    lines at the bottom of the frame, the way short-form viewers
    expect. Timings split proportionally to word count.
    """
    out: list[TranscriptSegment] = []
    for seg in segments:
        words = seg.text.split()
        if len(words) <= max_words and seg.duration <= max_secs:
            out.append(seg)
            continue
        span = max(0.01, seg.duration)
        cursor = seg.start
        for i in range(0, len(words), max_words):
            chunk = words[i:i + max_words]
            piece = span * len(chunk) / len(words)
            out.append(TranscriptSegment(cursor, min(seg.end, cursor + piece), " ".join(chunk)))
            cursor += piece
    return out


def _fmt_ts(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(segments: list[TranscriptSegment], path: str) -> str:
    """Write transcript segments as an SRT file (for caption burn-in)."""
    with open(path, "w", encoding="utf-8") as fh:
        for idx, seg in enumerate(segments, start=1):
            fh.write(f"{idx}\n{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}\n{seg.text}\n\n")
    return path


def _fmt_ass_ts(seconds: float) -> str:
    total_cs = int(round(seconds * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def write_ass(
    segments: list[TranscriptSegment],
    path: str,
    width: int = 1080,
    height: int = 1920,
    font_size: int = 72,
    margin_v: int = 140,
) -> str:
    """Write transcript segments as an ASS subtitle file for burn-in.

    SRT files carry no sizing, and the subtitles filter converts them
    with a default 384-line play resolution, which scales every size
    and margin by 5x on a 1920-tall frame (captions land mid-frame and
    far too large). ASS sets PlayResX/PlayResY to the real frame size,
    so the font size and bottom margin mean exactly what they say.
    """
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,DejaVu Sans,"
        f"{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        f"1,0,0,0,100,100,0,0,1,3,1,2,40,40,{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for seg in segments:
        text = seg.text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        lines.append(
            f"Dialogue: 0,{_fmt_ass_ts(seg.start)},{_fmt_ass_ts(seg.end)},"
            f"Default,,0,0,0,,{text}"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path
