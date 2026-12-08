"""Media probing via ffprobe.

Wraps ffprobe's JSON output into a small, typed result. ClipForge never
guesses at a file's duration or shape: every cut is computed from what
ffprobe actually reports, and a file ffprobe cannot read is rejected
before any work starts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass


class ProbeError(Exception):
    """Raised when a media file cannot be probed."""


@dataclass
class MediaInfo:
    path: str
    duration: float  # seconds
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool
    audio_codec: str | None = None
    video_codec: str | None = None

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


def _parse_fps(value: str | None) -> float:
    if not value:
        return 0.0
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            return float(num) / float(den) if float(den) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def probe(path: str) -> MediaInfo:
    """Return duration, dimensions and stream info for *path*.

    Raises ProbeError if ffprobe is missing or the file is unreadable.
    """
    if shutil.which("ffprobe") is None:
        raise ProbeError("ffprobe not found on PATH. Install ffmpeg first.")
    cmd = [
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json", path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise ProbeError(f"ffprobe timed out on {path}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise ProbeError(
            f"ffprobe could not read {path}: {detail[-1] if detail else 'unknown error'}"
        )
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"ffprobe returned invalid JSON for {path}") from exc

    fmt = data.get("format", {})
    try:
        duration = float(fmt.get("duration", 0) or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise ProbeError(f"{path} has no readable duration (not a media file?)")

    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if video is None:
        raise ProbeError(f"{path} has no video stream, nothing to clip")

    return MediaInfo(
        path=path,
        duration=duration,
        width=int(video.get("width", 0) or 0),
        height=int(video.get("height", 0) or 0),
        fps=_parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        has_audio=audio is not None,
        has_video=True,
        audio_codec=(audio or {}).get("codec_name"),
        video_codec=video.get("codec_name"),
    )


def check_tools() -> dict[str, bool]:
    """Report which external tools ClipForge can use on this machine."""
    found = {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
    }
    try:
        import faster_whisper  # noqa: F401

        found["faster-whisper"] = True
    except ImportError:
        found["faster-whisper"] = False
    return found
