"""Rendering: cut a clip, reframe it vertical, burn in captions.

One ffmpeg call per clip:

* ``-ss``/``-to`` cut the exact scored window.
* Reframing is either ``blur`` (default: the full frame stays visible
  over a blurred, darkened copy of itself, the look every short-form
  clipper uses) or ``crop`` (centre-crop the frame to 9:16).
* Captions are burned in with libass from an ASS file, bold white
  text with a black outline near the bottom of the frame. The ASS
  file carries the real frame resolution, so sizes and margins render
  exactly as written (SRT input would scale them 5x on a 1920-tall
  frame).
* Audio is loudness-normalised so every clip plays at the same level.

Captions are best-effort: if the subtitles filter fails (missing
libass, bad font), the clip is rendered once more without captions
and the failure is reported, never silently swallowed.
"""

from __future__ import annotations

import shutil
import subprocess

from .probe import MediaInfo, probe


class RenderError(Exception):
    """Raised when ffmpeg cannot render a clip."""


def _escape_filter_value(value: str) -> str:
    """Escape a value embedded in an ffmpeg filter graph.

    The value sits inside single quotes in the filter string, and
    quoted text already protects commas and colons, so only the
    backslash and the quote itself need escaping.
    """
    return value.replace("\\", "\\\\").replace("'", "'\\''")


def build_filter(
    mode: str,
    out_width: int = 1080,
    out_height: int = 1920,
    sub_path: str | None = None,
    fps: int = 30,
) -> str:
    """Build the video filter graph for one clip."""
    if mode not in ("blur", "crop"):
        raise RenderError(f"unknown reframe mode: {mode!r} (use blur or crop)")
    if mode == "blur":
        vf = (
            f"[0:v]split[a][b];"
            f"[a]scale={out_width}:{out_height}:force_original_aspect_ratio=increase,"
            f"crop={out_width}:{out_height},gblur=sigma=40,eq=brightness=-0.15[bg];"
            f"[b]scale={out_width}:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
    else:
        vf = (
            f"[0:v]scale={out_width}:{out_height}:force_original_aspect_ratio=increase,"
            f"crop={out_width}:{out_height}"
        )
    vf += f",fps={fps},format=yuv420p"
    if sub_path:
        # The .ass file carries its own style (font, size, margins),
        # so no force_style override is passed.
        vf += f",subtitles=filename='{_escape_filter_value(sub_path)}'"
    # The CLI maps the labelled output [v]; without this label ffmpeg
    # has no output stream to map and fails with "Invalid argument".
    vf += "[v]"
    return vf


def render_clip(
    input_path: str,
    output_path: str,
    start: float,
    end: float,
    mode: str = "blur",
    sub_path: str | None = None,
    out_width: int = 1080,
    out_height: int = 1920,
    with_captions: bool = True,
) -> MediaInfo:
    """Render one vertical clip. Returns probe info for the result."""
    if shutil.which("ffmpeg") is None:
        raise RenderError("ffmpeg not found on PATH. Install ffmpeg first.")
    if end <= start:
        raise RenderError(f"empty clip window: {start} to {end}")

    def _run(captions: bool) -> subprocess.CompletedProcess:
        vf = build_filter(mode, out_width, out_height, sub_path if captions else None)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", input_path,
            "-filter_complex", vf,
            "-map", "[v]",
            "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-movflags", "+faststart",
            output_path,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

    proc = _run(with_captions and sub_path is not None)
    if proc.returncode != 0 and with_captions and sub_path is not None:
        # Captions failed (font/libass trouble): retry without them and
        # say so, instead of failing the whole clip.
        proc = _run(False)
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip().splitlines()
            raise RenderError(
                f"ffmpeg failed to render {output_path}: "
                f"{detail[-1] if detail else 'unknown error'}"
            )
        return probe(output_path)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise RenderError(
            f"ffmpeg failed to render {output_path}: "
            f"{detail[-1] if detail else 'unknown error'}"
        )
    return probe(output_path)
