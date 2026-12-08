"""Build a deterministic test video for ClipForge's smoke test.

Two modes:

* Speech (default when the hatch `tts` CLI is available): synthesises
  a short podcast-style script with real spoken lines, including a
  strong hook question, a numbered list, a quiet stretch and a loud
  stretch, with known timings, and writes the matching SRT. This is
  the realistic end-to-end fixture: Whisper should recover the words,
  the scorer should rank the hook window first, and the renderer
  should burn the captions in.
* Tones (fallback): sine bursts at different amplitudes separated by
  silence, with a synthetic SRT on the same timings, for machines
  without the `tts` CLI.

Usage:
    python tools/make_test_video.py --out tests/fixtures/test.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000

# (text, silence after in seconds, loudness 0.0-1.0)
SCRIPT: list[tuple[str, float, float]] = [
    ("Welcome back to the show. Today we are talking about software testing, and why most teams get it wrong.", 1.0, 0.7),
    ("How do you catch a bug that only appears once in a thousand runs? The secret is to stop guessing and start measuring. Flaky tests are not random, they leave fingerprints.", 1.5, 1.0),
    ("Here are three things I check first. One, the test order. Two, shared state between tests. Three, the clock. If your test depends on the time of day, it will fail at midnight.", 1.0, 0.9),
    ("Let me tell you a quick story. Last year a test failed only on Fridays. It took us two weeks to find it. The cause was a cleanup job that ran every Friday at noon.", 2.0, 0.6),
    ("The biggest mistake teams make is rerunning a red test until it goes green. That hides the bug instead of fixing it. Never do that. Quarantine it, log it, fix it.", 1.0, 1.0),
    ("So what should you do on Monday morning? Open your flakiest test, read it like a crime scene, and ask what changed. That is all for today. Thanks for listening.", 0.5, 0.7),
]


def _fmt_ts(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _write_wav(samples: list[int], path: str) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _read_wav(path: str) -> list[int]:
    with wave.open(path, "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return list(struct.unpack(f"<{len(raw) // 2}h", raw))


def _scale(samples: list[int], factor: float) -> list[int]:
    return [max(-32768, min(32767, int(s * factor))) for s in samples]


def _silence(seconds: float) -> list[int]:
    return [0] * int(SAMPLE_RATE * seconds)


async def _synth_line(text: str, tmp_mp3: str) -> None:
    """Synthesise one line with the hatch `tts` CLI (the VM's working voice route)."""
    tts_bin = shutil.which("tts") or "/opt/hatch/bin/tts"
    proc = await asyncio.create_subprocess_exec(
        tts_bin, "--text", text, "--output", tmp_mp3,
        "--timeout-secs", "120",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"tts failed: {err.decode(errors='replace').strip()[:200]}")


def _speech_audio(tmpdir: Path) -> tuple[list[int], list[tuple[float, float, str]]]:
    """Synthesise the script; return (samples, [(start, end, text)])."""
    samples: list[int] = []
    cues: list[tuple[float, float, str]] = []
    cursor = 0.0
    for idx, (text, gap, loud) in enumerate(SCRIPT):
        mp3 = str(tmpdir / f"line{idx}.mp3")
        wav = str(tmpdir / f"line{idx}.wav")
        asyncio.run(_synth_line(text, mp3))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", mp3,
             "-ac", "1", "-ar", str(SAMPLE_RATE), wav],
            check=True, timeout=120,
        )
        line = _scale(_read_wav(wav), loud)
        start = cursor
        samples.extend(line)
        cursor += len(line) / SAMPLE_RATE
        cues.append((start, cursor, text))
        gap_samples = _silence(gap)
        samples.extend(gap_samples)
        cursor += gap
    return samples, cues


def _tone_audio() -> tuple[list[int], list[tuple[float, float, str]]]:
    """Fallback fixture: tone bursts with a synthetic SRT on the same timings."""
    samples: list[int] = []
    cues: list[tuple[float, float, str]] = []
    cursor = 0.0
    for idx, (text, gap, loud) in enumerate(SCRIPT):
        dur = 6.0 + idx * 2.0
        freq = 220.0 + idx * 60.0
        n = int(SAMPLE_RATE * dur)
        tone = [
            int(12000 * loud * math.sin(2 * math.pi * freq * t / SAMPLE_RATE))
            for t in range(n)
        ]
        start = cursor
        samples.extend(tone)
        cursor += dur
        cues.append((start, cursor, text))
        samples.extend(_silence(gap))
        cursor += gap
    return samples, cues


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ClipForge's test video fixture.")
    parser.add_argument("--out", default="tests/fixtures/test.mp4")
    parser.add_argument("--srt", default="tests/fixtures/test.srt")
    parser.add_argument("--tones", action="store_true",
                        help="use tone bursts instead of synthesised speech")
    args = parser.parse_args()

    out_path = Path(args.out)
    srt_path = Path(args.srt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import tempfile

    with tempfile.TemporaryDirectory(prefix="clipforge-fixture-") as tmp:
        tmpdir = Path(tmp)
        if args.tones:
            samples, cues = _tone_audio()
            print("fixture: tone mode (no speech synthesis)")
        else:
            try:
                samples, cues = _speech_audio(tmpdir)
                print("fixture: speech mode (hatch tts)")
            except Exception as exc:  # noqa: BLE001 - fixture fallback
                print(f"speech synthesis failed ({exc}), falling back to tones")
                samples, cues = _tone_audio()
        wav_path = tmpdir / "audio.wav"
        _write_wav(samples, str(wav_path))
        total = len(samples) / SAMPLE_RATE

        with open(srt_path, "w", encoding="utf-8") as fh:
            for idx, (start, end, text) in enumerate(cues, start=1):
                fh.write(f"{idx}\n{_fmt_ts(start)} --> {_fmt_ts(end)}\n{text}\n\n")

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=duration={total:.2f}:size=1280x720:rate=30",
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(out_path),
        ]
        subprocess.run(cmd, check=True, timeout=600)
    print(f"wrote {out_path} ({total:.1f}s) and {srt_path} ({len(cues)} cues)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
