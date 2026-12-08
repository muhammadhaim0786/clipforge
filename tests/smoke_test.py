"""End-to-end smoke test for ClipForge.

Builds a real test video (synthesised speech, known script), then runs
the actual CLI three ways and checks the real outputs:

1. Whisper mode: local faster-whisper transcribes the speech, the
   scorer ranks the hook question first, clips render vertical
   (1080x1920) with burned-in captions.
2. Transcript mode: the fixture SRT drives the same pipeline.
3. Audio-only mode: --no-whisper still produces valid vertical clips.

Plus the realistic failure cases: a missing file, a non-media file,
and a video with no audio track must all fail with a clear error and
a non-zero exit code, never a traceback or a half-written clip.

Run with the venv that has the optional deps:
    ~/.cf-venv/bin/python tests/smoke_test.py
or with plain python3 for the transcript and audio-only paths:
    python3 tests/smoke_test.py --no-whisper-test
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from clipforge.probe import probe  # noqa: E402

FIXTURE_VIDEO = os.path.join(ROOT, "tests", "fixtures", "test.mp4")
FIXTURE_SRT = os.path.join(ROOT, "tests", "fixtures", "test.srt")


def _run_cli(args: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "clipforge", *args]
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, timeout=1200, env=full_env
    )


class SmokeTest(unittest.TestCase):
    out_dir: str

    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.isfile(FIXTURE_VIDEO):
            raise unittest.SkipTest("fixture video missing; run tools/make_test_video.py first")

    def setUp(self) -> None:
        self.out_dir = tempfile.mkdtemp(prefix="clipforge-smoke-")
        self.addCleanup(shutil.rmtree, self.out_dir, ignore_errors=True)

    def _assert_clip_set(self, out: str, count: int, min_s: float, max_s: float) -> list[dict]:
        clips = sorted(f for f in os.listdir(out) if f.startswith("clip-") and f.endswith(".mp4"))
        self.assertEqual(len(clips), count, f"expected {count} clips, got {clips}")
        for name in clips:
            info = probe(os.path.join(out, name))
            self.assertEqual((info.width, info.height), (1080, 1920),
                             f"{name} is not vertical 1080x1920")
            self.assertGreaterEqual(info.duration, min_s - 0.5)
            self.assertLessEqual(info.duration, max_s + 0.5)
            self.assertTrue(info.has_audio, f"{name} has no audio track")
        for name in ("report.json", "report.md", "review.html"):
            self.assertTrue(os.path.isfile(os.path.join(out, name)), f"missing {name}")
        with open(os.path.join(out, "report.json"), encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(len(report["clips"]), count)
        for clip in report["clips"]:
            self.assertGreaterEqual(clip["score"], 0)
            self.assertLessEqual(clip["score"], 100)
            self.assertTrue(clip["reasons"], "clip without reasons")
        return report["clips"]

    def test_whisper_mode(self):
        """Full pipeline: local Whisper, scoring, vertical captioned clips."""
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            self.skipTest("faster-whisper not installed in this interpreter")
        proc = _run_cli([
            FIXTURE_VIDEO, "--out", self.out_dir,
            "--count", "2", "--min-secs", "20", "--max-secs", "60",
            "--target-secs", "35", "--whisper-model", "tiny",
        ])
        self.assertEqual(proc.returncode, 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}")
        # The 70.7s fixture holds at most two non-overlapping 20s+
        # windows with the 5s separation rule: the hook window
        # (8.2-31.4s) and the tail window (47.9-69.2s) leave only a
        # 16.5s gap between them, below the 20s minimum.
        clips = self._assert_clip_set(self.out_dir, 2, 20, 60)
        with open(os.path.join(self.out_dir, "report.json"), encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertTrue(report["source"]["transcript_source"].startswith("whisper"),
                        "expected Whisper to be the transcript source")
        texts = " ".join(c.get("text", "") for c in clips).lower()
        self.assertIn("bug", texts, "expected the hook line about catching a bug to be clipped")
        top = max(clips, key=lambda c: c["score"])
        self.assertIn("bug", top["text"].lower(),
                      "highest-scored clip should be the hook question about the bug")

    def test_transcript_mode(self):
        proc = _run_cli([
            FIXTURE_VIDEO, "--out", self.out_dir,
            "--transcript", FIXTURE_SRT,
            "--count", "2", "--min-secs", "20", "--max-secs", "60",
            "--target-secs", "35",
        ])
        self.assertEqual(proc.returncode, 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}")
        clips = self._assert_clip_set(self.out_dir, 2, 20, 60)
        self.assertTrue(any("bug" in c["text"].lower() for c in clips))

    def test_audio_only_mode(self):
        proc = _run_cli([
            FIXTURE_VIDEO, "--out", self.out_dir, "--no-whisper",
            "--count", "2", "--min-secs", "20", "--max-secs", "60",
            "--target-secs", "35",
        ])
        self.assertEqual(proc.returncode, 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}")
        self._assert_clip_set(self.out_dir, 2, 20, 60)
        with open(os.path.join(self.out_dir, "report.json"), encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["source"]["transcript_source"], "audio-only")

    def test_missing_file_fails_cleanly(self):
        proc = _run_cli(["/nonexistent/video.mp4", "--out", self.out_dir])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no such file", proc.stderr.lower())
        self.assertNotIn("Traceback", proc.stderr)

    def test_non_media_file_fails_cleanly(self):
        junk = os.path.join(self.out_dir, "junk.txt")
        with open(junk, "w", encoding="utf-8") as fh:
            fh.write("this is not a video\n")
        proc = _run_cli([junk, "--out", self.out_dir])
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)

    def test_video_without_audio_fails_cleanly(self):
        silent = os.path.join(self.out_dir, "silent.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=duration=30:size=1280x720:rate=30",
            "-c:v", "libx264", "-preset", "veryfast", silent,
        ], check=True, timeout=120)
        proc = _run_cli([silent, "--out", self.out_dir])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no audio", proc.stderr.lower())
        self.assertNotIn("Traceback", proc.stderr)

    def test_bad_length_args_fail_cleanly(self):
        proc = _run_cli([
            FIXTURE_VIDEO, "--out", self.out_dir,
            "--min-secs", "90", "--max-secs", "30",
        ])
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--no-whisper-test", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.no_whisper_test:
        SmokeTest.test_whisper_mode = unittest.skip("whisper test skipped")(SmokeTest.test_whisper_mode)
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
