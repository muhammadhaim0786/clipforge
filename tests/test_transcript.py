"""Unit tests for SRT/VTT parsing and writing (round-trip fidelity)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clipforge.transcribe import (  # noqa: E402
    TranscriptError,
    parse_transcript,
    parse_vtt,
    split_cues,
    write_srt,
)

SRT_SAMPLE = """1
00:00:01,000 --> 00:00:04,500
Hello world.
This is line two.

2
00:00:05,000 --> 00:00:08,000
Second cue <b>with a tag</b>.
"""

VTT_SAMPLE = """WEBVTT

00:00:01.000 --> 00:00:04.500
Hello world.

NOTE a comment block
00:00:05.000 --> 00:00:08.000 align:start
Second cue.
"""


class TestTranscriptParsing(unittest.TestCase):
    def _write(self, content: str, suffix: str) -> str:
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        return path

    def test_parse_srt(self):
        path = self._write(SRT_SAMPLE, ".srt")
        segs = parse_transcript(path)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start, 1.0)
        self.assertAlmostEqual(segs[0].end, 4.5)
        self.assertEqual(segs[0].text, "Hello world. This is line two.")
        self.assertEqual(segs[1].text, "Second cue with a tag.")

    def test_parse_vtt(self):
        path = self._write(VTT_SAMPLE, ".vtt")
        segs = parse_vtt(path)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start, 1.0)
        self.assertAlmostEqual(segs[1].end, 8.0)

    def test_empty_file_raises(self):
        path = self._write("nothing here\n", ".srt")
        with self.assertRaises(TranscriptError):
            parse_transcript(path)

    def test_unsupported_extension_raises(self):
        path = self._write(SRT_SAMPLE, ".txt")
        with self.assertRaises(TranscriptError):
            parse_transcript(path)

    def test_srt_round_trip(self):
        path = self._write(SRT_SAMPLE, ".srt")
        segs = parse_transcript(path)
        out = os.path.join(tempfile.mkdtemp(), "out.srt")
        write_srt(segs, out)
        again = parse_transcript(out)
        self.assertEqual(len(again), len(segs))
        for a, b in zip(again, segs):
            self.assertAlmostEqual(a.start, b.start, places=2)
            self.assertAlmostEqual(a.end, b.end, places=2)
            self.assertEqual(a.text, b.text)

    def test_missing_file_raises(self):
        with self.assertRaises(TranscriptError):
            parse_transcript("/nonexistent/nope.srt")


class TestSplitCues(unittest.TestCase):
    def test_short_segment_unchanged(self):
        from clipforge.transcribe import TranscriptSegment

        segs = [TranscriptSegment(0, 2, "Hello world.")]
        self.assertEqual(split_cues(segs), segs)

    def test_long_segment_splits_to_short_cues(self):
        from clipforge.transcribe import TranscriptSegment

        text = "one two three four five six seven eight nine ten eleven twelve"
        segs = split_cues([TranscriptSegment(0, 12, text)])
        self.assertEqual(len(segs), 3)
        for seg in segs:
            self.assertLessEqual(len(seg.text.split()), 5)
            self.assertLessEqual(seg.duration, 5.01)
        self.assertEqual(" ".join(s.text for s in segs), text)
        self.assertAlmostEqual(segs[0].start, 0.0)
        self.assertAlmostEqual(segs[-1].end, 12.0)

    def test_cues_stay_in_order_without_gaps(self):
        from clipforge.transcribe import TranscriptSegment

        segs = split_cues([TranscriptSegment(5, 20, "a b c d e f g h i j k")])
        for a, b in zip(segs, segs[1:]):
            self.assertAlmostEqual(a.end, b.start, places=2)


class TestWriteAss(unittest.TestCase):
    def test_ass_carries_real_frame_resolution(self):
        from clipforge.transcribe import TranscriptSegment, write_ass

        out = os.path.join(tempfile.mkdtemp(), "out.ass")
        write_ass([TranscriptSegment(0.04, 1.81, "How do you catch a")], out)
        text = open(out, encoding="utf-8").read()
        self.assertIn("PlayResX: 1080", text)
        self.assertIn("PlayResY: 1920", text)
        self.assertIn("Dialogue: 0,0:00:00.04,0:00:01.81,Default,,0,0,0,,How do you catch a", text)
        self.assertIn("Alignment", text)


if __name__ == "__main__":
    unittest.main()
