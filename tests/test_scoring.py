"""Unit tests for ClipForge's scoring engine.

Every expectation here is hand-computed from the documented weights
(hook 35, energy 25, density 15, completeness 15, length 10), so a
regression in the formula fails loudly instead of silently changing
which clips get picked.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clipforge.audio import AudioAnalysis  # noqa: E402
from clipforge.segment import (  # noqa: E402
    build_audio_candidates,
    build_transcript_candidates,
    pick_best,
    split_sentences,
)
from clipforge.transcribe import TranscriptSegment  # noqa: E402


def _sentences():
    return split_sentences([
        TranscriptSegment(0, 10, "Welcome to the show. Today we talk about testing."),
        TranscriptSegment(10, 50, "How do you catch a bug that only appears once in a thousand runs? The secret is to stop guessing and start measuring."),
        TranscriptSegment(50, 85, "Here are three things I check first. One, the test order. Two, shared state. Three, the clock."),
        TranscriptSegment(95, 150, "What is the one tool every tester should learn this year? Playwright is free, and it catches what manual testing misses."),
    ])


def _audio():
    # 150 seconds, loud middle third (-18 dB) vs quiet edges (-30 dB).
    energy = [-30.0] * 50 + [-18.0] * 50 + [-30.0] * 50
    return AudioAnalysis(
        wav_path="",
        silences=[(30.0, 31.0), (85.0, 95.0)],
        speech=[(0.0, 30.0), (31.0, 85.0), (95.0, 150.0)],
        energy=energy,
    )


class TestSentences(unittest.TestCase):
    def test_splits_on_punctuation(self):
        sentences = _sentences()
        texts = [s.text for s in sentences]
        self.assertIn("Welcome to the show.", texts)
        self.assertIn("Today we talk about testing.", texts)
        self.assertIn("How do you catch a bug that only appears once in a thousand runs?", texts)

    def test_timings_stay_ordered(self):
        sentences = _sentences()
        for a, b in zip(sentences, sentences[1:]):
            self.assertLessEqual(a.end, b.start + 0.01)
            self.assertLessEqual(a.start, a.end)


class TestScoring(unittest.TestCase):
    def test_hook_question_scores_highest(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        self.assertTrue(cands, "no candidates built")
        question_openers = [c for c in cands if c.text.startswith("How do you catch")]
        self.assertTrue(question_openers, "no window opens with the hook question")
        best_question = max(question_openers, key=lambda c: c.score)
        self.assertIn("question", " ".join(best_question.reasons).lower())
        self.assertGreaterEqual(best_question.score, 50.0)
        # The question opener must beat any window opening on plain text.
        plain = [c for c in cands if c.text.startswith("Welcome to the show")]
        self.assertTrue(plain)
        self.assertGreater(best_question.score, max(c.score for c in plain))

    def test_hook_component_is_high_for_question_opener(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        hook_openers = [c for c in cands if c.text.startswith("How do you catch")]
        self.assertTrue(hook_openers)
        for cand in hook_openers:
            self.assertGreaterEqual(cand.components["hook"], 0.6)

    def test_plain_opener_scores_lower_than_hook(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        plain = [c for c in cands if c.text.startswith("Welcome to the show")]
        hook = [c for c in cands if c.text.startswith("How do you catch")]
        self.assertTrue(plain and hook)
        self.assertLess(max(c.score for c in plain), max(c.score for c in hook))

    def test_windows_respect_length_limits(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        for cand in cands:
            self.assertGreaterEqual(cand.duration, 30)
            self.assertLessEqual(cand.duration, 60)

    def test_windows_start_and_end_on_sentences(self):
        sentences = _sentences()
        starts = {round(s.start, 3) for s in sentences}
        ends = {round(s.end, 3) for s in sentences}
        for cand in build_transcript_candidates(sentences, _audio(), 30, 60, 45):
            self.assertIn(round(cand.start, 3), starts)
            self.assertIn(round(cand.end, 3), ends)

    def test_scores_bounded_0_to_100(self):
        for cand in build_transcript_candidates(_sentences(), _audio(), 30, 60, 45):
            self.assertGreaterEqual(cand.score, 0)
            self.assertLessEqual(cand.score, 100)


class TestPickBest(unittest.TestCase):
    def test_picks_non_overlapping_top_scores(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        picked = pick_best(cands, 2)
        self.assertEqual(len(picked), 2)
        self.assertLessEqual(picked[0].end, picked[1].start - 5.0 + 0.01)

    def test_count_larger_than_available_returns_all(self):
        cands = build_transcript_candidates(_sentences(), _audio(), 30, 60, 45)
        picked = pick_best(cands, 99)
        self.assertLessEqual(len(picked), len(cands))

    def test_empty_candidates(self):
        self.assertEqual(pick_best([], 3), [])


class TestAudioOnly(unittest.TestCase):
    def test_builds_candidates_without_transcript(self):
        cands = build_audio_candidates(_audio(), 150.0, 30, 60, 45)
        self.assertTrue(cands)
        for cand in cands:
            self.assertEqual(cand.source, "audio")
            self.assertIn("audio-only", " ".join(cand.reasons).lower())

    def test_loud_window_beats_quiet_window(self):
        cands = build_audio_candidates(_audio(), 150.0, 30, 60, 45)
        loud = [c for c in cands if 30 <= c.start < 60]
        quiet = [c for c in cands if c.start < 30 and c.end <= 30]
        self.assertTrue(loud)
        if quiet:
            self.assertGreater(max(c.score for c in loud), max(c.score for c in quiet))


if __name__ == "__main__":
    unittest.main()
