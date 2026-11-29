#!/usr/bin/env python3
"""Tempo estimator and listening-mood tests. BPM is never taken from memory or the web."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tempo_mood import (
    listening_dimensions,
    measure_audio,
    title_keyword_hits,
    unmeasured_tempo,
    write_click_track,
)


HERE = Path(__file__).resolve().parent
TESTDATA = HERE / "testdata"


class TestClickTrackTempo(unittest.TestCase):
    def _measure(self, bpm, duration=8.0):
        path = TESTDATA / f"click_{int(bpm)}bpm.wav"
        write_click_track(path, bpm, duration_s=duration)
        result = measure_audio(path)
        return result

    def test_120_bpm_click_is_measured_near_120(self):
        result = self._measure(120.0, duration=8.0)
        self.assertEqual(result["tempo"]["source"], "measured")
        self.assertIsNotNone(result["tempo"]["bpm"])
        self.assertLessEqual(abs(result["tempo"]["bpm"] - 120.0), 5.0)
        self.assertEqual(result["audio_mood"]["source"], "measured")
        self.assertGreater(result["audio_mood"]["rms_energy"], 0)

    def test_90_and_140_bpm_clicks(self):
        for bpm, dur in ((90.0, 10.0), (140.0, 8.0)):
            result = self._measure(bpm, duration=dur)
            self.assertEqual(result["tempo"]["source"], "measured")
            self.assertLessEqual(abs(result["tempo"]["bpm"] - bpm), 5.0)

    def test_unmeasured_has_null_bpm(self):
        t = unmeasured_tempo()
        self.assertEqual(t["source"], "unmeasured")
        self.assertIsNone(t["bpm"])


class TestListeningMoodLexicon(unittest.TestCase):
    def test_title_cues_only_from_title_words(self):
        hits = title_keyword_hits("I Wanna Be Yours (Violin)")
        self.assertIn("violin", hits["title_cues"])
        # Artist identity is not a title cue
        no_cue = title_keyword_hits("Untamed")
        self.assertEqual(no_cue["title_cues"], [])

    def test_tension_and_resonance_words(self):
        fire = listening_dimensions("Fire", 1, 165, 165, 165)
        self.assertEqual(fire["source"], "derived")
        self.assertEqual(fire["tension"], 1.0)
        tears = listening_dimensions("Tears In Ibiza", 1, 165, 165, 165)
        self.assertEqual(tears["resonance"], 1.0)
        self.assertEqual(tears["tension"], 0.0)

    def test_novelty_drops_on_repeat_artist(self):
        first = listening_dimensions("Hi Ren", 1, 165, 165, 165)
        second = listening_dimensions("Power", 6, 165, 165, 165)
        self.assertEqual(first["novelty"], 1.0)
        self.assertEqual(second["novelty"], 0.2)

    def test_weights_are_hers(self):
        mood = listening_dimensions("Heart of Courage", 1, 165, 165, 165)
        self.assertEqual(mood["weights"]["novelty"], 0.30)
        self.assertEqual(mood["weights"]["tension"], 0.25)
        self.assertEqual(mood["weights"]["coherence"], 0.25)
        self.assertEqual(mood["weights"]["resonance"], 0.20)


if __name__ == "__main__":
    unittest.main()
