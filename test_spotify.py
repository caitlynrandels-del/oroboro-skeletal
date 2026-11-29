#!/usr/bin/env python3
"""Tests for the Spotify bilingual conversion and listening/skeletal alignment."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_spotify import DEFAULT_AUDIO, DEFAULT_RAW, HERE, build


class TestSpotifyConversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = build(DEFAULT_RAW, DEFAULT_AUDIO, HERE / "example_joints.json")

    def test_header_vs_line_count_is_preserved(self):
        self.assertEqual(self.doc["counts"]["stated_in_header"], 64)
        self.assertEqual(self.doc["counts"]["timestamped_play_lines"], 73)
        self.assertTrue(self.doc["counts"]["discrepancy_unresolved"])
        self.assertEqual(self.doc["counts"]["unique_titles"], 73)

    def test_ren_is_six_not_guessed(self):
        ren = next(r for r in self.doc["artist_repeats"] if r["artist"] == "Ren")
        self.assertEqual(ren["count"], 6)

    def test_stirling_play_lands_in_2045_chunk(self):
        self.assertEqual(len(self.doc["lindsey_stirling_plays"]), 1)
        play = self.doc["lindsey_stirling_plays"][0]
        self.assertEqual(play["timestamp_pdt"], "2026-10-28 20:57:57")
        self.assertEqual(play["title"], "Untamed")
        self.assertEqual(play["artist"], "Lindsey Stirling")
        self.assertEqual(play["time_chunk"], "20:45-21:00")
        chunk = next(c for c in self.doc["time_chunks"] if c["id"] == "20:45-21:00")
        self.assertEqual(chunk["play_count"], 10)
        self.assertEqual(len(chunk["lindsey_stirling_plays"]), 1)

    def test_untamed_is_not_tagged_violin_from_artist(self):
        play = next(p for p in self.doc["plays"] if p["title"] == "Untamed")
        self.assertEqual(play["listening_mood"]["keyword_hits"]["title_cues"], [])

    def test_title_cues_from_titles_only(self):
        cues = {(p["title"], tuple(p["cues"])) for p in self.doc["title_cue_plays"]}
        self.assertIn(("I Wanna Be Yours (Violin)", ("violin",)), cues)
        self.assertIn(("Avatar: Main Theme", ("main theme",)), cues)
        cello = next(p for p in self.doc["title_cue_plays"] if "Cello" in p["title"])
        self.assertIn("cello", cello["cues"])
        self.assertIn("arr.", cello["cues"])

    def test_all_tempos_unmeasured_without_audio(self):
        self.assertTrue(all(p["tempo"]["source"] == "unmeasured" for p in self.doc["plays"]))
        self.assertTrue(all(p["tempo"]["bpm"] is None for p in self.doc["plays"]))
        self.assertTrue(all(p["audio_mood"]["source"] == "unmeasured" for p in self.doc["plays"]))

    def test_listening_mood_is_derived(self):
        self.assertTrue(all(p["listening_mood"]["source"] == "derived" for p in self.doc["plays"]))
        fire = next(p for p in self.doc["plays"] if p["title"] == "Fire")
        self.assertEqual(fire["listening_mood"]["tension"], 1.0)
        ocean = next(p for p in self.doc["plays"] if p["title"].startswith("Ocean"))
        self.assertEqual(ocean["listening_mood"]["resonance"], 1.0)

    def test_chunk_recombine_matches_whole(self):
        rec = self.doc["listening_chunk_recombine"]
        self.assertEqual(rec["whole_play_count"], 73)
        self.assertEqual(rec["recombined_play_count"], 73)
        self.assertEqual(rec["residual"], 0)
        self.assertTrue(rec["matchedWholeSystem"])
        self.assertEqual(len(self.doc["time_chunks"]), 16)  # 18:00-22:00 / 15 min

    def test_motion_stays_unmeasured(self):
        for ch in self.doc["time_chunks"]:
            self.assertEqual(ch["motion"]["source"], "unmeasured")
            self.assertIsNone(ch["motion"]["mean_joint_travel"])

    def test_bilingual_flag_and_epic_table_not_applied(self):
        self.assertFalse(self.doc["conversion_notes"]["bilingual_found_in_her_files"])
        text = " ".join(self.doc["conversion_notes"]["not_computed"]).lower()
        self.assertIn("midi", text)
        self.assertIn("energy", text)

    def test_oroboro_experience_weight_included(self):
        # 8 (Avalanche record) + 1 (list) + 73 plays + 1 Stirling note
        self.assertEqual(self.doc["oroboro"]["experience_weight_applied"], 8)
        self.assertEqual(self.doc["oroboro"]["levy_total"], 8 + 1 + 73 + 1)


if __name__ == "__main__":
    unittest.main()
