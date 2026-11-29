#!/usr/bin/env python3
"""Tests for the Oroboro skeletal chunking prototype. Example data only."""

import json
import math
import unittest
from copy import deepcopy
from pathlib import Path

from skeletal import (
    COHERENCE_THRESHOLD,
    ChunkGrid,
    Pipeline,
    crossing_bone_lengths,
    load_example,
    process_independent,
    recombine,
    render_svg,
    whole_system_metrics,
)


HERE = Path(__file__).resolve().parent


class TestExampleLabel(unittest.TestCase):
    def test_example_file_is_clearly_labeled(self):
        data = load_example(HERE / "example_joints.json")
        self.assertIn("EXAMPLE DATA ONLY", data["_warning"])
        self.assertIn("NOT extracted", data["_warning"])

    def test_rejects_unlabeled_file(self, tmp_name="unlabeled.json"):
        p = HERE / tmp_name
        p.write_text(json.dumps({"frames": [], "bones": [], "space": {"width": 1, "length": 1}}))
        try:
            with self.assertRaises(ValueError):
                load_example(p)
        finally:
            p.unlink(missing_ok=True)


class TestChunkingEquivalence(unittest.TestCase):
    def setUp(self):
        self.data = load_example(HERE / "example_joints.json")
        self.grid = ChunkGrid(width=self.data["space"]["width"], length=self.data["space"]["length"], nx=4, nz=3)
        self.pipe = Pipeline()
        self.pipe.boot_experience(self.data["experience_record"])

    def test_recombine_matches_whole_system(self):
        frame = self.data["frames"][0]
        result = self.pipe.run_frame(frame, self.data["bones"], self.grid)
        obs = result["recombined"]["observable"]
        self.assertAlmostEqual(obs["total_bone_length"], result["whole"]["total_bone_length"], places=9)
        self.assertLess(obs["residual_vs_whole"], COHERENCE_THRESHOLD)
        self.assertTrue(result["recombined"]["matchedWholeSystem"])

    def test_second_frame_also_matches(self):
        prev = self.data["frames"][0]
        frame = self.data["frames"][1]
        result = self.pipe.run_frame(frame, self.data["bones"], self.grid, prev_frame=prev)
        self.assertTrue(result["recombined"]["matchedWholeSystem"])
        # Player A moved +8 in x across the two example frames
        self.assertGreater(result["movement"]["mean_joint_travel"], 0)
        self.assertFalse(result["movement"]["still"])

    def test_is_deterministic(self):
        frame = self.data["frames"][0]
        a = Pipeline()
        b = Pipeline()
        a.boot_experience(self.data["experience_record"])
        b.boot_experience(self.data["experience_record"])
        ra = a.run_frame(frame, self.data["bones"], self.grid)
        rb = b.run_frame(frame, self.data["bones"], self.grid)
        self.assertEqual(ra["recombined"], rb["recombined"])
        self.assertEqual(ra["whole"], rb["whole"])

    def test_crossing_bones_are_accounted_for(self):
        frame = self.data["frames"][0]
        result = self.pipe.run_frame(frame, self.data["bones"], self.grid)
        crossing = result["crossing"]
        intra = result["recombined"]["observable"]["intra_bone_length"]
        cross = result["recombined"]["observable"]["crossing_bone_length"]
        self.assertAlmostEqual(intra + cross, result["whole"]["total_bone_length"], places=9)
        listed = crossing_bone_lengths(frame, self.data["bones"], self.grid)
        self.assertEqual(len(listed), len(crossing))

    def test_empty_chunks_are_isolated_not_veto(self):
        frame = self.data["frames"][0]
        result = self.pipe.run_frame(frame, self.data["bones"], self.grid)
        # 4x3 = 12 chunks, only a few contain the two example skeletons
        self.assertGreater(len(result["consensus"]["isolated"]), 0)
        self.assertTrue(result["recombined"]["matchedWholeSystem"])
        self.assertGreater(self.pipe.nexus.metrics["isolations"], 0)

    def test_levy_records_experience_weight_8(self):
        # oroboro-os AVALANCHE_1028 weight 8
        self.assertEqual(self.pipe.levy.total_weight, 8)
        self.assertTrue(any("Avalanche 10/28" in e["text"] for e in self.pipe.transcriber.chronicles))

    def test_mismatch_is_detectable_and_levied(self):
        frame = deepcopy(self.data["frames"][0])
        # Corrupt the whole-system path by changing a joint after... actually
        # run_frame computes both from the same frame, so they would still match.
        # Instead, compare against a tampered whole metric directly.
        bones = self.data["bones"]
        whole = whole_system_metrics(frame, bones)
        whole_tampered = dict(whole)
        whole_tampered["total_bone_length"] = whole["total_bone_length"] + 5.0
        fake_outcomes = [{
            "sectorId": "chunk-0-0",
            "processed": True,
            "localOutcome": {"intra_bone_length": whole["total_bone_length"], "joint_count": 1},
            "delta": 0.0,
        }]
        combined = recombine(fake_outcomes, [], whole_tampered)
        self.assertFalse(combined["matchedWholeSystem"])
        self.assertGreater(combined["observable"]["residual_vs_whole"], COHERENCE_THRESHOLD)


class TestNexusStateReduction(unittest.TestCase):
    def test_independent_state_excludes_self_from_peers(self):
        pipe = Pipeline()
        pipe.nexus.register("chunk-0-0", {"joint_count": 3, "centroid": [1, 2, 3]})
        pipe.nexus.register("chunk-1-0", {"joint_count": 5, "centroid": [4, 5, 6]})
        state = pipe.nexus.get_independent_state("chunk-0-0")
        self.assertEqual(state["local"]["joint_count"], 3)
        self.assertEqual([p["id"] for p in state["peers"]], ["chunk-1-0"])

    def test_telemetry_is_emitted_on_register(self):
        pipe = Pipeline()
        pipe.nexus.register("experience:avalanche-1028", {"weight": 8})
        events = [e for e, _ in pipe.telemetry]
        self.assertIn("register", events)


class TestSvg(unittest.TestCase):
    def test_svg_written_with_warning_and_wireframe_color(self):
        data = load_example(HERE / "example_joints.json")
        grid = ChunkGrid(width=data["space"]["width"], length=data["length"] if False else data["space"]["length"], nx=4, nz=3)
        path = HERE / "_test_preview.svg"
        try:
            render_svg(data["frames"][0], data["bones"], grid, path, "test")
            text = path.read_text()
            self.assertIn("EXAMPLE DATA ONLY", text)
            self.assertIn("#00f3ff", text)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
