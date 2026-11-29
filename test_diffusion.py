#!/usr/bin/env python3
"""Tests for her 2-D SignalField stencil and the 3-D extension."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diffusion import (
    DECAY_A,
    DIFF_A,
    diffuse,
    diffuse_step,
    her_2d_periodic_step,
    tiles_to_volume,
    volume_spatial_mean,
)


class TestHer2DStencil(unittest.TestCase):
    def test_matches_written_formula(self):
        rng = np.random.default_rng(0)
        field = rng.random((8, 8))
        got = her_2d_periodic_step(field, DIFF_A, DECAY_A)
        avg = (
            np.roll(field, 1, 0) + np.roll(field, -1, 0)
            + np.roll(field, 1, 1) + np.roll(field, -1, 1)
        ) / 4.0
        expected = field * (1 - DECAY_A - DIFF_A) + avg * DIFF_A
        np.testing.assert_allclose(got, expected)

    def test_periodic_zero_decay_conserves_mass(self):
        rng = np.random.default_rng(1)
        field = rng.random((6, 6))
        out = diffuse_step(field, diff=0.15, decay=0.0, periodic=True)
        self.assertAlmostEqual(field.sum(), out.sum(), places=10)

    def test_rejects_unstable_coefficient(self):
        with self.assertRaises(ValueError):
            diffuse_step(np.ones((3, 3)), diff=0.9, decay=0.2)


class Test3DExtension(unittest.TestCase):
    def test_point_source_spreads_to_neighbors(self):
        vol = np.zeros((5, 5, 7))
        vol[2, 2, 3] = 1.0
        out = diffuse(vol, steps=1, diff=0.15, decay=0.0, periodic=False)
        # Center keeps most of its mass; the 6 axis neighbors get a share.
        self.assertGreater(out[2, 2, 3], 0.7)
        for n in (
            out[3, 2, 3], out[1, 2, 3],
            out[2, 3, 3], out[2, 1, 3],
            out[2, 2, 4], out[2, 2, 2],
        ):
            self.assertGreater(n, 0.0)
        # A diagonal (not an axis neighbor) stays 0 after one step.
        self.assertEqual(out[3, 3, 3], 0.0)

    def test_more_steps_flatten_a_spike(self):
        vol = np.zeros((4, 4, 10))
        vol[0, 0, 0] = 1.0
        one = diffuse(vol, steps=1, diff=0.15, decay=0.0, periodic=False)
        many = diffuse(vol, steps=12, diff=0.15, decay=0.0, periodic=False)
        self.assertGreater(one.max(), many.max())
        self.assertGreater(many[1, 0, 0], 0.0)
        self.assertGreater(many[0, 0, 1], 0.0)

    def test_tiles_to_volume_roundtrip_mean(self):
        rng = np.random.default_rng(2)
        tiles = rng.random((20, 16))
        vol = tiles_to_volume(tiles, grid=4)
        self.assertEqual(vol.shape, (4, 4, 20))
        mean = volume_spatial_mean(vol)
        np.testing.assert_allclose(mean, tiles.mean(axis=1))


if __name__ == "__main__":
    unittest.main()
