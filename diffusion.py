#!/usr/bin/env python3
"""
Field diffusion from Caitlyn Randels' SignalField, extended to 3-D.

Her repos do not define a process named "3-D diffusion."
What she does have is 2-D molecular-field diffusion:

  SimulationEngine---Template---Stateful-Particle-Engine/
    Gene Expression Particle Engine, SignalField.diffuse() (lines 21-30):

      avg = (roll +1 + roll -1 on each axis) / 4
      new = field * (1 - decay - diff) + avg * diff

    with diff_a = 0.15, decay_a = 0.02 (activator),
         diff_r = 0.25, decay_r = 0.015 (repressor).

  The DNA_mRNA example uses a similar 4-neighbor mean, times 0.95,
  and leaves the border unchanged.

The Oroboro-Wildfire-3D-Spatial README says it is a 3-D visualization of
spread as predator/prey ecology, "rather than literal fire physics."
Shader hits on "diffuseColor" in that HTML file are lighting, not this.

This module:
  - Reproduces her 2-D periodic step exactly (for tests and citation).
  - Extends the same mixing rule to 1-D and 3-D: new = (1-decay-D)*u + D*mean(neighbors).
    In 3-D the neighbors are the 6 axis-adjacent cells (x, y, and time).
  - Uses edge-clamp (Neumann-style) by default, not np.roll wrap, so the
    left of a video frame is not glued to the right, and t=0 is not glued
    to the last frame. Periodic mode is available to match her 2-D code.

Stability of one explicit step: require D >= 0, decay >= 0, and
D + decay <= 1, so the self-weight (1-decay-D) is non-negative.
"""

from __future__ import annotations

import numpy as np

# Activator coefficients from her SignalField.__init__
DIFF_A = 0.15
DECAY_A = 0.02
DIFF_R = 0.25
DECAY_R = 0.015


def her_2d_periodic_step(field: np.ndarray, diff: float = DIFF_A, decay: float = DECAY_A) -> np.ndarray:
    """Exact stencil of Gene Expression Particle Engine SignalField.diffuse()."""
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError("her_2d_periodic_step expects a 2-D field")
    avg = (
        np.roll(field, 1, 0) + np.roll(field, -1, 0)
        + np.roll(field, 1, 1) + np.roll(field, -1, 1)
    ) / 4.0
    return field * (1 - decay - diff) + avg * diff


def neighbor_mean(field: np.ndarray, periodic: bool = False) -> np.ndarray:
    """Mean of the 2*ndim axis-adjacent neighbors."""
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 0:
        return field.copy()
    acc = np.zeros_like(field)
    ndim = field.ndim
    for ax in range(ndim):
        if periodic:
            acc += np.roll(field, 1, ax) + np.roll(field, -1, ax)
        else:
            pad = [(0, 0)] * ndim
            pad[ax] = (1, 1)
            padded = np.pad(field, pad, mode="edge")
            sl_lo = [slice(None)] * ndim
            sl_hi = [slice(None)] * ndim
            sl_lo[ax] = slice(0, field.shape[ax])
            sl_hi[ax] = slice(2, field.shape[ax] + 2)
            acc += padded[tuple(sl_lo)] + padded[tuple(sl_hi)]
    return acc / (2 * ndim)


def diffuse_step(field: np.ndarray, diff: float = DIFF_A, decay: float = DECAY_A, periodic: bool = False) -> np.ndarray:
    if diff < 0 or decay < 0:
        raise ValueError("diff and decay must be >= 0")
    if diff + decay > 1 + 1e-15:
        raise ValueError(f"unstable explicit step: diff+decay={diff+decay} > 1")
    field = np.asarray(field, dtype=np.float64)
    avg = neighbor_mean(field, periodic=periodic)
    return field * (1 - decay - diff) + avg * diff


def diffuse(
    field: np.ndarray,
    steps: int = 12,
    diff: float = DIFF_A,
    decay: float = DECAY_A,
    periodic: bool = False,
) -> np.ndarray:
    """Apply `steps` explicit diffusion steps. Default D=0.15, decay=0.02, 12 steps."""
    if steps < 0:
        raise ValueError("steps must be >= 0")
    u = np.asarray(field, dtype=np.float64).copy()
    for _ in range(steps):
        u = diffuse_step(u, diff=diff, decay=decay, periodic=periodic)
    return u


def tiles_to_volume(tile_energy: np.ndarray, grid: int = 4) -> np.ndarray:
    """(n_times, grid*grid) row-major tiles -> (grid, grid, n_times) volume (x, y, t)."""
    tile_energy = np.asarray(tile_energy, dtype=np.float64)
    n, ntiles = tile_energy.shape
    if ntiles != grid * grid:
        raise ValueError(f"expected {grid*grid} tiles, got {ntiles}")
    # motion_from_video stores tiles row-major: r changes slowly? see tile_slices:
    # for r in range(grid): for c in range(grid):  -> index = r*grid + c
    vol = tile_energy.reshape(n, grid, grid).transpose(1, 2, 0)
    return vol


def volume_spatial_mean(vol: np.ndarray) -> np.ndarray:
    """Mean over x,y -> (n_times,) rhythm after (or before) diffusion."""
    return np.asarray(vol, dtype=np.float64).mean(axis=(0, 1))
