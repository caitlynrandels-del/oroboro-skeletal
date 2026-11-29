#!/usr/bin/env python3
"""Synthetic tests for motion/audio rhythm overlay. No YouTube video required."""

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tempo_mood import write_click_track
from overlay_rhythms import (
    detect_cuts,
    mask_and_smooth,
    motion_from_video,
    resample,
    windowed_matches,
)


HERE = Path(__file__).resolve().parent
TESTDATA = HERE / "testdata"


def write_pulsed_video(path: Path, bpm: float, duration_s: float = 8.0, fps: int = 15,
                       width: int = 320, height: int = 180, cut_at_s=None):
    """Gray frames with a 2D pulse at `bpm` pulses/min, optional hard cut."""
    n = int(round(duration_s * fps))
    period = 60.0 / bpm
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cut_frame = None if cut_at_s is None else int(round(cut_at_s * fps))
    for i in range(n):
        t = i / fps
        # brief flash each beat
        phase = (t % period) / period
        flash = 90 if phase < 0.15 else 20
        frame = np.full((height, width), flash, dtype=np.uint8)
        if cut_frame is not None and i >= cut_frame:
            # different base level after the cut, still flashing
            frame[:] = 50 if phase >= 0.15 else 110
            # first post-cut frame jumps even if flash happens to match
            if i == cut_frame:
                frame[:] = 255
        proc.stdin.write(frame.tobytes())
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode())
    return path


def mux(video: Path, wav: Path, out: Path):
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav),
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


class TestMotionGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TESTDATA.mkdir(exist_ok=True)
        cls.vid = TESTDATA / "pulse_120.mp4"
        write_pulsed_video(cls.vid, 120.0, duration_s=8.0, cut_at_s=None)
        cls.motion = motion_from_video(cls.vid)

    def test_recombine_matches_whole_frame_energy(self):
        self.assertTrue(self.motion["matched_whole"])
        self.assertLess(self.motion["recombine_max_residual"], 1e-9)

    def test_motion_has_a_pulse(self):
        e = self.motion["energy"]
        self.assertGreater(e.max(), e.mean())
        self.assertGreater(e.std(), 1.0)


class TestCutsAndMatch(unittest.TestCase):
    def test_cut_is_detected_and_not_left_as_a_beat_spike(self):
        vid = TESTDATA / "pulse_120_cut.mp4"
        write_pulsed_video(vid, 120.0, duration_s=8.0, cut_at_s=4.0)
        motion = motion_from_video(vid)
        mask, times = detect_cuts(motion["energy"], motion["fps"])
        self.assertGreaterEqual(len(times), 1)
        # a cut near 4s should be among them
        self.assertTrue(any(abs(t - 4.0) < 0.25 for t in times))
        masked = mask_and_smooth(motion["energy"], mask, motion["fps"])
        cut_idx = int(round(4.0 * motion["fps"])) - 1
        cut_idx = min(max(cut_idx, 0), len(motion["energy"]) - 1)
        # the raw cut spike should be reduced in the masked series
        self.assertLess(masked[cut_idx], motion["energy"][cut_idx] * 0.8 + 1e-6)

    def test_synced_pulse_and_click_produce_a_match(self):
        wav = TESTDATA / "click_120_overlay.wav"
        vid = TESTDATA / "pulse_120_sync.mp4"
        muxed = TESTDATA / "pulse_120_muxed.mp4"
        write_click_track(wav, 120.0, duration_s=8.0)
        write_pulsed_video(vid, 120.0, duration_s=8.0)
        mux(vid, wav, muxed)
        motion = motion_from_video(muxed)
        mask, _ = detect_cuts(motion["energy"], motion["fps"])
        env_m = mask_and_smooth(motion["energy"], mask, motion["fps"])
        from overlay_rhythms import audio_envelope, extract_audio_wav
        wav2 = TESTDATA / "muxed_audio.wav"
        extract_audio_wav(muxed, wav2)
        audio = audio_envelope(wav2)
        env_a = resample(audio["t"], audio["env"], motion["t"])
        rows = windowed_matches(motion["t"], env_m, env_a, motion["fps"])
        usable = [r for r in rows if r["usable"]]
        self.assertGreater(len(usable), 0)
        best = max(usable, key=lambda r: r["corr"] or -1)
        self.assertGreater(best["corr"], 0.35)
        # at least one window should beat the shuffled baseline
        self.assertTrue(any(r["match"] for r in usable), msg=f"no match; best={best}")


if __name__ == "__main__":
    unittest.main()
