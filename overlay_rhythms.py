#!/usr/bin/env python3
"""
Overlay ice-motion rhythm and soundtrack rhythm from the official
Devils vs Avalanche Oct 28, 2026 NHL highlights.

Personal analysis only. Does not redistribute the video.
Does not modify her GitHub repos.

The highlight package is an edited 10:32 clip. Its timeline is not
game wall-clock time and is not the Spotify PDT listening clock.
This script does not assign her Spotify songs to plays or goals.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

# Headless plots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tempo_mood import (
    DEFAULT_SR,
    bpm_from_onset,
    index_audio_dir,
    load_mono,
    measure_audio,
    onset_envelope,
)

VIDEO_DEFAULT = HERE / "input/video/devils_vs_avalanche_2026-10-28_highlights.mp4"
DESC_DEFAULT = HERE / "input/video/devils_vs_avalanche_2026-10-28_highlights.description"
WORK = HERE / "analysis_work"
AUDIO_DIR = HERE / "input/audio"

# Analysis geometry
ANALYSIS_FPS = 15
FRAME_WIDTH = 320
FRAME_HEIGHT = 180
GRID = 4
HOP_AUDIO = 512

# Windowed match
WIN_S = 10.0
HOP_S = 2.0
MAX_LAG_S = 0.50
N_NULL = 199
NULL_SEED = 42
BLOCK_S = 0.40
MIN_CORR = 0.35
ALPHA = 0.05


def probe(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size",
        "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
        "-of", "json", str(path),
    ]
    raw = subprocess.check_output(cmd)
    info = json.loads(raw)
    duration = float(info["format"]["duration"])
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next(s for s in info["streams"] if s["codec_type"] == "audio")
    return {
        "duration_s": duration,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "src_fps": video.get("r_frame_rate"),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "size": int(info["format"]["size"]),
    }


def extract_audio_wav(video: Path, wav: Path, sr: int = DEFAULT_SR) -> Path:
    wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(video),
        "-ac", "1", "-ar", str(sr), str(wav),
    ]
    subprocess.run(cmd, check=True)
    return wav


def parse_official_chapters(desc_path: Path):
    """Chapter marks from the official YouTube description, clip time only."""
    chapters = []
    if not desc_path.is_file():
        return chapters
    for line in desc_path.read_text().splitlines():
        line = line.strip()
        # e.g. "00:00 1st Period"
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        stamp, label = parts
        if stamp.count(":") == 1:
            mm, ss = stamp.split(":")
            if mm.isdigit() and ss.isdigit():
                chapters.append({"t_s": int(mm) * 60 + int(ss), "label": label, "source": "official YouTube description"})
    return chapters


def tile_slices(h: int, w: int, grid: int = GRID):
    """Pixel slices for a grid, last tile absorbs the remainder."""
    slices = []
    rh, rw = h // grid, w // grid
    for r in range(grid):
        r0 = r * rh
        r1 = h if r == grid - 1 else (r + 1) * rh
        for c in range(grid):
            c0 = c * rw
            c1 = w if c == grid - 1 else (c + 1) * rw
            slices.append((r0, r1, c0, c1))
    return slices


def motion_from_video(video: Path, fps: int = ANALYSIS_FPS, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT, grid: int = GRID):
    """Frame-differencing motion energy, plus a spatial chunk grid.

    Energy is mean absolute pixel difference on downscaled grayscale.
    Recombined tile energies (area-weighted) must match the whole-frame energy.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-an", "-vf", f"fps={fps},scale={width}:{height},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height
    slices = tile_slices(height, width, grid)
    n_tiles = len(slices)
    prev = None
    whole = []
    tiles = []
    pixel_counts = [(r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in slices]
    total_px = width * height
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, width).astype(np.int16)
            if prev is None:
                prev = frame
                continue
            diff = np.abs(frame - prev)
            e_whole = float(diff.mean())
            e_tiles = []
            for r0, r1, c0, c1 in slices:
                e_tiles.append(float(diff[r0:r1, c0:c1].mean()))
            whole.append(e_whole)
            tiles.append(e_tiles)
            prev = frame
    finally:
        stderr = b""
        try:
            proc.stdout.close()
            if proc.stderr:
                stderr = proc.stderr.read()
                proc.stderr.close()
        except Exception:
            pass
        ret = proc.wait()
        if ret != 0 and not whole:
            raise RuntimeError(f"ffmpeg frame extract failed ({ret}): {stderr.decode()[:500]}")

    whole = np.asarray(whole, dtype=np.float64)
    tiles = np.asarray(tiles, dtype=np.float64)  # (n, n_tiles)
    weights = np.asarray(pixel_counts, dtype=np.float64) / total_px
    recombined = tiles @ weights
    residual = np.max(np.abs(recombined - whole)) if whole.size else 0.0
    t = (np.arange(len(whole), dtype=np.float64) + 1) / fps  # diff at frame k vs k-1, time of frame k
    return {
        "t": t,
        "energy": whole,
        "tile_energy": tiles,
        "tile_weights": weights,
        "recombined": recombined,
        "recombine_max_residual": float(residual),
        "matched_whole": bool(residual < 1e-9),
        "fps": fps,
        "width": width,
        "height": height,
        "grid": grid,
        "n_frames_diff": int(len(whole)),
    }


def rolling_median(y: np.ndarray, win: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if win < 2 or len(y) == 0:
        return y.copy()
    pad = win // 2
    padded = np.pad(y, (pad, win - 1 - pad), mode="edge")
    return np.array([np.median(padded[i:i + win]) for i in range(len(y))], dtype=np.float64)


def detect_cuts(energy: np.ndarray, fps: float, k_mad: float = 5.0, pad_s: float = 2 / 15):
    """Brief spikes above a rolling median: editing cuts, not skating pulses.

    Periodic beats that stay near the same height are left alone. A hard
    cut has to stand out from the recent baseline and drop again quickly.
    """
    energy = np.asarray(energy, dtype=np.float64)
    if energy.size == 0:
        return np.zeros(0, dtype=bool), []
    win = max(5, int(round(fps * 1.5)))
    local = rolling_median(energy, win)
    resid = energy - local
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    if mad < 1e-6:
        mad = float(np.std(resid) + 1e-6)
    thresh = max(k_mad * mad, 8.0)
    peaks = np.zeros(len(energy), dtype=bool)
    for i in range(len(energy)):
        lo = max(0, i - 1)
        hi = min(len(energy), i + 2)
        if resid[i] < thresh:
            continue
        if energy[i] < energy[lo:hi].max():
            continue
        nxt = energy[i + 1] if i + 1 < len(energy) else 0.0
        if nxt > 0.7 * energy[i] and resid[i] < 2 * thresh:
            continue
        peaks[i] = True
    pad = max(1, int(round(pad_s * fps)))
    mask = np.zeros_like(peaks)
    cut_times = []
    for i, flag in enumerate(peaks):
        if flag:
            mask[max(0, i - pad):i + pad + 1] = True
            cut_times.append(float((i + 1) / fps))
    return mask, cut_times



def mask_and_smooth(energy: np.ndarray, cut_mask: np.ndarray, fps: float, smooth_s: float = 0.20):
    """Linear-interpolate through cut frames, then a short moving average."""
    y = energy.astype(np.float64).copy()
    idx = np.arange(len(y))
    keep = ~cut_mask
    if keep.sum() >= 2 and cut_mask.any():
        y[cut_mask] = np.interp(idx[cut_mask], idx[keep], y[keep])
    elif cut_mask.any():
        y[cut_mask] = med = float(np.median(y[keep])) if keep.any() else 0.0
    win = max(1, int(round(smooth_s * fps)))
    if win > 1:
        kernel = np.ones(win, dtype=np.float64) / win
        y = np.convolve(y, kernel, mode="same")
    return y


def resample(t_src, y_src, t_dst):
    y_src = np.asarray(y_src, dtype=np.float64)
    if t_src.size == 0:
        return np.zeros_like(t_dst)
    return np.interp(t_dst, t_src, y_src, left=y_src[0], right=y_src[-1])


def zscore(y):
    y = np.asarray(y, dtype=np.float64)
    mu = y.mean()
    sd = y.std()
    if sd < 1e-12:
        return y * 0.0, False
    return (y - mu) / sd, True


def xcorr_at_lags(a, b, max_lag):
    """Normalized cross-correlation of two already z-scored equal-length series."""
    n = len(a)
    best = -np.inf
    best_lag = 0
    denom = n
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            seg_a, seg_b = a[-lag:], b[:n + lag]
        elif lag > 0:
            seg_a, seg_b = a[:n - lag], b[lag:]
        else:
            seg_a, seg_b = a, b
        if len(seg_a) < 8:
            continue
        # both z-scored on the full window; this is close to Pearson on the overlap
        c = float(np.dot(seg_a, seg_b) / len(seg_a))
        if c > best:
            best = c
            best_lag = lag
    return float(best if np.isfinite(best) else 0.0), int(best_lag)


def block_shuffle(y, block, rng):
    n = len(y)
    if block < 2 or block >= n:
        out = y.copy()
        rng.shuffle(out)
        return out
    blocks = [y[i:i + block] for i in range(0, n, block)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])[:n]


def windowed_matches(t, motion, audio, fps, rng_seed=NULL_SEED, win_s=None, hop_s=None, max_lag_s=None):
    dt = t[1] - t[0] if len(t) > 1 else 1.0 / fps
    win_s = WIN_S if win_s is None else win_s
    hop_s = HOP_S if hop_s is None else hop_s
    max_lag_s = MAX_LAG_S if max_lag_s is None else max_lag_s
    if len(t) > 1:
        dur = float(t[-1] - t[0])
        if dur < win_s * 1.5:
            win_s = max(3.0, dur * 0.5)
            hop_s = max(0.5, win_s / 5.0)
    win = int(round(win_s / dt))
    hop = int(round(hop_s / dt))
    max_lag = int(round(max_lag_s / dt))
    block = max(2, int(round(BLOCK_S / dt)))
    rng = np.random.default_rng(rng_seed)
    rows = []
    i = 0
    while i + win <= len(t):
        sl = slice(i, i + win)
        a, ok_a = zscore(motion[sl])
        b, ok_b = zscore(audio[sl])
        t0, t1 = float(t[i]), float(t[i + win - 1])
        row = {
            "t_start_s": t0,
            "t_end_s": t1,
            "mid_s": 0.5 * (t0 + t1),
            "usable": bool(ok_a and ok_b),
            "corr": None,
            "lag_s": None,
            "null_p95": None,
            "null_mean": None,
            "p_value": None,
            "match": False,
            "motion_ppm": None,
            "audio_bpm": None,
            "motion_energy_std": float(np.std(motion[sl])),
            "audio_energy_std": float(np.std(audio[sl])),
        }
        if ok_a and ok_b:
            corr, lag = xcorr_at_lags(a, b, max_lag)
            row["corr"] = corr
            row["lag_s"] = lag * dt
            null_scores = []
            for _ in range(N_NULL):
                sh = block_shuffle(motion[sl], block, rng)
                zs, ok = zscore(sh)
                if not ok:
                    null_scores.append(0.0)
                    continue
                nc, _ = xcorr_at_lags(zs, b, max_lag)
                null_scores.append(nc)
            null_scores = np.asarray(null_scores, dtype=np.float64)
            row["null_p95"] = float(np.quantile(null_scores, 0.95))
            row["null_mean"] = float(null_scores.mean())
            row["p_value"] = float((1 + np.sum(null_scores >= corr)) / (1 + N_NULL))
            row["match"] = bool(corr >= MIN_CORR and row["p_value"] <= ALPHA)
            # local tempos on the same window
            def local_tempo(series):
                env = series - series.min()
                peak = env.max()
                if peak > 0:
                    env = env / peak
                # treat the window samples as an onset envelope at 1/dt Hz
                # reuse bpm_from_onset by pretending sr/hop = 1/dt
                fake_sr = 1000
                fake_hop = int(round(fake_sr * dt))
                if fake_hop < 1:
                    return None
                bpm, conf = bpm_from_onset(env, fake_sr, hop=fake_hop)
                return None if bpm is None else {"value": round(float(bpm), 2), "confidence": round(float(conf), 4)}
            mt = local_tempo(motion[sl])
            at = local_tempo(audio[sl])
            row["motion_ppm"] = mt
            row["audio_bpm"] = at
        rows.append(row)
        i += hop
    return rows


def merge_match_spans(rows):
    spans = []
    for r in rows:
        if not r.get("match"):
            continue
        if spans and r["t_start_s"] <= spans[-1]["t_end_s"] + HOP_S * 0.51:
            spans[-1]["t_end_s"] = max(spans[-1]["t_end_s"], r["t_end_s"])
            spans[-1]["windows"].append(r)
            if r["corr"] > spans[-1]["peak_corr"]:
                spans[-1]["peak_corr"] = r["corr"]
                spans[-1]["peak"] = r
        else:
            spans.append({
                "t_start_s": r["t_start_s"],
                "t_end_s": r["t_end_s"],
                "peak_corr": r["corr"],
                "peak": r,
                "windows": [r],
            })
    return spans


def fmt_tc(t):
    t = max(0.0, float(t))
    m = int(t // 60)
    s = t - 60 * m
    return f"{m}:{s:05.2f}"


def audio_envelope(wav: Path):
    samples = load_mono(wav, sr=DEFAULT_SR)
    env = onset_envelope(samples, DEFAULT_SR, hop=HOP_AUDIO)
    fps = DEFAULT_SR / HOP_AUDIO
    t = np.arange(len(env), dtype=np.float64) / fps
    bpm, conf = bpm_from_onset(env, DEFAULT_SR, hop=HOP_AUDIO)
    return {
        "t": t,
        "env": env,
        "tempo": {
            "bpm": None if bpm is None else round(float(bpm), 3),
            "confidence": None if bpm is None else round(float(conf), 4),
            "source": "unmeasured" if bpm is None else "measured",
            "method": "spectral-flux onsets, inter-onset intervals, autocorrelation tie-break",
            "audio_path": str(wav),
            "note": "Measured from the highlight package soundtrack (music, crowd, and commentary mixed together), not from a Spotify file.",
        },
        "duration_s": len(samples) / DEFAULT_SR,
        "n_samples": int(len(samples)),
    }


def plot_overlay(t, motion, audio, cut_t, chapters, spans, out: Path, title):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]})
    ax, ax2 = axes
    m, _ = zscore(motion)
    a, _ = zscore(audio)
    ax.plot(t, m, color="#1f77b4", lw=1.0, label="Ice / on-screen motion energy (cuts removed, z-scored)")
    ax.plot(t, a, color="#d62728", lw=1.0, alpha=0.85, label="Highlight soundtrack onset envelope (z-scored)")
    for x in cut_t:
        ax.axvline(x, color="#999999", lw=0.4, alpha=0.5)
    for ch in chapters:
        ax.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
        ax.text(ch["t_s"] + 0.5, ax.get_ylim()[1] if False else 0, ch["label"], rotation=90,
                va="bottom", ha="left", fontsize=8, color="#2ca02c")
    for sp in spans:
        ax.axvspan(sp["t_start_s"], sp["t_end_s"], color="#ffcc00", alpha=0.28, zorder=0)
    ax.set_ylabel("z-scored energy")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)
    # legend extras
    extra = [
        Patch(facecolor="#ffcc00", alpha=0.28, label="Windows where motion and audio rhythms match above the shuffled baseline"),
        plt.Line2D([0], [0], color="#999999", lw=0.8, label="Detected scene cuts (editing, excluded from rhythm)"),
        plt.Line2D([0], [0], color="#2ca02c", lw=1, ls="--", label="Official highlight chapter marks (clip time, not live game clock)"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + extra, labels + [e.get_label() for e in extra], loc="upper right", fontsize=7.5, framealpha=0.92)

    # correlation trace
    # filled later by caller if needed — ax2 used for raw energy
    ax2.plot(t, motion, color="#1f77b4", lw=0.8, label="Motion energy (cut-masked)")
    ax2.set_xlabel("Highlight time (mm:ss of the edited clip, not game clock)")
    ax2.set_ylabel("mean |Δpixel|")
    # pretty time ticks
    tmax = t[-1] if len(t) else 0
    ticks = np.arange(0, tmax + 1, 30)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([fmt_tc(x).rsplit(".", 1)[0] if x % 60 == 0 or True else fmt_tc(x) for x in ticks], fontsize=8)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_correlation(rows, spans, chapters, out: Path):
    fig, ax = plt.subplots(figsize=(14, 4.2))
    mids = [r["mid_s"] for r in rows if r["corr"] is not None]
    corrs = [r["corr"] for r in rows if r["corr"] is not None]
    p95 = [r["null_p95"] for r in rows if r["corr"] is not None]
    match_x = [r["mid_s"] for r in rows if r.get("match")]
    match_y = [r["corr"] for r in rows if r.get("match")]
    ax.plot(mids, corrs, color="#6a3d9a", lw=1.2, label=f"Max windowed cross-corr (lag ±{MAX_LAG_S:.2f}s)")
    ax.plot(mids, p95, color="#888888", lw=1.0, ls="--", label="95th percentile of block-shuffled null (same window)")
    ax.axhline(MIN_CORR, color="#cc6600", lw=0.8, ls=":", label=f"Minimum corr to count as a match ({MIN_CORR})")
    if match_x:
        ax.scatter(match_x, match_y, color="#ffcc00", edgecolor="#333333", s=28, zorder=5, label="Counted match (corr ≥ min and p ≤ 0.05)")
    for ch in chapters:
        ax.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
    for sp in spans:
        ax.axvspan(sp["t_start_s"], sp["t_end_s"], color="#ffcc00", alpha=0.2, zorder=0)
    ax.set_ylim(-0.3, 1.05)
    ax.set_xlabel("Highlight time (edited clip)")
    ax.set_ylabel("correlation")
    ax.set_title("Where on-screen motion rhythm tracks the soundtrack — vs a shuffled baseline")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    tmax = mids[-1] if mids else 0
    ticks = np.arange(0, tmax + 1, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x//60)}:{int(x%60):02d}" for x in ticks], fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_spotify_note(spotify_json: Path, chapters, clip_duration, out: Path):
    """Two clocks on one figure, not joined. No song-to-play claims."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.2))
    ax1, ax2 = axes
    # Clip chapters
    ax1.set_title("Highlight package clock (edited 10:32 clip) — official chapter marks only")
    ax1.set_xlim(0, clip_duration)
    ax1.set_ylim(0, 1)
    colors = ["#a6cee3", "#b2df8a", "#fdbf6f"]
    ends = [chapters[i + 1]["t_s"] if i + 1 < len(chapters) else clip_duration for i in range(len(chapters))]
    for i, ch in enumerate(chapters):
        ax1.axvspan(ch["t_s"], ends[i], color=colors[i % len(colors)], alpha=0.5)
        ax1.text((ch["t_s"] + ends[i]) / 2, 0.5, ch["label"], ha="center", va="center", fontsize=11)
    ax1.set_xlabel("Clip time (seconds)")
    ax1.set_yticks([])
    ax1.set_ylabel("Official chapters")

    ax2.set_title("Spotify listening clock (PDT, 18:00–22:00) — not the same clock as the clip")
    if spotify_json.is_file():
        doc = json.loads(spotify_json.read_text())
        chunks = doc.get("time_chunks", [])
        xs = list(range(len(chunks)))
        counts = [c.get("play_count", 0) for c in chunks]
        ax2.bar(xs, counts, color="#1f77b4", alpha=0.85)
        ax2.set_xticks(xs[::2] if len(xs) > 8 else xs)
        ax2.set_xticklabels([chunks[i]["id"] for i in (xs[::2] if len(xs) > 8 else xs)], rotation=45, ha="right", fontsize=7)
        ax2.set_ylabel("Plays in 15-min chunk")
        # mark Stirling chunk if present
        for i, c in enumerate(chunks):
            if c.get("lindsey_stirling_plays"):
                ax2.bar([i], [c["play_count"]], color="#e31a1c", alpha=0.9, label="Chunk containing Untamed — Lindsey Stirling")
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "spotify_bilingual.json not found", ha="center")
    ax2.set_xlabel("PDT listening window (her list), not mapped onto clip time")
    fig.suptitle(
        "These two timelines are shown together only as a reminder that they do not share a clock.\n"
        "The highlight is a compressed edit. No Spotify song is assigned to a shift or a goal.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out



# Printed markings from the free violin preview image on
# lindseystirlingsheetmusic.com/untamed-sheet-music/ (not the paid PDF).
UNTAMED_SHEET = {
    "source": "free product-page preview image only; paid download was not purchased",
    "preview_image": "input/audio/untamed/untamed-preview.png",
    "title": "Untamed",
    "credited": "Lindsey Stirling",
    "time_signature": "12/8",
    "key_signature_visible": "two sharps in treble clef",
    "opening_tempo": {
        "printed": "dotted quarter = 129",
        "dotted_quarter_bpm": 129.0,
        "as_written": "quarter-note-with-dot = 129",
    },
    "later_tempo": {
        "bar": 17,
        "printed_word": "accellerando",  # spelling as printed on the preview, not corrected
        "printed": "dotted quarter = 145",
        "dotted_quarter_bpm": 145.0,
        "note": "Printed after a 2-bar rest at bar 17, with a forte marking and a punchier detached rhythm.",
    },
    "opening_dynamic": "mf",
    "rhythmic_character": {
        "opening_bars": "12/8, relatively sustained / lyrical: longer note values, some shorter pickup figures, then rests and a rising figure. Around bar 12 the writing gets busier (beamed compound-meter runs) still under the opening tempo.",
        "from_bar_17": "After the printed accellerando and 2-bar rest, forte, short detached/staccato figures with rests and repeated-note streams — a clearly different groove at the faster mark.",
    },
    "piano_preview_confirms": {
        "image": "input/audio/untamed/untamed-piano-accomp-preview.png",
        "note": "A second free preview (piano accompaniment) on the same product page, also not purchased as a PDF.",
        "time_signature": "12/8",
        "tempo": "dotted quarter = 129 on both violin and piano staves",
        "chord_labels_visible": ["Bm", "D", "E"],
        "piano_opening": "Long held tones and whole-bar values under a piano p, against the violin mf line.",
    },
}


def beat_template(t, bpm, bar_beats=4.0):
    """Click envelope at a dotted-quarter BPM in 12/8 (4 compound beats per bar)."""
    t = np.asarray(t, dtype=np.float64)
    if bpm <= 0 or t.size == 0:
        return np.zeros_like(t)
    period = 60.0 / bpm
    # narrow raised-cosine click at each beat; downbeat in each bar is stronger
    env = np.zeros_like(t)
    width = period * 0.08
    # start at t[0]
    n_beats = int(np.ceil((t[-1] - t[0]) / period)) + 3
    for i in range(n_beats):
        center = t[0] + i * period
        amp = 1.0 if (i % int(bar_beats) == 0) else 0.55
        env += amp * np.exp(-0.5 * ((t - center) / max(width, 1e-4)) ** 2)
    peak = env.max()
    return env / peak if peak > 0 else env


def autocorr_score_at_bpm(env, sr, hop, bpm):
    import math
    env = np.asarray(env, dtype=np.float64)
    if env.size < 8 or bpm <= 0:
        return None
    x = env - env.mean()
    corr = np.correlate(x, x, mode="full")
    corr = corr[len(corr) // 2:]
    if corr[0] <= 0:
        return None
    corr = corr / corr[0]
    fps = sr / hop
    lag = fps * 60.0 / bpm
    i0 = int(math.floor(lag))
    i1 = i0 + 1
    if i0 < 1 or i1 >= len(corr):
        return None
    frac = lag - i0
    return float((1 - frac) * corr[i0] + frac * corr[i1])


def measure_untamed_samples():
    from tempo_mood import load_mono, onset_envelope, measure_audio, DEFAULT_SR
    samples_meta = [
        {
            "role": "piano accompaniment sample",
            "path": HERE / "input/audio/untamed/untamed-piano-accompaniment-sample.m4a",
            "url": "https://soundcloud.com/lindsey-stirling-sheet-music/untamed-piano-accompaniment-sample",
            "title": "Untamed Piano Accompaniment Sample",
        },
        {
            "role": "karaoke sample",
            "path": HERE / "input/audio/untamed/untamed-karaoke-sample.m4a",
            "url": "https://soundcloud.com/lindsey-stirling-sheet-music/untamed-karaoke-sample",
            "title": "Untamed Karaoke Sample",
        },
    ]
    candidates = {
        "dotted_quarter_129": 129.0,
        "dotted_quarter_145": 145.0,
        "half_of_129": 64.5,
        "half_of_145": 72.5,
        "quarter_at_129": 193.5,
        "quarter_at_145": 217.5,
    }
    out = []
    envelopes = {}
    for item in samples_meta:
        rec = {
            "role": item["role"],
            "title": item["title"],
            "url": item["url"],
            "path": str(item["path"]),
            "label": "Free official arrangement sample from Lindsey Stirling Sheet Music (SoundCloud). Not the original commercial recording, and not the paid sheet-music download.",
        }
        if not item["path"].is_file():
            rec["error"] = "file missing"
            out.append(rec)
            continue
        measured = measure_audio(item["path"])
        rec["tempo"] = measured["tempo"]
        rec["audio_mood"] = measured["audio_mood"]
        samples = load_mono(item["path"])
        rec["duration_s"] = round(len(samples) / DEFAULT_SR, 3)
        env = onset_envelope(samples, DEFAULT_SR, hop=HOP_AUDIO)
        t = np.arange(len(env), dtype=np.float64) / (DEFAULT_SR / HOP_AUDIO)
        scores = {name: autocorr_score_at_bpm(env, DEFAULT_SR, HOP_AUDIO, bpm) for name, bpm in candidates.items()}
        rec["autocorr_at_printed_tempi"] = {k: (None if v is None else round(v, 4)) for k, v in scores.items()}
        best_name = max(scores, key=lambda k: scores[k] if scores[k] is not None else -9)
        rec["best_matching_printed_pulse"] = {
            "name": best_name,
            "bpm": candidates[best_name],
            "score": round(scores[best_name], 4) if scores[best_name] is not None else None,
        }
        rec["reading"] = (
            "Automatic BPM is kept as measured, but the printed marks are 129 and 145 "
            "dotted-quarter. Autocorrelation was also scored at those marks and their "
            "12/8 relatives (half-pulse, quarter-note pulse). This sample is a short "
            "arrangement excerpt, not evidence of which bar of the paid score it covers."
        )
        out.append(rec)
        envelopes[item["role"]] = {"t": t, "env": env, "duration_s": rec["duration_s"]}
    return out, envelopes


def plot_untamed(t, motion, env_129, env_145, spans_129, spans_145, chapters, cut_t, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.2), sharex=True)
    ax, ax2 = axes
    m, _ = zscore(motion)
    a129, _ = zscore(env_129)
    a145, _ = zscore(env_145)
    ax.plot(t, m, color="#1f77b4", lw=1.0, label="Ice / on-screen motion energy (z-scored)")
    ax.plot(t, a129, color="#e67e22", lw=0.9, alpha=0.85, label="12/8 beat grid at dotted quarter = 129 (printed opening)")
    ax.plot(t, a145, color="#8e44ad", lw=0.9, alpha=0.85, label="12/8 beat grid at dotted quarter = 145 (printed after accellerando)")
    for x in cut_t:
        ax.axvline(x, color="#999999", lw=0.4, alpha=0.4)
    for ch in chapters:
        ax.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
    for sp in spans_129:
        ax.axvspan(sp["t_start_s"], sp["t_end_s"], color="#e67e22", alpha=0.22, zorder=0)
    for sp in spans_145:
        ax.axvspan(sp["t_start_s"], sp["t_end_s"], color="#8e44ad", alpha=0.22, zorder=0)
    ax.set_ylabel("z-scored energy")
    ax.set_title("Ice motion vs Untamed printed meter (12/8 at 129 and 145) — clip time, not a claim the song was playing")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    # corr traces added by caller into ax2? We'll just show motion raw + grids note
    ax2.plot(t, motion, color="#1f77b4", lw=0.8)
    ax2.set_ylabel("mean |Δpixel|")
    ax2.set_xlabel("Highlight time (edited clip, not game clock and not 20:57:57 PDT)")
    tmax = t[-1] if len(t) else 0
    ticks = np.arange(0, tmax + 1, 30)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{int(x//60)}:{int(x%60):02d}" for x in ticks], fontsize=8)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_untamed_corr(rows_129, rows_145, chapters, out: Path):
    fig, ax = plt.subplots(figsize=(14, 4.4))
    def series(rows, color, label):
        mids = [r["mid_s"] for r in rows if r["corr"] is not None]
        corrs = [r["corr"] for r in rows if r["corr"] is not None]
        p95 = [r["null_p95"] for r in rows if r["corr"] is not None]
        ax.plot(mids, corrs, color=color, lw=1.2, label=label)
        ax.plot(mids, p95, color=color, lw=0.8, ls="--", alpha=0.6)
        mx = [r["mid_s"] for r in rows if r.get("match")]
        my = [r["corr"] for r in rows if r.get("match")]
        if mx:
            ax.scatter(mx, my, color=color, edgecolor="#222", s=26, zorder=5)
    series(rows_129, "#e67e22", "Motion vs 12/8 grid at 129")
    series(rows_145, "#8e44ad", "Motion vs 12/8 grid at 145")
    ax.axhline(MIN_CORR, color="#cc6600", lw=0.8, ls=":", label=f"Min corr ({MIN_CORR})")
    for ch in chapters:
        ax.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
    ax.set_ylim(-0.3, 1.05)
    ax.set_xlabel("Highlight time (edited clip)")
    ax.set_ylabel("correlation")
    ax.set_title("Does on-screen motion lock to Untamed's printed 12/8 pulses? (dashed = 95th percentile of shuffled null)")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    tmax = 0
    if rows_129:
        tmax = rows_129[-1]["mid_s"]
    ticks = np.arange(0, tmax + 1, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x//60)}:{int(x%60):02d}" for x in ticks], fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def analyze(video: Path, desc: Path, out_dir: Path, work: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    meta = probe(video)
    chapters = parse_official_chapters(desc)
    wav = work / "highlights_audio.wav"
    extract_audio_wav(video, wav)
    audio = audio_envelope(wav)
    motion = motion_from_video(video)
    cut_mask, cut_times = detect_cuts(motion["energy"], motion["fps"])
    env_m = mask_and_smooth(motion["energy"], cut_mask, motion["fps"])
    # common time grid: motion frame times
    t = motion["t"]
    env_a = resample(audio["t"], audio["env"], t)
    # whole-clip tempos on cut-masked motion
    m_peak = env_m.max() if env_m.size else 0
    m_norm = env_m / m_peak if m_peak > 0 else env_m
    fake_sr = 1000
    dt = 1.0 / motion["fps"]
    fake_hop = int(round(fake_sr * dt))
    motion_bpm, motion_conf = bpm_from_onset(m_norm, fake_sr, hop=fake_hop)

    rows = windowed_matches(t, env_m, env_a, motion["fps"])
    spans = merge_match_spans(rows)
    n_usable = sum(1 for r in rows if r["usable"])
    n_match = sum(1 for r in rows if r.get("match"))

    # local audio files directly in input/audio (not the Untamed sample subfolder)
    local_audio = []
    for pth in index_audio_dir(AUDIO_DIR):
        try:
            local_audio.append({"path": str(pth), "measure": measure_audio(pth)})
        except Exception as exc:
            local_audio.append({"path": str(pth), "error": str(exc)})

    # Untamed printed meter + free arrangement samples (not the paid PDF, not the original recording)
    untamed_samples, untamed_envs = measure_untamed_samples()
    env_129 = beat_template(t, 129.0, bar_beats=4.0)
    env_145 = beat_template(t, 145.0, bar_beats=4.0)
    rows_129 = windowed_matches(t, env_m, env_129, motion["fps"])
    rows_145 = windowed_matches(t, env_m, env_145, motion["fps"])
    spans_129 = merge_match_spans(rows_129)
    spans_145 = merge_match_spans(rows_145)

    # Slide the karaoke sample (if present) along the clip — rhythmic resemblance only.
    sample_slide = {"used": False}
    kar = untamed_envs.get("karaoke sample")
    if kar and kar["duration_s"] and kar["duration_s"] >= 6:
        env_k = resample(kar["t"], kar["env"], t[0] + kar["t"])
        # Compare 10s motion windows to a 10s slice from the densest part of the sample.
        k_on_grid = resample(kar["t"] + t[0], kar["env"], t)
        # Build a fixed 10s template from the sample's strongest-energy stretch.
        # Place the sample env on its own time, pick a 10s window.
        k_t, k_e = kar["t"], kar["env"]
        win = 10.0
        if k_t[-1] > win:
            hop_k = k_t[1] - k_t[0]
            w = int(round(win / hop_k))
            energy = np.convolve(np.abs(k_e), np.ones(w), mode="valid")
            start = int(np.argmax(energy))
            templ = k_e[start:start + w]
            templ_t = k_t[start:start + w] - k_t[start]
            templ_on_clip = np.interp((t - t[0]) % max(templ_t[-1], 1e-6), templ_t, templ)
            # Do NOT use a looping template as if the song repeated through the game.
            # Instead, windowed_matches against a one-shot 10s template is wrong if we tile.
            # We compare each 10s motion window to this fixed 10s excerpt (no looping).
            # To do that, tile only inside each analysis window by passing a repeated
            # template of the same length as t, which windowed_matches then windows:
            # that would imply looping. So instead, run a manual slide of the excerpt.
            dt = t[1] - t[0]
            w_m = int(round(win / dt))
            hop_m = int(round(HOP_S / dt))
            excerpt = resample(templ_t, templ, np.arange(w_m) * dt)
            slide_rows = []
            rng = np.random.default_rng(NULL_SEED)
            i = 0
            max_lag = int(round(MAX_LAG_S / dt))
            block = max(2, int(round(BLOCK_S / dt)))
            while i + w_m <= len(t):
                sl = env_m[i:i + w_m]
                a, ok_a = zscore(sl)
                b, ok_b = zscore(excerpt)
                rec = {"t_start_s": float(t[i]), "t_end_s": float(t[i + w_m - 1]),
                       "mid_s": float(0.5 * (t[i] + t[i + w_m - 1])),
                       "usable": bool(ok_a and ok_b), "match": False,
                       "corr": None, "p_value": None, "null_p95": None, "lag_s": None}
                if ok_a and ok_b:
                    corr, lag = xcorr_at_lags(a, b, max_lag)
                    rec["corr"] = corr
                    rec["lag_s"] = lag * dt
                    nulls = []
                    for _ in range(N_NULL):
                        sh = block_shuffle(sl, block, rng)
                        zs, ok = zscore(sh)
                        nc, _ = xcorr_at_lags(zs if ok else sh, b, max_lag)
                        nulls.append(nc if ok else 0.0)
                    nulls = np.asarray(nulls, dtype=np.float64)
                    rec["null_p95"] = float(np.quantile(nulls, 0.95))
                    rec["p_value"] = float((1 + np.sum(nulls >= corr)) / (1 + N_NULL))
                    rec["match"] = bool(corr >= MIN_CORR and rec["p_value"] <= ALPHA)
                slide_rows.append(rec)
                i += hop_m
            sample_slide = {
                "used": True,
                "template": "highest-energy 10s of the Untamed karaoke arrangement sample",
                "template_source": "arrangement sample, not the original recording",
                "windows_matching": sum(1 for r in slide_rows if r.get("match")),
                "windows_usable": sum(1 for r in slide_rows if r.get("usable")),
                "match_spans": [slim_span(sp) for sp in merge_match_spans(slide_rows)] if False else None,
                "_rows": slide_rows,
            }

    title = "Devils vs. Avalanche NHL Highlights (Oct 28, 2026) — motion vs soundtrack rhythm"
    p1 = plot_overlay(t, env_m, env_a, cut_times, chapters, spans,
                      out_dir / "overlay_motion_audio.png", title)
    p2 = plot_correlation(rows, spans, chapters, out_dir / "overlay_correlation.png")
    p3 = plot_spotify_note(out_dir / "spotify_bilingual.json", chapters, meta["duration_s"],
                           out_dir / "overlay_spotify_clocks.png")
    p4 = plot_untamed(t, env_m, env_129, env_145, spans_129, spans_145, chapters, cut_times,
                      out_dir / "overlay_untamed_motion.png")
    p5 = plot_untamed_corr(rows_129, rows_145, chapters, out_dir / "overlay_untamed_correlation.png")

    def slim_span(sp):
        peak = sp["peak"]
        return {
            "t_start_s": round(sp["t_start_s"], 3),
            "t_end_s": round(sp["t_end_s"], 3),
            "clip_time": f"{fmt_tc(sp['t_start_s'])}–{fmt_tc(sp['t_end_s'])}",
            "duration_s": round(sp["t_end_s"] - sp["t_start_s"], 3),
            "n_windows": len(sp["windows"]),
            "peak_corr": round(peak["corr"], 4),
            "peak_lag_s": round(peak["lag_s"], 4) if peak["lag_s"] is not None else None,
            "peak_p_value": peak["p_value"],
            "null_p95_at_peak": round(peak["null_p95"], 4) if peak["null_p95"] is not None else None,
            "motion_ppm_at_peak": peak.get("motion_ppm"),
            "audio_bpm_at_peak": peak.get("audio_bpm"),
        }

    if sample_slide.get("_rows"):
        sample_slide["match_spans"] = [slim_span(sp) for sp in merge_match_spans(sample_slide["_rows"])]
        del sample_slide["_rows"]

    report = {
        "warning": [
            "Personal analysis of the official highlight package only. Do not redistribute the video or extracted audio.",
            "The clip is edited. Clip time is not live game clock and is not her Spotify PDT clock.",
            "Motion energy is all on-screen change (players, camera moves, graphics) after removing scene-cut spikes. It is not a skating-stride tracker and uses no pose estimator.",
            "Soundtrack tempo is measured from the mixed highlight audio (music + crowd + commentary), not from her Spotify files.",
            "Untamed comparisons use the free preview's printed 12/8 marks (dotted quarter = 129, then 145) and short official arrangement samples. They do not mean the song was playing during a given highlight moment. The paid sheet music was not purchased.",
        ],
        "source": {
            "url": "https://www.youtube.com/watch?v=gzg8u8_kDbA",
            "id": "gzg8u8_kDbA",
            "title": "Devils vs. Avalanche | NHL Highlights | Oct 28, 2026",
            "channel": "NHL",
            "duration_s": meta["duration_s"],
            "file": str(video),
            "video_codec": meta["video_codec"],
            "audio_codec": meta["audio_codec"],
            "src_size": f"{meta['width']}x{meta['height']}",
            "src_fps": meta["src_fps"],
        },
        "official_chapters_clip_time": chapters,
        "analysis": {
            "fps": motion["fps"],
            "frame_size": [motion["width"], motion["height"]],
            "spatial_grid": f"{motion['grid']}x{motion['grid']}",
            "chunk_recombine_max_residual": motion["recombine_max_residual"],
            "chunk_recombine_matched_whole": motion["matched_whole"],
            "n_diff_frames": motion["n_frames_diff"],
            "n_scene_cuts": len(cut_times),
            "cut_times_s": [round(x, 3) for x in cut_times],
            "window_s": WIN_S,
            "hop_s": HOP_S,
            "max_lag_s": MAX_LAG_S,
            "min_corr": MIN_CORR,
            "alpha": ALPHA,
            "null": {"n": N_NULL, "seed": NULL_SEED, "block_s": BLOCK_S, "method": "block-shuffle of the motion envelope inside each window"},
        },
        "whole_clip_tempo": {
            "motion_pulses_per_min": None if motion_bpm is None else round(float(motion_bpm), 3),
            "motion_confidence": None if motion_bpm is None else round(float(motion_conf), 4),
            "audio": audio["tempo"],
        },
        "windows_usable": n_usable,
        "windows_matching": n_match,
        "match_spans": [slim_span(sp) for sp in spans],
        "windows": [
            {
                "t_start_s": round(r["t_start_s"], 3),
                "t_end_s": round(r["t_end_s"], 3),
                "corr": None if r["corr"] is None else round(r["corr"], 4),
                "lag_s": None if r["lag_s"] is None else round(r["lag_s"], 4),
                "p_value": r["p_value"],
                "null_p95": None if r["null_p95"] is None else round(r["null_p95"], 4),
                "match": r["match"],
                "motion_ppm": r["motion_ppm"],
                "audio_bpm": r["audio_bpm"],
            }
            for r in rows
        ],
        "spotify_songs_with_local_audio": local_audio,
        "spotify_alignment": {
            "joinable_to_clip_time": False,
            "reason": (
                "Her Spotify list is stamped in PDT wall-clock time (18:00–22:00). "
                "This highlight is a 10:32 edited package. Official chapter marks "
                "(1st/2nd/3rd Period) are positions on the clip, not puck-drop time. "
                "No verified live start time is used here, so no Spotify play is "
                "assigned to a clip segment. Untamed at 20:57:57 PDT is a listening "
                "event on that PDT clock, not a timestamp on this clip."
            ),
        },
        "untamed": {
            "sheet_from_free_preview": UNTAMED_SHEET,
            "paid_pdf_purchased": False,
            "samples": untamed_samples,
            "motion_vs_129": {
                "windows_matching": sum(1 for r in rows_129 if r.get("match")),
                "windows_usable": sum(1 for r in rows_129 if r.get("usable")),
                "match_spans": [slim_span(sp) for sp in spans_129],
            },
            "motion_vs_145": {
                "windows_matching": sum(1 for r in rows_145 if r.get("match")),
                "windows_usable": sum(1 for r in rows_145 if r.get("usable")),
                "match_spans": [slim_span(sp) for sp in spans_145],
            },
            "motion_vs_karaoke_sample_excerpt": sample_slide,
            "alignment_note": (
                "Matching a printed 12/8 pulse or a 30-second arrangement sample "
                "to ice-motion windows asks where the on-screen rhythm resembles "
                "Untamed's meter. It is not a finding that this song was the "
                "arena or broadcast soundtrack at that moment."
            ),
        },
        "pose": {
            "used": False,
            "note": "MediaPipe / external pose libraries were not used. Motion is frame differencing only.",
        },
        "plots": {
            "motion_audio": str(p1),
            "correlation": str(p2),
            "spotify_clocks": str(p3),
            "untamed_motion": str(p4),
            "untamed_correlation": str(p5),
        },
    }
    report_path = out_dir / "overlay_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    return report, report_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default=str(VIDEO_DEFAULT))
    p.add_argument("--description", default=str(DESC_DEFAULT))
    p.add_argument("--out", default=str(HERE))
    p.add_argument("--work", default=str(WORK))
    args = p.parse_args()
    report, path = analyze(Path(args.video), Path(args.description), Path(args.out), Path(args.work))
    print("wrote", path)
    print("cuts", report["analysis"]["n_scene_cuts"],
          "recombine_ok", report["analysis"]["chunk_recombine_matched_whole"],
          "matches", report["windows_matching"], "/", report["windows_usable"])
    print("audio tempo", report["whole_clip_tempo"]["audio"])
    print("motion ppm", report["whole_clip_tempo"]["motion_pulses_per_min"])
    print("soundtrack match spans:")
    for sp in report["match_spans"]:
        print(" ", sp["clip_time"], "corr", sp["peak_corr"], "p", sp["peak_p_value"],
              "motion", sp["motion_ppm_at_peak"], "audio", sp["audio_bpm_at_peak"])
    u = report.get("untamed", {})
    print("untamed vs 129 matches", u.get("motion_vs_129", {}).get("windows_matching"),
          "spans", u.get("motion_vs_129", {}).get("match_spans"))
    print("untamed vs 145 matches", u.get("motion_vs_145", {}).get("windows_matching"),
          "spans", u.get("motion_vs_145", {}).get("match_spans"))
    print("untamed vs karaoke excerpt", u.get("motion_vs_karaoke_sample_excerpt", {}).get("windows_matching"))
    for k, v in report["plots"].items():
        print(k, v)


if __name__ == "__main__":
    main()
