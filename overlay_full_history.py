#!/usr/bin/env python3
"""
Redo the rhythm overlay with ALL 73 listening-history plays and 3-D diffusion.

Personal analysis only. Does not redistribute the highlight video.
Does not buy or scrape paid sheet music. Does not fill BPM from memory.
Does not assign a Spotify song to a specific play or goal.

Clocks:
  - Highlight clip time (edited 10:32 package, not live game clock)
  - Spotify stamps in PDT (her file). The game was in Denver, which on
    28 Oct 2026 was MDT — one hour ahead of PDT. That still does not
    make the edited clip joinable to wall-clock listening time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from convert_spotify import DEFAULT_AUDIO, DEFAULT_RAW, build as build_spotify
from diffusion import DECAY_A, DIFF_A, diffuse, tiles_to_volume, volume_spatial_mean
from overlay_rhythms import (
    ALPHA,
    AUDIO_DIR,
    DESC_DEFAULT,
    MIN_CORR,
    VIDEO_DEFAULT,
    WORK,
    audio_envelope,
    beat_template,
    detect_cuts,
    extract_audio_wav,
    fmt_tc,
    index_audio_dir,
    mask_and_smooth,
    merge_match_spans,
    motion_from_video,
    parse_official_chapters,
    plot_spotify_note,
    probe,
    resample,
    windowed_matches,
)
from tempo_mood import measure_audio, unmeasured_tempo

# Only tempos taken from a free, inspectable official preview we actually opened.
# Nothing else is filled in from memory or from unofficial BPM databases.
CITED_TEMPOS = {
    ("Untamed", "Lindsey Stirling"): {
        "time_signature": "12/8",
        "pulses": [
            {
                "name": "opening dotted quarter",
                "bpm": 129.0,
                "printed": "dotted quarter = 129",
            },
            {
                "name": "after printed accellerando (bar 17)",
                "bpm": 145.0,
                "printed": "dotted quarter = 145",
            },
        ],
        "source": "https://lindseystirlingsheetmusic.com/untamed-sheet-music/ (free violin preview image, not the $8.99 paid PDF)",
        "source_type": "free_sheet_preview",
        "arrangement_samples": [
            "input/audio/untamed/untamed-piano-accompaniment-sample.m4a",
            "input/audio/untamed/untamed-karaoke-sample.m4a",
        ],
        "sample_note": "Samples are official arrangement excerpts, not the original recording. Autocorrelation favored the 145 family.",
    }
}

DIFF_STEPS = 12  # documented: her D=0.15, decay=0.02, 12 explicit steps, edge-clamp


def slim_span(sp):
    peak = sp["peak"]
    return {
        "t_start_s": round(sp["t_start_s"], 3),
        "t_end_s": round(sp["t_end_s"], 3),
        "clip_time": f"{fmt_tc(sp['t_start_s'])}–{fmt_tc(sp['t_end_s'])}",
        "duration_s": round(sp["t_end_s"] - sp["t_start_s"], 3),
        "n_windows": len(sp["windows"]),
        "peak_corr": round(peak["corr"], 4) if peak.get("corr") is not None else None,
        "peak_lag_s": None if peak.get("lag_s") is None else round(peak["lag_s"], 4),
        "peak_p_value": peak.get("p_value"),
        "null_p95_at_peak": None if peak.get("null_p95") is None else round(peak["null_p95"], 4),
    }


def load_or_extract_motion(video: Path, cache: Path):
    if cache.is_file():
        z = np.load(cache)
        if "tile_energy" in z.files:
            return {
                "t": z["t"],
                "energy": z["energy"],
                "tile_energy": z["tile_energy"],
                "fps": float(z["fps"]),
                "recombine_max_residual": float(z["recombine_max_residual"]) if "recombine_max_residual" in z.files else None,
                "matched_whole": bool(z["matched_whole"]) if "matched_whole" in z.files else None,
                "from_cache": True,
            }
    motion = motion_from_video(video)
    np.savez(
        cache,
        t=motion["t"],
        energy=motion["energy"],
        tile_energy=motion["tile_energy"],
        fps=motion["fps"],
        recombine_max_residual=motion["recombine_max_residual"],
        matched_whole=motion["matched_whole"],
    )
    motion["from_cache"] = False
    return motion


def listening_impulse_train(plays, start, end, dt_s=1.0):
    """Onset impulses on the PDT listening clock, plus density in 15-min chunks."""
    n = int(round((end - start).total_seconds() / dt_s))
    t = np.arange(n, dtype=np.float64) * dt_s
    impulses = np.zeros(n, dtype=np.float64)
    salience = np.zeros(n, dtype=np.float64)
    for p in plays:
        off = (p["timestamp"] - start).total_seconds()
        i = int(off // dt_s)
        if 0 <= i < n:
            impulses[i] += 1.0
            salience[i] += float(p.get("listening_mood", {}).get("listening_salience") or 0)
    return t, impulses, salience


def coverage_table(plays):
    rows = []
    cited = 0
    measured_audio = 0
    for p in plays:
        key = (p["title"], p["artist"])
        cited_rec = CITED_TEMPOS.get(key)
        tempo = {
            "bpm": None,
            "source": "unmeasured",
            "cited": None,
        }
        if cited_rec:
            cited += 1
            tempo = {
                "bpm": [x["bpm"] for x in cited_rec["pulses"]],
                "source": "cited_free_preview",
                "cited": cited_rec,
            }
        rows.append({
            "timestamp_pdt": p["timestamp_pdt"],
            "title": p["title"],
            "artist": p["artist"],
            "time_chunk": p["time_chunk"],
            "gap_before_s": p["gap_before_s"],
            "listening_mood": {
                "source": p["listening_mood"]["source"],
                "listening_salience": p["listening_mood"]["listening_salience"],
                "tension": p["listening_mood"]["tension"],
                "resonance": p["listening_mood"]["resonance"],
                "novelty": p["listening_mood"]["novelty"],
                "coherence": p["listening_mood"]["coherence"],
            },
            "tempo": tempo,
        })
    return {
        "n_plays": len(plays),
        "n_with_cited_free_preview_tempo": cited,
        "n_with_measured_original_audio_bpm": measured_audio,
        "n_with_listening_timeline_only": len(plays) - cited,
        "note": (
            "BPM is recorded only from a free official preview we actually opened. "
            "No tempos were filled from memory, from unofficial BPM databases, or "
            "from the paid Untamed PDF (not purchased). All 73 plays still have "
            "listening-timeline rhythm: onset time, inter-play gaps, density, and "
            "listening-mood (titles/timing, not audio mood)."
        ),
        "plays": rows,
    }


def summarize_windows(rows):
    usable = [r for r in rows if r.get("corr") is not None]
    matches = [r for r in usable if r.get("match")]
    best = max(usable, key=lambda r: r["corr"]) if usable else None
    spans = merge_match_spans(rows)
    return {
        "windows_usable": len(usable),
        "windows_matching": len(matches),
        "match_spans": [slim_span(s) for s in spans],
        "best": None if not best else {
            "t_start_s": round(best["t_start_s"], 3),
            "t_end_s": round(best["t_end_s"], 3),
            "clip_time": f"{fmt_tc(best['t_start_s'])}–{fmt_tc(best['t_end_s'])}",
            "corr": round(best["corr"], 4),
            "p_value": best["p_value"],
            "null_p95": None if best.get("null_p95") is None else round(best["null_p95"], 4),
            "match": best["match"],
        },
    }


def plot_diffusion_volume(t, vol_raw, vol_diff, soundtrack, chapters, spans, out: Path):
    raw_1d = volume_spatial_mean(vol_raw)
    dif_1d = volume_spatial_mean(vol_diff)
    # flatten 4x4 to 16 rows for a space-time heatmap of the diffused field
    heat = vol_diff.reshape(16, -1)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1.6, 1.2]})
    ax0, ax1, ax2 = axes
    ax0.imshow(heat, aspect="auto", origin="lower",
               extent=[t[0], t[-1], 0, 16], cmap="magma", interpolation="nearest")
    ax0.set_ylabel("Spatial tile (4×4, row-major)")
    ax0.set_title("3-D-diffused ice-motion field (x, y, time) — spatial slices vs clip time")
    for ch in chapters:
        ax0.axvline(ch["t_s"], color="#7fff7f", lw=0.8, ls="--")

    ax1.plot(t, raw_1d, color="#1f77b4", lw=0.7, alpha=0.7, label="Spatial mean before diffusion")
    ax1.plot(t, dif_1d, color="#d62728", lw=1.0, label="Spatial mean after 3-D diffusion (D=0.15, decay=0.02, 12 steps)")
    ax1.set_ylabel("mean |Δpixel|")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.grid(True, alpha=0.25)

    # z-scored overlay vs soundtrack
    def z(y):
        s = np.std(y)
        return (y - np.mean(y)) / s if s > 1e-12 else y * 0
    ax2.plot(t, z(dif_1d), color="#d62728", lw=1.0, label="Diffused ice rhythm (z)")
    ax2.plot(t, z(soundtrack), color="#111111", lw=0.9, alpha=0.85, label="Highlight soundtrack onset (z)")
    for sp in spans:
        ax2.axvspan(sp["t_start_s"], sp["t_end_s"], color="#ffcc00", alpha=0.28, zorder=0)
    for ch in chapters:
        ax2.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
    ax2.set_xlabel("Highlight time (edited clip, not game clock, not PDT)")
    ax2.set_ylabel("z-scored")
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.grid(True, alpha=0.25)
    ticks = np.arange(0, t[-1] + 1, 30)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{int(x//60)}:{int(x%60):02d}" for x in ticks], fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_diffusion_corr(rows, chapters, title, out: Path):
    fig, ax = plt.subplots(figsize=(14, 4.2))
    mids = [r["mid_s"] for r in rows if r["corr"] is not None]
    corrs = [r["corr"] for r in rows if r["corr"] is not None]
    p95 = [r["null_p95"] for r in rows if r["corr"] is not None]
    ax.plot(mids, corrs, color="#6a3d9a", lw=1.2, label="Max windowed cross-corr (lag ±0.5s)")
    ax.plot(mids, p95, color="#888888", lw=1.0, ls="--", label="95th percentile of block-shuffled null")
    ax.axhline(MIN_CORR, color="#cc6600", lw=0.8, ls=":", label=f"Minimum corr ({MIN_CORR})")
    mx = [r["mid_s"] for r in rows if r.get("match")]
    my = [r["corr"] for r in rows if r.get("match")]
    if mx:
        ax.scatter(mx, my, color="#ffcc00", edgecolor="#333", s=28, zorder=5, label="Counted match")
    for ch in chapters:
        ax.axvline(ch["t_s"], color="#2ca02c", lw=1.0, ls="--")
    ax.set_ylim(-0.3, 1.05)
    ax.set_xlabel("Highlight time (edited clip)")
    ax.set_ylabel("correlation")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ticks = np.arange(0, (mids[-1] if mids else 0) + 1, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x//60)}:{int(x%60):02d}" for x in ticks], fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_full_history(plays, t_listen, impulses, diffused, chunks, out: Path):
    fig, axes = plt.subplots(3, 1, figsize=(14, 8.2), sharex=False,
                             gridspec_kw={"height_ratios": [1.4, 1.2, 1.3]})
    ax0, ax1, ax2 = axes
    # Raster of plays
    start = plays[0]["timestamp"].replace(hour=18, minute=0, second=0, microsecond=0)
    hours = []
    labels = []
    colors = []
    for p in plays:
        hours.append((p["timestamp"] - start).total_seconds() / 3600.0)
        labels.append(f"{p['timestamp'].strftime('%H:%M:%S')}  {p['title']} — {p['artist']}")
        if p["artist"].lower() == "lindsey stirling":
            colors.append("#e31a1c")
        elif p["artist"] == "Ren":
            colors.append("#ff7f00")
        else:
            colors.append("#1f77b4")
    ax0.scatter(hours, np.ones_like(hours), c=colors, s=28, zorder=3)
    for x, c in zip(hours, colors):
        ax0.axvline(x, color=c, lw=0.6, alpha=0.5)
    ax0.set_xlim(0, 4)
    ax0.set_yticks([])
    ax0.set_title("All 73 listed plays on the PDT listening clock (18:00–22:00) — red = Untamed / Lindsey Stirling, orange = Ren")
    ax0.set_xlabel("")
    ax0.set_xticks([0, 1, 2, 3, 4])
    ax0.set_xticklabels(["18:00", "19:00", "20:00", "21:00", "22:00 PDT"])
    ax0.grid(True, axis="x", alpha=0.3)

    ax1.plot(t_listen / 3600.0, impulses, color="#1f77b4", lw=0.8, label="Play-onset impulses (1 s bins)")
    ax1.plot(t_listen / 3600.0, diffused, color="#d62728", lw=1.2, label="1-D diffused onset field (same D, decay, 12 steps)")
    ax1.set_xlim(0, 4)
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xticklabels(["18:00", "19:00", "20:00", "21:00", "22:00 PDT"])
    ax1.set_ylabel("onset field")
    ax1.legend(fontsize=7.5)
    ax1.set_title("Listening-history rhythm from the list itself (not song audio)")
    ax1.grid(True, alpha=0.25)

    xs = list(range(len(chunks)))
    counts = [c.get("play_count", 0) for c in chunks]
    bar_colors = ["#e31a1c" if c.get("lindsey_stirling_plays") else "#1f77b4" for c in chunks]
    ax2.bar(xs, counts, color=bar_colors, alpha=0.85)
    ax2.set_xticks(xs[::2] if len(xs) > 8 else xs)
    ax2.set_xticklabels([chunks[i]["id"] for i in (xs[::2] if len(xs) > 8 else xs)], rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("Plays / 15 min")
    ax2.set_xlabel("PDT 15-minute chunks — not clip time")
    ax2.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def duration_normalized_shape_corr(ice_1d, listen_1d, n=512):
    """Compare shapes only, after stretching both to length n.

    This is not a sync of PDT onto the highlight, and not a claim that
    listening and skating shared a clock.
    """
    def norm(y):
        y = np.asarray(y, dtype=np.float64)
        x = np.linspace(0, 1, len(y))
        xi = np.linspace(0, 1, n)
        yi = np.interp(xi, x, y)
        s = yi.std()
        return (yi - yi.mean()) / s if s > 1e-12 else yi * 0
    a, b = norm(ice_1d), norm(listen_1d)
    corr = float(np.dot(a, b) / n)
    # shuffle null on the listening shape (block shuffle)
    rng = np.random.default_rng(42)
    block = 16
    nulls = []
    blocks = [listen_1d[i:i + max(2, len(listen_1d)//block)] for i in range(0, len(listen_1d), max(2, len(listen_1d)//block))]
    for _ in range(199):
        order = rng.permutation(len(blocks))
        sh = np.concatenate([blocks[j] for j in order])[:len(listen_1d)]
        nulls.append(float(np.dot(a, norm(sh)) / n))
    nulls = np.asarray(nulls)
    p = float((1 + np.sum(nulls >= corr)) / (1 + 199))
    return {
        "label": "duration-normalized shape comparison only — the 4-hour PDT series is stretched to the 10:32 clip length. This is not alignment and not evidence a song played at a clip time.",
        "corr": round(corr, 4),
        "p_value": p,
        "null_p95": round(float(np.quantile(nulls, 0.95)), 4),
        "match": bool(corr >= MIN_CORR and p <= ALPHA),
    }


def analyze(video: Path, desc: Path, out_dir: Path, work: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    # Listening history (all 73)
    raw = HERE / "input/spotify_2026-10-28_raw.txt"
    example = HERE / "example_joints.json"
    # Reuse builder; it will also look for audio in input/audio (Untamed samples are in a subfolder)
    # Avoid rewriting bilingual outputs unexpectedly? build() just returns a doc if we don't have to write.
    # convert_spotify.build does not write unless main(). Good.
    from convert_spotify import parse_raw, add_timing, enrich_plays, build_chunks, WINDOW_START, WINDOW_END
    header, plays = parse_raw(raw)
    add_timing(plays)
    enrich_plays(plays, DEFAULT_AUDIO)
    chunks = build_chunks(plays)
    cov = coverage_table(plays)

    t_listen, impulses, sal_imp = listening_impulse_train(plays, WINDOW_START, WINDOW_END, dt_s=1.0)
    listen_diff = diffuse(impulses, steps=DIFF_STEPS, diff=DIFF_A, decay=DECAY_A, periodic=False)
    sal_diff = diffuse(sal_imp, steps=DIFF_STEPS, diff=DIFF_A, decay=DECAY_A, periodic=False)

    # Ice motion volume
    meta = probe(video)
    chapters = parse_official_chapters(desc)
    motion = load_or_extract_motion(video, work / "motion_tiles.npz")
    cut_mask, cut_times = detect_cuts(motion["energy"], motion["fps"])
    # Mask cut frames in every tile, then diffuse the 3-D volume
    tiles = motion["tile_energy"].copy()
    tiles[cut_mask] = np.nan
    # interpolate each tile through cuts
    idx = np.arange(len(tiles))
    keep = ~cut_mask
    for j in range(tiles.shape[1]):
        col = tiles[:, j]
        if keep.sum() >= 2:
            col[cut_mask] = np.interp(idx[cut_mask], idx[keep], col[keep])
        else:
            col[cut_mask] = 0.0
        tiles[:, j] = col
    vol_raw = tiles_to_volume(tiles, grid=4)
    vol_diff = diffuse(vol_raw, steps=DIFF_STEPS, diff=DIFF_A, decay=DECAY_A, periodic=False)
    ice_raw = volume_spatial_mean(vol_raw)
    ice_diff = volume_spatial_mean(vol_diff)
    t = motion["t"]

    # Soundtrack on the same clip clock
    wav = work / "highlights_audio.wav"
    if not wav.is_file():
        extract_audio_wav(video, wav)
    audio = audio_envelope(wav)
    env_a = resample(audio["t"], audio["env"], t)

    rows_sound = windowed_matches(t, ice_diff, env_a, motion["fps"])
    sum_sound = summarize_windows(rows_sound)

    # Cited-tempo songs only (Untamed) as beat grids on CLIP time — resemblance, not playback
    song_grid_results = []
    for (title, artist), rec in CITED_TEMPOS.items():
        for pulse in rec["pulses"]:
            grid = beat_template(t, pulse["bpm"], bar_beats=4.0)
            rows = windowed_matches(t, ice_diff, grid, motion["fps"])
            song_grid_results.append({
                "title": title,
                "artist": artist,
                "pulse": pulse,
                "source": rec["source"],
                "claim": "Rhythmic resemblance of diffused ice motion to a printed beat grid on clip time. Not a finding that this song was playing then.",
                **summarize_windows(rows),
                "_rows": rows,
            })

    shape = duration_normalized_shape_corr(ice_diff, listen_diff)

    p1 = plot_diffusion_volume(
        t, vol_raw, vol_diff, env_a, chapters,
        merge_match_spans(rows_sound),
        out_dir / "overlay_diffusion_ice.png",
    )
    p2 = plot_diffusion_corr(
        rows_sound, chapters,
        "Diffused ice rhythm vs highlight soundtrack — vs shuffled baseline",
        out_dir / "overlay_diffusion_soundtrack.png",
    )
    p3 = plot_full_history(plays, t_listen, impulses, listen_diff, chunks,
                           out_dir / "overlay_full_history_listening.png")
    p4 = plot_spotify_note(out_dir / "spotify_bilingual.json", chapters, meta["duration_s"],
                           out_dir / "overlay_full_history_clocks.png")
    # Untamed grid corrs (cited tempo only)
    p5 = None
    if song_grid_results:
        # reuse untamed-style dual corr if we have two pulses
        from overlay_rhythms import plot_untamed_corr
        r129 = next((s["_rows"] for s in song_grid_results if s["pulse"]["bpm"] == 129), None)
        r145 = next((s["_rows"] for s in song_grid_results if s["pulse"]["bpm"] == 145), None)
        if r129 and r145:
            p5 = plot_untamed_corr(r129, r145, chapters, out_dir / "overlay_diffusion_untamed_grids.png")

    for s in song_grid_results:
        s.pop("_rows", None)

    report = {
        "warning": [
            "Personal analysis only. Do not redistribute the highlight video or extracted audio.",
            "The clip is an edited 10:32 package. Clip time is not live game clock.",
            "Spotify stamps are PDT. Ball Arena was on MDT that night (one hour ahead). The edited clip still cannot be joined to that wall-clock.",
            "No Spotify play is assigned to a goal, a shift, or a chapter of the package.",
            "BPM was not filled from memory. Only Untamed has a cited free-preview tempo.",
            "3-D diffusion here is her 2-D SignalField stencil extended to (tile-x, tile-y, time). She did not leave a document titled 3-D diffusion.",
        ],
        "diffusion_definition": {
            "found_named_3d_diffusion_in_her_files": False,
            "used": "Extension of her 2-D SignalField.diffuse() (Gene Expression Particle Engine L21-30) to a 3-D grid.",
            "her_2d_formula": "new = field * (1 - decay - diff) + mean(4 neighbors) * diff",
            "her_coefficients": {"diff_a": DIFF_A, "decay_a": DECAY_A, "diff_r": 0.25, "decay_r": 0.015},
            "this_run": {
                "diff": DIFF_A,
                "decay": DECAY_A,
                "steps": DIFF_STEPS,
                "neighbors": "6 (x, y, time) for ice; 2 (time only) for the listening series",
                "boundaries": "edge-clamp, not periodic wrap (unlike her np.roll on the abstract 100×100 field)",
                "stability": "explicit step requires diff+decay <= 1; here 0.15+0.02=0.17",
            },
            "not_used": "Wildfire 3D is a predator/prey visualization, not heat-equation fire physics. Shader 'diffuseColor' in that file is lighting.",
        },
        "source_clip": {
            "url": "https://www.youtube.com/watch?v=gzg8u8_kDbA",
            "title": "Devils vs. Avalanche | NHL Highlights | Oct 28, 2026",
            "duration_s": meta["duration_s"],
            "official_chapters_clip_time": chapters,
        },
        "tempo_coverage": {
            "n_plays": cov["n_plays"],
            "n_with_cited_free_preview_tempo": cov["n_with_cited_free_preview_tempo"],
            "n_with_measured_original_audio_bpm": cov["n_with_measured_original_audio_bpm"],
            "n_with_listening_timeline_only": cov["n_with_listening_timeline_only"],
            "note": cov["note"],
            "cited_songs": [
                {"title": k[0], "artist": k[1], **v} for k, v in CITED_TEMPOS.items()
            ],
        },
        "ice": {
            "grid": "4x4",
            "n_times": int(len(t)),
            "fps": motion["fps"],
            "n_scene_cuts_masked": int(np.sum(cut_mask)),
            "n_cut_events": len(cut_times),
            "chunk_recombine_matched_whole": motion.get("matched_whole"),
            "from_cache": motion.get("from_cache"),
        },
        "comparisons": {
            "diffused_ice_vs_soundtrack": sum_sound,
            "diffused_ice_vs_cited_tempo_grids": song_grid_results,
            "duration_normalized_listening_vs_ice_shape": shape,
        },
        "plots": {
            "diffusion_ice": str(p1),
            "diffusion_soundtrack": str(p2),
            "full_history_listening": str(p3),
            "full_history_clocks": str(p4),
            "diffusion_untamed_grids": None if p5 is None else str(p5),
        },
        "plays_coverage_rows": cov["plays"],
    }
    path = out_dir / "overlay_diffusion_report.json"
    path.write_text(json.dumps(report, indent=2))
    return report, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(VIDEO_DEFAULT))
    ap.add_argument("--description", default=str(DESC_DEFAULT))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--work", default=str(WORK))
    args = ap.parse_args()
    report, path = analyze(Path(args.video), Path(args.description), Path(args.out), Path(args.work))
    print("wrote", path)
    cov = report["tempo_coverage"]
    print("coverage: cited_tempo", cov["n_with_cited_free_preview_tempo"],
          "/", cov["n_plays"], "timeline_only", cov["n_with_listening_timeline_only"])
    print("soundtrack", report["comparisons"]["diffused_ice_vs_soundtrack"])
    print("cited grids:")
    for s in report["comparisons"]["diffused_ice_vs_cited_tempo_grids"]:
        print(" ", s["title"], s["pulse"]["bpm"], "matches", s["windows_matching"], "best", s["best"])
    print("shape", report["comparisons"]["duration_normalized_listening_vs_ice_shape"])
    for k, v in report["plots"].items():
        print(k, v)


if __name__ == "__main__":
    main()
