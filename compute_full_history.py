#!/usr/bin/env python3
"""No-plot core computation: 73 plays + 3-D diffusion. Fast path."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from convert_spotify import parse_raw, add_timing, enrich_plays, build_chunks, DEFAULT_AUDIO, WINDOW_START, WINDOW_END
from diffusion import DIFF_A, DECAY_A, diffuse, tiles_to_volume, volume_spatial_mean
from overlay_rhythms import (
    VIDEO_DEFAULT, DESC_DEFAULT, WORK, MIN_CORR, ALPHA,
    motion_from_video, detect_cuts, extract_audio_wav, audio_envelope,
    resample, windowed_matches, beat_template, parse_official_chapters, fmt_tc,
    merge_match_spans,
)

CITED = {
    ("Untamed", "Lindsey Stirling"): {
        "pulses": [129.0, 145.0],
        "source": "https://lindseystirlingsheetmusic.com/untamed-sheet-music/ free violin preview (not the paid PDF): dotted quarter = 129, then 145 after printed accellerando at bar 17, 12/8",
    }
}
STEPS = 12


def summarize(rows):
    usable = [r for r in rows if r.get("corr") is not None]
    matches = [r for r in usable if r.get("match")]
    best = max(usable, key=lambda r: r["corr"]) if usable else None
    spans = []
    for sp in merge_match_spans(rows):
        pk = sp["peak"]
        spans.append({
            "clip_time": f"{fmt_tc(sp['t_start_s'])}–{fmt_tc(sp['t_end_s'])}",
            "peak_corr": round(pk["corr"], 4),
            "p_value": pk["p_value"],
            "null_p95": None if pk.get("null_p95") is None else round(pk["null_p95"], 4),
        })
    return {
        "windows_usable": len(usable),
        "windows_matching": len(matches),
        "spans": spans,
        "best": None if not best else {
            "clip_time": f"{fmt_tc(best['t_start_s'])}–{fmt_tc(best['t_end_s'])}",
            "corr": round(best["corr"], 4),
            "p_value": best["p_value"],
            "null_p95": None if best.get("null_p95") is None else round(best["null_p95"], 4),
            "match": best["match"],
        },
    }


def shape_corr(ice, listen, n=512):
    def norm(y):
        y = np.asarray(y, dtype=np.float64)
        xi = np.linspace(0, 1, n)
        yi = np.interp(xi, np.linspace(0, 1, len(y)), y)
        s = yi.std()
        return (yi - yi.mean()) / s if s > 1e-12 else yi * 0
    a, b = norm(ice), norm(listen)
    corr = float(np.dot(a, b) / n)
    rng = np.random.default_rng(42)
    blk = max(2, len(listen) // 16)
    blocks = [listen[i:i + blk] for i in range(0, len(listen), blk)]
    nulls = []
    for _ in range(199):
        order = rng.permutation(len(blocks))
        sh = np.concatenate([blocks[j] for j in order])[: len(listen)]
        nulls.append(float(np.dot(a, norm(sh)) / n))
    nulls = np.asarray(nulls)
    p = float((1 + np.sum(nulls >= corr)) / (1 + 199))
    return {
        "corr": round(corr, 4),
        "p_value": p,
        "null_p95": round(float(np.quantile(nulls, 0.95)), 4),
        "match": bool(corr >= MIN_CORR and p <= ALPHA),
        "note": "4-hour PDT listening series stretched to the 10:32 clip. Shape only — not a sync, not a claim a song played at a clip time.",
    }


def main():
    header, plays = parse_raw(HERE / "input/spotify_2026-10-28_raw.txt")
    add_timing(plays)
    enrich_plays(plays, DEFAULT_AUDIO)
    cited = [p for p in plays if (p["title"], p["artist"]) in CITED]
    print(f"plays={len(plays)} cited_tempo={len(cited)} header_says_64")

    # listening impulse field on PDT, 1-D diffusion
    n = int(round((WINDOW_END - WINDOW_START).total_seconds()))
    impulses = np.zeros(n)
    for p in plays:
        i = int((p["timestamp"] - WINDOW_START).total_seconds())
        if 0 <= i < n:
            impulses[i] += 1
    listen_diff = diffuse(impulses, steps=STEPS, diff=DIFF_A, decay=DECAY_A, periodic=False)

    cache = WORK / "motion_tiles.npz"
    if cache.is_file() and "tile_energy" in np.load(cache).files:
        z = np.load(cache)
        t, energy, tiles, fps = z["t"], z["energy"], z["tile_energy"], float(z["fps"])
        print("loaded tile cache")
    else:
        print("extracting 4x4 motion tiles...")
        motion = motion_from_video(Path(VIDEO_DEFAULT))
        t, energy, tiles, fps = motion["t"], motion["energy"], motion["tile_energy"], motion["fps"]
        np.savez(cache, t=t, energy=energy, tile_energy=tiles, fps=fps,
                 recombine_max_residual=motion["recombine_max_residual"],
                 matched_whole=motion["matched_whole"])
        print("tiles", tiles.shape, "recombine_ok", motion["matched_whole"])

    cut_mask, cut_times = detect_cuts(energy, fps)
    tiles = tiles.copy()
    idx = np.arange(len(tiles))
    keep = ~cut_mask
    for j in range(tiles.shape[1]):
        col = tiles[:, j]
        if keep.sum() >= 2:
            col[cut_mask] = np.interp(idx[cut_mask], idx[keep], col[keep])
        tiles[:, j] = col
    vol = tiles_to_volume(tiles, 4)
    vol_d = diffuse(vol, steps=STEPS, diff=DIFF_A, decay=DECAY_A, periodic=False)
    ice = volume_spatial_mean(vol_d)
    print(f"3D field {vol.shape} cuts_masked={int(cut_mask.sum())} events={len(cut_times)} D={DIFF_A} decay={DECAY_A} steps={STEPS}")

    wav = WORK / "highlights_audio.wav"
    if not wav.is_file():
        extract_audio_wav(Path(VIDEO_DEFAULT), wav)
    audio = audio_envelope(wav)
    env_a = resample(audio["t"], audio["env"], t)

    print("matching diffused ice vs soundtrack...")
    sound = summarize(windowed_matches(t, ice, env_a, fps))
    print("soundtrack", json.dumps(sound, indent=2))

    grids = []
    for p in cited:
        rec = CITED[(p["title"], p["artist"])]
        for bpm in rec["pulses"]:
            print(f"matching diffused ice vs {p['title']} grid {bpm}...")
            rows = windowed_matches(t, ice, beat_template(t, bpm, bar_beats=4.0), fps)
            grids.append({"title": p["title"], "artist": p["artist"], "bpm": bpm,
                          "source": rec["source"], **summarize(rows)})
            print(" ", grids[-1]["title"], bpm, "matches", grids[-1]["windows_matching"], "best", grids[-1]["best"])

    shape = shape_corr(ice, listen_diff)
    print("listening_shape", shape)

    report = {
        "tempo_coverage": {
            "n_plays": len(plays),
            "header_stated_64": True,
            "n_with_cited_free_preview_tempo": len(cited),
            "n_with_measured_original_audio_bpm": 0,
            "cited": [{"title": t, "artist": a, **v} for (t, a), v in CITED.items()],
            "note": "No other song was given a BPM. Nothing was filled from memory or unofficial BPM sites.",
        },
        "diffusion": {
            "source": "Her 2-D SignalField.diffuse() (4-neighbor mix, D=0.15, decay=0.02) extended to 6 neighbors (tile-x, tile-y, time). No document named 3-D diffusion was found in her files. Edge-clamp, 12 steps.",
            "diff": DIFF_A, "decay": DECAY_A, "steps": STEPS,
        },
        "soundtrack": sound,
        "cited_tempo_grids": grids,
        "listening_history_shape": shape,
        "alignment_note": "Clip is an edited 10:32 package. Spotify is PDT wall-clock; Denver was MDT (PDT+1) that night. No song is assigned to a play or goal.",
    }
    out = HERE / "overlay_diffusion_report.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
