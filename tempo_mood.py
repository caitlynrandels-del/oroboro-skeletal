#!/usr/bin/env python3
"""
Tempo + listening-mood module built on Caitlyn Randels' Oroboro / Oasis structure.

Tempo (BPM)
  Real tempo requires audio. This module implements a deterministic
  onset-envelope + autocorrelation BPM estimator in numpy, and will
  run it on local files the user provides (input/audio/* via ffmpeg).
  Songs with no matching audio file are marked source="unmeasured".
  BPM is never filled from memory, catalogs, or the web.

Listening-mood
  Derived only from the Spotify list she provided: timestamps, inter-play
  gaps, play density, artist repeats, and a documented title-keyword
  lexicon mapped onto her Oasis salience dimensions
  (novelty 0.30, tension 0.25, coherence 0.25, resonance 0.20).
  Labeled source="derived" — this is not audio mood.

Optional audio mood (RMS energy, spectral brightness) is computed only
when local audio is supplied, with source="measured".

Salience weights cited from:
  /workspace/oasis-build/SkyAriOasis/originals/OroboroSalienceEngine.cs L33-36
  /workspace/oasis-build/SkyAriOasis/README.md L88
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np


SALIENT_WEIGHTS = {
    "novelty": 0.30,
    "tension": 0.25,
    "coherence": 0.25,
    "resonance": 0.20,
}

# Title-keyword lexicon for listening-mood only. Matches are case-insensitive
# whole words in the TITLE (not the artist). This list is part of this module,
# not a lexicon found in her repos. Words follow the requested examples
# (fire/battle/courage/power vs dreams/tears/ocean) plus close title words
# that actually appear in her 10/28 list.
TENSION_WORDS = frozenset({
    "fire", "battle", "courage", "power", "vendetta", "reaper",
    "hate", "stop", "run", "withdrawal", "captured", "lies",
    "crimes", "toll", "dirty",
})
RESONANCE_WORDS = frozenset({
    "tears", "tear", "ocean", "dreams", "water", "love", "safe",
})

# Instrumentation / score cues — only when the TITLE itself says so.
TITLE_CUE_PATTERNS = (
    ("violin", re.compile(r"\bviolin\b", re.I)),
    ("cello", re.compile(r"\bcello\b", re.I)),
    ("string quartet", re.compile(r"\bstring quartet\b", re.I)),
    ("main theme", re.compile(r"\bmain theme\b", re.I)),
    ("theme", re.compile(r"\btheme\b", re.I)),
    ("score", re.compile(r"\bscore\b", re.I)),
    ("instrumental", re.compile(r"\binstrumental\b", re.I)),
    ("soundtrack", re.compile(r"\bsoundtrack\b", re.I)),
    ("arr.", re.compile(r"\barr\.", re.I)),
)

WORD_RE = re.compile(r"[a-z0-9']+", re.I)

DEFAULT_SR = 22050
BPM_MIN = 40.0
BPM_MAX = 200.0


def tokenize_title(title: str):
    return [w.lower() for w in WORD_RE.findall(title or "")]


def title_keyword_hits(title: str):
    tokens = set(tokenize_title(title))
    tension = sorted(tokens & TENSION_WORDS)
    resonance = sorted(tokens & RESONANCE_WORDS)
    # "tears" also contains the idea of "tear"; explicit tokens only, no stemming
    # except we already list both tear and tears.
    cues = [name for name, pat in TITLE_CUE_PATTERNS if pat.search(title or "")]
    # If "main theme" hit, don't also double-count the looser "theme" unless
    # we want both tags; keep both only if "main theme" is absent for theme.
    if "main theme" in cues and "theme" in cues:
        cues = [c for c in cues if c != "theme"]
    return {"tension_words": tension, "resonance_words": resonance, "title_cues": cues}


def listening_dimensions(title: str, artist_occurrence: int, gap_before_s, gap_after_s, median_gap_s):
    """Map title + timing into Oasis salience dimensions. Not audio mood."""
    hits = title_keyword_hits(title)
    tension = 1.0 if hits["tension_words"] else 0.0
    resonance = 1.0 if hits["resonance_words"] else 0.0
    novelty = 1.0 if artist_occurrence == 1 else 0.2

    gaps = [g for g in (gap_before_s, gap_after_s) if g is not None]
    if not gaps or not median_gap_s:
        coherence = 0.5
        gap_flag = "no_gap"
    else:
        g = min(gaps) if gap_after_s is not None else gaps[0]
        # Very short gaps can mean a quick change of track (skip-only plays
        # were omitted from her list, but a short start-to-start gap is still
        # visible). Very long gaps are a break in the stream.
        if g < 0.4 * median_gap_s:
            coherence = 0.3
            gap_flag = "short_gap"
        elif g > 3 * median_gap_s:
            coherence = 0.4
            gap_flag = "long_gap"
        else:
            coherence = 0.8
            gap_flag = "typical_gap"

    score = (
        SALIENT_WEIGHTS["novelty"] * novelty
        + SALIENT_WEIGHTS["tension"] * tension
        + SALIENT_WEIGHTS["coherence"] * coherence
        + SALIENT_WEIGHTS["resonance"] * resonance
    )
    return {
        "source": "derived",
        "label": "listening-mood from titles and timing, not audio mood",
        "novelty": novelty,
        "tension": tension,
        "coherence": coherence,
        "resonance": resonance,
        "listening_salience": round(score, 6),
        "weights": dict(SALIENT_WEIGHTS),
        "keyword_hits": hits,
        "gap_flag": gap_flag,
        "artist_occurrence": artist_occurrence,
        "unused_engine_terms": [
            "predictedUtility", "cost", "daughterWeight", "recursionTag"
        ],
        "unused_engine_terms_note": (
            "OroboroSalienceEngine.Score also uses predictedUtility*0.3, "
            "minus cost, minus 0.1*ln(1+recursion), and maps resonance to "
            "daughterWeight. Those inputs are not in the Spotify list, so "
            "they were not applied."
        ),
    }


def listening_load_threshold(play_count, window_minutes, median_gap_s, session_median_gap_s):
    """Analog of MetaHomeostasis.RegulateSalienceThreshold — labeled as analog.

    Her code raises the salience threshold from 0.65 to 0.85 when the
    headset should rest (low battery / high thermal). Here, a dense
    short-gap listening chunk is treated as high load. This is not a
    battery or thermal measurement.
    """
    density = play_count / window_minutes if window_minutes else 0.0
    short = (
        session_median_gap_s
        and median_gap_s is not None
        and median_gap_s < 0.6 * session_median_gap_s
    )
    high_load = density >= (10 / 15) or short  # 10 plays / 15 min, or tight gaps
    return {
        "source": "derived",
        "label": "listening-load analog of MetaHomeostasis threshold breathing, not battery/thermal",
        "plays_per_minute": round(density, 4),
        "high_load": bool(high_load),
        "salience_threshold_suggested": 0.85 if high_load else 0.65,
        "default_threshold_in_engine": 0.65,
        "rest_threshold_in_engine": 0.85,
    }


# ---------------------------------------------------------------------------
# Audio I/O and BPM
# ---------------------------------------------------------------------------

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aiff", ".aif"}


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def index_audio_dir(audio_dir: Path):
    index = []
    if not audio_dir or not Path(audio_dir).is_dir():
        return index
    for p in sorted(Path(audio_dir).iterdir()):
        if p.suffix.lower() in AUDIO_EXTS and p.is_file():
            index.append(p)
    return index


def match_audio(title: str, artist: str, audio_files):
    """Match a play to a local file by filename containing title and/or artist."""
    t, a = normalize_key(title), normalize_key(artist)
    if not t:
        return None
    exact = []
    title_only = []
    for p in audio_files:
        key = normalize_key(p.stem)
        if t in key and (not a or a in key):
            exact.append(p)
        elif t in key:
            title_only.append(p)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None  # ambiguous
    if len(title_only) == 1:
        return title_only[0]
    return None


def load_mono(path: Path, sr: int = DEFAULT_SR) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 at sr. Requires ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg failed on {path}: {proc.stderr.decode()[:400]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def onset_envelope(samples: np.ndarray, sr: int, hop: int = 512, win: int = 1024) -> np.ndarray:
    """Deterministic spectral-flux onset envelope."""
    if samples.size < win + hop:
        # fall back to short-frame RMS flux
        hop = max(1, min(hop, samples.size // 4 or 1))
        win = min(win, samples.size)
    window = np.hanning(win)
    n_frames = 1 + max(0, (len(samples) - win) // hop)
    if n_frames < 2:
        return np.zeros(1, dtype=np.float64)
    prev = None
    flux = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        frame = samples[i * hop:i * hop + win] * window
        mag = np.abs(np.fft.rfft(frame))
        if prev is None:
            flux[i] = 0.0
        else:
            diff = mag - prev
            flux[i] = float(np.sum(diff[diff > 0]))
        prev = mag
    # Light 3-point moving average (fixed, no padding randomness)
    if len(flux) >= 3:
        smoothed = flux.copy()
        smoothed[1:-1] = (flux[:-2] + flux[1:-1] + flux[2:]) / 3.0
        flux = smoothed
    peak = flux.max()
    if peak > 0:
        flux = flux / peak
    return flux


def pick_onsets(env: np.ndarray, fps: float, threshold: float = 0.3,
                bpm_max: float = BPM_MAX):
    """Local maxima at least one max-BPM interval apart, strongest first."""
    env = np.asarray(env, dtype=np.float64)
    if env.size < 3:
        return []
    min_dist = max(1, int(math.floor(fps * 60.0 / bpm_max)))
    cands = [
        i for i in range(1, len(env) - 1)
        if env[i] >= env[i - 1] and env[i] >= env[i + 1] and env[i] >= threshold
    ]
    cands.sort(key=lambda i: env[i], reverse=True)
    chosen = []
    for i in cands:
        if all(abs(i - j) >= min_dist for j in chosen):
            chosen.append(i)
    refined = []
    for i in sorted(chosen):
        a, b, c = float(env[i - 1]), float(env[i]), float(env[i + 1])
        denom = (a - 2 * b + c)
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        refined.append(i + shift)
    return refined


def bpm_from_ioi(onset_frames, fps: float, bpm_min: float = BPM_MIN, bpm_max: float = BPM_MAX):
    if len(onset_frames) < 4 or fps <= 0:
        return None, 0.0
    ioi = np.diff(np.asarray(onset_frames, dtype=np.float64)) / fps
    ioi = ioi[ioi > 0]
    if ioi.size == 0:
        return None, 0.0
    med = float(np.median(ioi))
    bpm = 60.0 / med
    # Fold into the legal range
    while bpm > bpm_max:
        bpm /= 2.0
    while bpm < bpm_min:
        bpm *= 2.0
    if not (bpm_min <= bpm <= bpm_max):
        return None, 0.0
    expected = 60.0 / bpm
    inliers = float(np.mean(np.abs(ioi - expected) <= 0.15 * expected))
    return float(bpm), inliers


def _corr_at(corr: np.ndarray, lag_f: float) -> float:
    i0 = int(math.floor(lag_f))
    i1 = i0 + 1
    if i0 < 1 or i1 >= len(corr):
        return -1e18
    frac = lag_f - i0
    return float((1 - frac) * corr[i0] + frac * corr[i1])


def bpm_from_onset(env: np.ndarray, sr: int, hop: int = 512,
                   bpm_min: float = BPM_MIN, bpm_max: float = BPM_MAX):
    """IOI of spaced onset peaks, with autocorrelation as a tie-breaker.

    When the 2x / 0.5x lag is almost as strong as the strongest lag, the
    higher legal BPM is preferred so a regular 120-BPM pulse is not reported
    as 60 BPM.
    """
    fps = sr / hop
    env = np.asarray(env, dtype=np.float64)
    onsets = pick_onsets(env, fps, bpm_max=bpm_max)
    ioi_bpm, ioi_conf = bpm_from_ioi(onsets, fps, bpm_min, bpm_max)

    if env.size < 8:
        return (ioi_bpm, ioi_conf) if ioi_bpm else (None, 0.0)
    x = env - env.mean()
    corr = np.correlate(x, x, mode="full")
    corr = corr[len(corr) // 2:]
    min_lag = max(1, int(math.floor(fps * 60.0 / bpm_max)))
    max_lag = min(len(corr) - 1, int(math.ceil(fps * 60.0 / bpm_min)))
    if max_lag <= min_lag:
        return (ioi_bpm, ioi_conf) if ioi_bpm else (None, 0.0)
    region = corr[min_lag:max_lag + 1]
    peak = float(region.max())
    # All lags whose corr is within 10% of the peak; pick the shortest lag
    # (highest BPM) so half-tempo is not preferred when both align.
    rel = np.where(region >= 0.9 * peak)[0]
    lag = min_lag + int(rel.min())
    ac_bpm = 60.0 * fps / lag
    ac_conf = (peak / float(corr[0])) if corr[0] > 1e-12 else 0.0

    if ioi_bpm is not None and ioi_conf >= 0.6:
        return float(ioi_bpm), float(ioi_conf)
    return float(ac_bpm), float(ac_conf)


def measure_audio(path: Path, sr: int = DEFAULT_SR):
    samples = load_mono(path, sr=sr)
    if samples.size == 0:
        raise RuntimeError(f"empty audio: {path}")
    hop = 512
    env = onset_envelope(samples, sr, hop=hop)
    bpm, conf = bpm_from_onset(env, sr, hop=hop)
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    # brightness: mean spectral centroid over frames
    win = 1024
    window = np.hanning(win)
    n_frames = 1 + max(0, (len(samples) - win) // hop)
    centroids = []
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    for i in range(n_frames):
        frame = samples[i * hop:i * hop + win] * window
        mag = np.abs(np.fft.rfft(frame))
        s = mag.sum()
        if s > 0:
            centroids.append(float((freqs * mag).sum() / s))
    brightness_hz = float(np.mean(centroids)) if centroids else None
    return {
        "tempo": {
            "bpm": None if bpm is None else round(bpm, 3),
            "source": "unmeasured" if bpm is None else "measured",
            "confidence": None if bpm is None else round(conf, 4),
            "method": "spectral-flux onsets, inter-onset intervals, autocorrelation tie-break",
            "audio_path": str(path),
        },
        "audio_mood": {
            "source": "measured",
            "rms_energy": round(rms, 6),
            "brightness_hz": None if brightness_hz is None else round(brightness_hz, 2),
            "label": "optional audio-based energy/brightness from the supplied file only",
        },
    }


def unmeasured_tempo():
    return {
        "bpm": None,
        "source": "unmeasured",
        "confidence": None,
        "method": "spectral-flux onsets, inter-onset intervals, autocorrelation tie-break",
        "audio_path": None,
        "note": "No local audio file was provided for this play. BPM was not estimated from memory or the web.",
    }


def write_click_track(path: Path, bpm: float, duration_s: float = 8.0, sr: int = DEFAULT_SR):
    """Synthetic click track with a known BPM, for tests only."""
    n = int(sr * duration_s)
    sig = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    click = int(0.01 * sr)
    k = 0
    while True:
        start = int(round(k * period * sr))
        if start >= n:
            break
        end = min(n, start + click)
        # short decaying pulse — deterministic
        length = end - start
        sig[start:end] = np.exp(-np.arange(length, dtype=np.float32) / (0.003 * sr))
        k += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    # wav via ffmpeg for a real file on disk
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
        str(path),
    ]
    proc = subprocess.run(cmd, input=sig.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode())
    return path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    args = p.parse_args()
    print(measure_audio(Path(args.audio)))
