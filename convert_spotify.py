#!/usr/bin/env python3
"""
Convert Caitlyn's 2026-10-28 Spotify list into a bilingual record
(human-readable markdown + machine JSON) using her Oroboro components,
then align listening time-chunks with the skeletal chunk-grid process.

No 'bilingual' process was found in her repos or docs. 'Bilingual' here
means that dual representation. The Epic Universe conversion table
(MIDI velocity, Spotify energy) is not applied because those audio
features were not supplied and are not invented.

Does not modify her GitHub repos. Does not download or watch video.
Does not invent BPM, genre, or game events.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from skeletal import ChunkGrid, Pipeline, load_example
from tempo_mood import (
    SALIENT_WEIGHTS,
    index_audio_dir,
    listening_dimensions,
    listening_load_threshold,
    match_audio,
    measure_audio,
    unmeasured_tempo,
)


HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE / "input" / "spotify_2026-10-28_raw.txt"
DEFAULT_AUDIO = HERE / "input" / "audio"
WINDOW_START = datetime(2026, 10, 28, 18, 0, 0)  # 6:00 PM PDT as her header states
WINDOW_END = datetime(2026, 10, 28, 22, 0, 0)    # 10:00 PM PDT
CHUNK_MINUTES = 15
TZ_LABEL = "PDT"


def parse_raw(path: Path):
    lines = Path(path).read_text().splitlines()
    if not lines:
        raise ValueError("empty Spotify file")
    header = lines[0]
    plays = []
    for lineno, ln in enumerate(lines[1:], start=2):
        if not ln.strip():
            continue
        parts = ln.split(" — ")
        if len(parts) < 3:
            raise ValueError(f"line {lineno} is not 'timestamp — title — artist': {ln}")
        ts = datetime.strptime(parts[0].strip(), "%Y-%m-%d %H:%M:%S")
        title = " — ".join(parts[1:-1]).strip()
        artist = parts[-1].strip()
        plays.append({
            "line": lineno,
            "timestamp_pdt": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": ts,
            "title": title,
            "artist": artist,
            "raw": ln,
        })
    return header, plays


def add_timing(plays):
    if not plays:
        return []
    gaps = []
    for i, p in enumerate(plays):
        prev_ts = plays[i - 1]["timestamp"] if i else None
        next_ts = plays[i + 1]["timestamp"] if i + 1 < len(plays) else None
        gap_before = (p["timestamp"] - prev_ts).total_seconds() if prev_ts else None
        gap_after = (next_ts - p["timestamp"]).total_seconds() if next_ts else None
        p["gap_before_s"] = gap_before
        p["gap_after_s"] = gap_after
        if gap_before is not None:
            gaps.append(gap_before)
    median_gap = statistics.median(gaps) if gaps else None
    counts = Counter()
    for p in plays:
        counts[p["artist"]] += 1
        p["artist_occurrence"] = counts[p["artist"]]
        p["artist_total_in_list"] = None  # filled below
    totals = Counter(p["artist"] for p in plays)
    for p in plays:
        p["artist_total_in_list"] = totals[p["artist"]]
        p["median_gap_s"] = median_gap
    return gaps


def time_chunk_id(ts: datetime, start=WINDOW_START, minutes=CHUNK_MINUTES):
    if ts < start:
        return "before-window"
    delta = ts - start
    idx = int(delta.total_seconds() // (minutes * 60))
    chunk_start = start + timedelta(minutes=minutes * idx)
    chunk_end = chunk_start + timedelta(minutes=minutes)
    return f"{chunk_start.strftime('%H:%M')}-{chunk_end.strftime('%H:%M')}"


def iter_windows(start=WINDOW_START, end=WINDOW_END, minutes=CHUNK_MINUTES):
    t = start
    while t < end:
        yield t, t + timedelta(minutes=minutes)
        t += timedelta(minutes=minutes)


def enrich_plays(plays, audio_dir: Path):
    audio_files = index_audio_dir(audio_dir)
    for p in plays:
        p["listening_mood"] = listening_dimensions(
            p["title"],
            p["artist_occurrence"],
            p["gap_before_s"],
            p["gap_after_s"],
            p["median_gap_s"],
        )
        matched = match_audio(p["title"], p["artist"], audio_files)
        if matched:
            try:
                measured = measure_audio(matched)
                p["tempo"] = measured["tempo"]
                p["audio_mood"] = measured["audio_mood"]
            except Exception as exc:
                p["tempo"] = unmeasured_tempo()
                p["tempo"]["error"] = str(exc)
                p["audio_mood"] = {"source": "unmeasured", "rms_energy": None, "brightness_hz": None}
        else:
            p["tempo"] = unmeasured_tempo()
            p["audio_mood"] = {
                "source": "unmeasured",
                "rms_energy": None,
                "brightness_hz": None,
                "label": "No local audio file. Energy/brightness not estimated from memory or the web.",
            }
        p["time_chunk"] = time_chunk_id(p["timestamp"])
    return audio_files


def build_chunks(plays):
    grouped = defaultdict(list)
    for p in plays:
        grouped[p["time_chunk"]].append(p)
    session_median = plays[0]["median_gap_s"] if plays else None
    chunks = []
    for start, end in iter_windows():
        cid = f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
        members = grouped.get(cid, [])
        gaps = [m["gap_before_s"] for m in members if m["gap_before_s"] is not None]
        # gap_before of the first play in a chunk may belong to the previous chunk;
        # still a valid inter-play gap touching this chunk.
        moods = [m["listening_mood"] for m in members]
        def mean_dim(name):
            if not moods:
                return None
            return round(sum(d[name] for d in moods) / len(moods), 6)
        play_count = len(members)
        load = listening_load_threshold(play_count, CHUNK_MINUTES, statistics.median(gaps) if gaps else None, session_median)
        artists = Counter(m["artist"] for m in members)
        repeats = {a: c for a, c in artists.items() if c > 1}
        cues = sorted({c for m in members for c in m["listening_mood"]["keyword_hits"]["title_cues"]})
        tension_hits = sorted({w for m in members for w in m["listening_mood"]["keyword_hits"]["tension_words"]})
        resonance_hits = sorted({w for m in members for w in m["listening_mood"]["keyword_hits"]["resonance_words"]})
        stirling = [m for m in members if m["artist"].lower() == "lindsey stirling"]
        chunk_mood = {
            "source": "derived",
            "label": "listening-mood from titles and timing, not audio mood",
            "novelty": mean_dim("novelty"),
            "tension": mean_dim("tension"),
            "coherence": mean_dim("coherence"),
            "resonance": mean_dim("resonance"),
            "listening_salience": mean_dim("listening_salience"),
            "weights": dict(SALIENT_WEIGHTS),
        } if members else {
            "source": "derived",
            "label": "empty listening chunk — no plays in this window",
            "novelty": None, "tension": None, "coherence": None, "resonance": None,
            "listening_salience": None,
            "weights": dict(SALIENT_WEIGHTS),
        }
        measured_tempos = [m["tempo"]["bpm"] for m in members if m["tempo"]["source"] == "measured" and m["tempo"]["bpm"] is not None]
        chunks.append({
            "id": cid,
            "start_pdt": start.strftime("%Y-%m-%d %H:%M:%S"),
            "end_pdt": end.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": TZ_LABEL,
            "play_count": play_count,
            "plays": [
                {
                    "timestamp_pdt": m["timestamp_pdt"],
                    "title": m["title"],
                    "artist": m["artist"],
                    "tempo_source": m["tempo"]["source"],
                    "bpm": m["tempo"]["bpm"],
                }
                for m in members
            ],
            "artist_repeats_in_chunk": repeats,
            "title_cues": cues,
            "tension_words": tension_hits,
            "resonance_words": resonance_hits,
            "lindsey_stirling_plays": [
                {"timestamp_pdt": m["timestamp_pdt"], "title": m["title"], "artist": m["artist"]}
                for m in stirling
            ],
            "median_gap_s": None if not gaps else statistics.median(gaps),
            "listening_mood": chunk_mood,
            "listening_load": load,
            "tempo": {
                "source": "measured" if measured_tempos else "unmeasured",
                "bpm_values": measured_tempos,
                "note": (
                    "Chunk tempo lists only songs with local audio. "
                    "Others stay unmeasured; no BPM is filled from memory or the web."
                ),
            },
            "motion": {
                "source": "unmeasured",
                "mean_joint_travel": None,
                "still": None,
                "note": (
                    "Skeleton/motion for this wall-clock chunk is unmeasured. "
                    "No pose estimator or video ingest exists yet, and the "
                    "placeholder frames in example_joints.json are not on this "
                    "clock and were not aligned here."
                ),
            },
        })
    return chunks


def serializable_play(p):
    return {
        "timestamp_pdt": p["timestamp_pdt"],
        "timezone": TZ_LABEL,
        "title": p["title"],
        "artist": p["artist"],
        "gap_before_s": p["gap_before_s"],
        "gap_after_s": p["gap_after_s"],
        "artist_occurrence": p["artist_occurrence"],
        "artist_total_in_list": p["artist_total_in_list"],
        "time_chunk": p["time_chunk"],
        "tempo": p["tempo"],
        "listening_mood": p["listening_mood"],
        "audio_mood": p["audio_mood"],
    }


def oroboro_ingest(header, plays, chunks, record):
    pipe = Pipeline()
    pipe.boot_experience(record)
    pipe.nexus.register("spotify:2026-10-28", {
        "header": header,
        "stated_song_count_in_header": 64,
        "timestamped_play_lines": len(plays),
        "count_discrepancy_unresolved": True,
    })
    pipe.transcriber.ingest(
        f"Spotify list ingested: {len(plays)} timestamped play lines; header states 64 songs. Discrepancy not resolved.",
        source="spotify",
    )
    pipe.levy.assess("Spotify 2026-10-28 listening list", weight=1)
    for p in plays:
        key = f"spotify:play:{p['timestamp_pdt']}:{p['title']}"
        pipe.nexus.register(key, {
            "title": p["title"],
            "artist": p["artist"],
            "time_chunk": p["time_chunk"],
            "listening_salience": p["listening_mood"]["listening_salience"],
            "tempo_source": p["tempo"]["source"],
        })
        pipe.transcriber.ingest(
            f"{p['timestamp_pdt']} PDT — {p['title']} — {p['artist']}",
            source="spotify",
        )
        pipe.levy.assess(f"{p['title']} — {p['artist']}", weight=1)
    for ch in chunks:
        pipe.nexus.register(f"spotify:chunk:{ch['id']}", {
            "play_count": ch["play_count"],
            "listening_salience": ch["listening_mood"].get("listening_salience"),
            "motion_source": ch["motion"]["source"],
        })
        if ch["lindsey_stirling_plays"]:
            pipe.transcriber.ingest(
                f"Lindsey Stirling play in chunk {ch['id']}: "
                + ", ".join(f"{x['title']} at {x['timestamp_pdt']} PDT" for x in ch["lindsey_stirling_plays"]),
                source="spotify",
            )
            pipe.levy.assess("Untamed — Lindsey Stirling listed in listening window", weight=1)
    # Chunking check: independent chunk play counts recombine to the whole list
    whole = len(plays)
    recombined = sum(ch["play_count"] for ch in chunks)
    # plays outside 18:00-22:00 would be dropped; none expected
    outside = [p for p in plays if not (WINDOW_START <= p["timestamp"] < WINDOW_END)]
    residual = abs((recombined + len(outside)) - whole)
    pipe.nexus.metrics["reconciliations"] += 1
    pipe.transcriber.ingest(
        f"Delta reconciliation of listening chunks: recombined={recombined} whole={whole} residual={residual}"
    )
    return pipe, {
        "whole_play_count": whole,
        "recombined_play_count": recombined,
        "outside_window_count": len(outside),
        "residual": residual,
        "matchedWholeSystem": residual == 0 and not outside,
    }


def skeletal_alignment_note(example_path: Path):
    """Describe how listening chunks join skeleton/motion chunks once pose exists.

    Does not pretend the placeholder joint frames sit on the game clock.
    """
    data = load_example(example_path)
    return {
        "placeholder_joints": str(example_path),
        "placeholder_warning": data.get("_warning"),
        "placeholder_frames": [{"t": f["t"], "note": "example animation time, not wall-clock PDT"} for f in data["frames"]],
        "join_key": "shared 15-minute PDT time chunks over the 18:00–22:00 listening window she stated",
        "when_pose_exists": (
            "Give each pose frame a wall-clock timestamp. Assign frames to the "
            "same time_chunk ids used for Spotify plays. processIndependent on "
            "each chunk would then have two reduced states: listening features "
            "(this file) and skeleton/motion features (bone-length totals, "
            "crossing bones, mean_joint_travel from skeletal.movement_layer). "
            "recombine compares chunked totals to whole-window totals, the same "
            "way bone lengths already do in skeletal.py."
        ),
        "not_done_here": (
            "example_joints.json frames were not mapped onto 18:12 or 20:57. "
            "No game start time, play-by-play, or player identities were added. "
            "Motion fields in each listening chunk stay source=unmeasured."
        ),
        "intended_video": data.get("intended_later_ingest"),
        "experience_record": data.get("experience_record"),
    }


def render_markdown(doc):
    plays = doc["plays"]
    chunks = doc["time_chunks"]
    lines = []
    a = lines.append
    a("# Spotify bilingual conversion — 28 October 2026")
    a("")
    a("Times below are **PDT**, as written in her file (Las Vegas local time that night). They are not converted to the current Pacific standard offset.")
    a("")
    a("## What 'bilingual' means here")
    a("")
    a(doc["conversion_notes"]["bilingual_definition"])
    a("")
    a("## Counts (discrepancy left unresolved)")
    a("")
    a(f"- Her header says: **{doc['counts']['stated_in_header']} songs** with at least one completed play between 6:00 PM and 10:00 PM Pacific Time.")
    a(f"- Timestamped play lines listed under that header: **{doc['counts']['timestamped_play_lines']}**.")
    a(f"- Unique titles in those lines: **{doc['counts']['unique_titles']}**. Unique artists: **{doc['counts']['unique_artists']}**.")
    a("- These numbers are reported as they are. The difference is **not** explained by guessing.")
    a("")
    a("## Header (her words)")
    a("")
    a(f"> {doc['source_header']}")
    a("")
    a("## Session timing")
    a("")
    a(f"- First listed play: **{doc['session']['first_play_pdt']} PDT**")
    a(f"- Last listed play: **{doc['session']['last_play_pdt']} PDT**")
    a(f"- Stated window used for time chunks: **18:00–22:00 PDT** in 15-minute blocks (her chunking idea applied to the listening timeline). This is her listening window, not a claimed game start or end.")
    a(f"- Inter-play gaps (start-to-start, not track durations): min **{doc['session']['min_gap_s']}s**, median **{doc['session']['median_gap_s']}s**, max **{doc['session']['max_gap_s']}s**.")
    a(f"- Longest gap: **{doc['session']['longest_gap']['gap_s']}s** after *{doc['session']['longest_gap']['after_title']}* ({doc['session']['longest_gap']['after_artist']}) until *{doc['session']['longest_gap']['until_title']}*.")
    a("")
    a("## Artist repeats")
    a("")
    for row in doc["artist_repeats"]:
        a(f"- **{row['artist']}** × {row['count']}")
    if not doc["artist_repeats"]:
        a("- None.")
    a("")
    a("## Title cues (only words in the title)")
    a("")
    a("Instrumentation or score language is tagged only when the title itself says so. Artist names are not used as instrument evidence. *Untamed — Lindsey Stirling* is therefore **not** tagged as violin from the title.")
    a("")
    for p in doc["title_cue_plays"]:
        a(f"- {p['timestamp_pdt']} PDT — *{p['title']}* — {p['artist']} — cues: {', '.join(p['cues'])}")
    a("")
    a("## Lindsey Stirling")
    a("")
    if doc["lindsey_stirling_plays"]:
        for p in doc["lindsey_stirling_plays"]:
            a(f"- **{p['timestamp_pdt']} PDT** — *{p['title']}* — {p['artist']} (time chunk **{p['time_chunk']}**).")
        a("- No Stirling/Sterling logic, choreography, or violin-performance method was found in prior chats, memory, or her repos. This play is the Stirling link that appears in the data she provided. It is used as a timestamped listening event, nothing more.")
    else:
        a("- No Lindsey Stirling play in this list.")
    a("")
    a("## Tempo")
    a("")
    measured = [p for p in plays if p["tempo"]["source"] == "measured"]
    a(f"- Songs with measured BPM (local audio provided): **{len(measured)}** of {len(plays)}.")
    a("- Every other song is `tempo.source = unmeasured`. BPM was not filled from memory or the web.")
    a("- A deterministic onset / inter-onset / autocorrelation estimator lives in `tempo_mood.py` and is tested on a synthetic click track of known BPM. Drop files into `input/audio/` to measure real tracks.")
    a("")
    a("## Listening-mood (derived, not audio mood)")
    a("")
    a("Each play and each 15-minute chunk gets novelty, tension, coherence, and resonance, then a weighted sum using her Oasis weights: 0.30 / 0.25 / 0.25 / 0.20. Tension and resonance come from a documented title-keyword lexicon. Novelty is 1.0 on an artist's first appearance in this list and 0.2 on later repeats. Coherence comes from whether the neighboring inter-play gap is typical for the session. Audio energy and brightness stay unmeasured unless a file is supplied.")
    a("")
    a("## Time chunks (18:00–22:00 PDT) and skeletal alignment")
    a("")
    a("| Chunk (PDT) | Plays | Listening salience | Load threshold | Title cues | Stirling | Motion |")
    a("|---|---:|---:|---:|---|---|---|")
    for ch in chunks:
        sal = ch["listening_mood"].get("listening_salience")
        sal_s = "—" if sal is None else f"{sal:.3f}"
        cues = ", ".join(ch["title_cues"]) if ch["title_cues"] else "—"
        st = "yes" if ch["lindsey_stirling_plays"] else "—"
        a(f"| {ch['id']} | {ch['play_count']} | {sal_s} | {ch['listening_load']['salience_threshold_suggested']} | {cues} | {st} | unmeasured |")
    a("")
    rec = doc["listening_chunk_recombine"]
    a(f"Recombined play count from independent chunks: **{rec['recombined_play_count']}**. Whole-list count: **{rec['whole_play_count']}**. Residual: **{rec['residual']}**. Matched whole: **{rec['matchedWholeSystem']}**.")
    a("")
    a(doc["skeletal_alignment"]["when_pose_exists"])
    a("")
    a(doc["skeletal_alignment"]["not_done_here"])
    a("")
    a("## Full play list")
    a("")
    for p in plays:
        mood = p["listening_mood"]
        bpm = "unmeasured" if p["tempo"]["source"] != "measured" else f"{p['tempo']['bpm']} BPM (measured)"
        a(f"- {p['timestamp_pdt']} PDT — *{p['title']}* — {p['artist']} — gap_before {p['gap_before_s'] if p['gap_before_s'] is not None else '—'}s — {bpm} — listening salience {mood['listening_salience']:.3f} (T {mood['tension']:.1f} / R {mood['resonance']:.1f} / N {mood['novelty']:.1f} / C {mood['coherence']:.1f})")
    a("")
    a("## Oroboro ingest")
    a("")
    a(f"- Nexus registrations: experience record, the Spotify list, {len(plays)} plays, and {len(chunks)} time chunks.")
    a(f"- Levy total after ingest (including the Avalanche 10/28 experience weight of 8): **{doc['oroboro']['levy_total']}**.")
    a(f"- Transcriber chronicle entries: **{doc['oroboro']['chronicle_count']}**.")
    a("")
    a("## What was not computed")
    a("")
    for item in doc["conversion_notes"]["not_computed"]:
        a(f"- {item}")
    a("")
    return "\n".join(lines) + "\n"


def build(raw_path: Path, audio_dir: Path, example_path: Path):
    header, plays = parse_raw(raw_path)
    gaps = add_timing(plays)
    enrich_plays(plays, audio_dir)
    chunks = build_chunks(plays)
    experience = {
        "source": "oroboro-os/oroboro lines 66-73",
        "date": "2026-10-28",
        "event": "Avalanche vs NK Devils",
        "location": "Ball Arena",
        "note": "Iron Flame night / arena light & crowd synchronization",
        "attractor": "EXECUTION_LOOP",
        "weight": 8,
    }
    pipe, recombine = oroboro_ingest(header, plays, chunks, experience)
    artist_counts = Counter(p["artist"] for p in plays)
    longest = max(
        (
            {
                "gap_s": p["gap_before_s"],
                "after_title": plays[i - 1]["title"],
                "after_artist": plays[i - 1]["artist"],
                "until_title": p["title"],
                "until_timestamp_pdt": p["timestamp_pdt"],
            }
            for i, p in enumerate(plays) if p["gap_before_s"] is not None
        ),
        key=lambda r: r["gap_s"],
    )
    cue_plays = []
    for p in plays:
        cues = p["listening_mood"]["keyword_hits"]["title_cues"]
        if cues:
            cue_plays.append({
                "timestamp_pdt": p["timestamp_pdt"],
                "title": p["title"],
                "artist": p["artist"],
                "cues": cues,
            })
    stirling = [
        {
            "timestamp_pdt": p["timestamp_pdt"],
            "title": p["title"],
            "artist": p["artist"],
            "time_chunk": p["time_chunk"],
        }
        for p in plays
        if p["artist"].lower() == "lindsey stirling" or "lindsey stirling" in p["title"].lower()
    ]
    doc = {
        "warning": "Derived features come only from the pasted Spotify list (timestamps, titles, artists, start-to-start gaps). Tempo is measured only when a local audio file is present. Nothing here was taken from the Oct 28 highlights video.",
        "source_file": str(raw_path),
        "source_header": header.split("Her header: ", 1)[-1].strip().strip('"'),
        "timezone": TZ_LABEL,
        "conversion_notes": {
            "bilingual_found_in_her_files": False,
            "bilingual_definition": (
                "No process named 'bilingual' was found in /tmp/gscan, /workspace, "
                "or searchable transcripts. Bilingual here means a dual record: "
                "this machine JSON plus the human-readable markdown, ingested "
                "through Transcriber.ingest, Nexus.register, and Levy.assess. "
                "The Epic Universe 'Conversion Table (Placeholder)' maps MIDI "
                "velocity and Spotify energy, which were not supplied and were "
                "not invented, so that table was not applied."
            ),
            "not_computed": [
                "BPM / tempo for any song without a local audio file",
                "Spotify energy, valence, genre, or other catalog audio features",
                "MIDI velocity or fountain/light predictions from the Epic Universe table",
                "Game events, scores, or player identities from the Oct 28 highlights",
                "Alignment of example_joints.json placeholder frames onto wall-clock time",
                "Instrument or style claims from artist identity (including Lindsey Stirling)",
            ],
        },
        "counts": {
            "stated_in_header": 64,
            "timestamped_play_lines": len(plays),
            "unique_titles": len({p["title"] for p in plays}),
            "unique_artists": len({p["artist"] for p in plays}),
            "discrepancy_unresolved": True,
        },
        "session": {
            "first_play_pdt": plays[0]["timestamp_pdt"] if plays else None,
            "last_play_pdt": plays[-1]["timestamp_pdt"] if plays else None,
            "window_start_pdt": WINDOW_START.strftime("%Y-%m-%d %H:%M:%S"),
            "window_end_pdt": WINDOW_END.strftime("%Y-%m-%d %H:%M:%S"),
            "chunk_minutes": CHUNK_MINUTES,
            "min_gap_s": min(gaps) if gaps else None,
            "median_gap_s": statistics.median(gaps) if gaps else None,
            "max_gap_s": max(gaps) if gaps else None,
            "longest_gap": longest,
        },
        "artist_repeats": [
            {"artist": a, "count": c} for a, c in artist_counts.most_common() if c > 1
        ],
        "title_cue_plays": cue_plays,
        "lindsey_stirling_plays": stirling,
        "plays": [serializable_play(p) for p in plays],
        "time_chunks": chunks,
        "listening_chunk_recombine": recombine,
        "skeletal_alignment": skeletal_alignment_note(example_path),
        "oroboro": {
            "levy_total": pipe.levy.total_weight,
            "chronicle_count": len(pipe.transcriber.chronicles),
            "nexus_metrics": pipe.nexus.metrics,
            "experience_weight_applied": 8,
        },
    }
    return doc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(DEFAULT_RAW))
    parser.add_argument("--audio", default=str(DEFAULT_AUDIO))
    parser.add_argument("--example", default=str(HERE / "example_joints.json"))
    parser.add_argument("--json-out", default=str(HERE / "spotify_bilingual.json"))
    parser.add_argument("--md-out", default=str(HERE / "spotify_bilingual.md"))
    args = parser.parse_args()
    doc = build(Path(args.raw), Path(args.audio), Path(args.example))
    Path(args.json_out).write_text(json.dumps(doc, indent=2))
    Path(args.md_out).write_text(render_markdown(doc))
    print(f"wrote {args.json_out}")
    print(f"wrote {args.md_out}")
    print("plays", doc["counts"]["timestamped_play_lines"],
          "header", doc["counts"]["stated_in_header"],
          "recombine", doc["listening_chunk_recombine"],
          "stirling", doc["lindsey_stirling_plays"],
          "measured_bpm", sum(1 for p in doc["plays"] if p["tempo"]["source"] == "measured"))
    return doc


if __name__ == "__main__":
    main()
