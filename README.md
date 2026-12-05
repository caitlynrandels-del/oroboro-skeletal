# Oroboro skeletal chunking

Small, tested pipeline that applies Caitlyn Randels' own Oroboro mechanisms to a **placeholder** player skeleton, drawn as a cyan wireframe inside a new chunk grid.

**This folder does not modify any of her GitHub repos.**

## Example data only

`example_joints.json` is invented placeholder joint positions. It was **not** extracted from the October 28, 2026 Avalanche vs Devils highlights. No video was downloaded or watched to produce this prototype. The highlight URL is recorded only as the intended later ingest target:

https://www.youtube.com/watch?v=gzg8u8_kDbA

Pose estimation and video ingest do not exist in her current systems. Until those are built, the pipeline can only be proven on labeled example data.

## The chunk grid is new

Prior review found no "slime chunk" implementation in `oroboro-os` or the other cloned repos. The grid here is a new piece, built from her chunking concept (decompose / process independently / recombine to match the whole) and from Relay's sector-style `processIndependent` / `recombine`. It is labeled as new throughout the code.

## Run

```bash
cd /workspace/oroboro-skeletal
python3 skeletal.py
python3 test_skeletal.py
```

Outputs: `run_report.json` and `wireframe_preview.svg` (top-down x/z view, Track-Generator cyan `#00f3ff` at opacity 0.6).

## What is reused vs what is new

| Step | Her component | Exists today? |
|---|---|---|
| Event record | `AVALANCHE_1028` in `oroboro-os/oroboro` L66-73; Nexus register + Transcriber + Levy 8 at L97-100 | Yes |
| Chunking idea | `Oroboro_Framework_Summary.md` L15 | Concept yes; no joint/chunk grid code |
| State reduction | `oroboro-core.js` `getIndependentState` L24-28 | Yes, aviation-sector shaped |
| Independent process + recombine | `oroboro-core.js` L117-135; Swift L66-73 | Stub only (`Math.random()`); this prototype is deterministic |
| Mesh consensus / isolate degraded | `OroboroRelayApp.swift` L171-172 | UI/log text; isolation metrics exist |
| Delta reconciliation | Relay `reconcile()` L175-190; Case Study L8, L32 | Reconcile currently resets UI rather than comparing real residuals |
| Levy weighting | `oroboro-core.js` L83-95; oroboro-os L32-37 | Yes |
| Nexus telemetry | `oroboro-core.js` L18-20; Case Study L8, L27 | Yes |
| Spatial neighborhood | `State-Engine-Interface/engine/particle.py` `observe` L31-39; `World.py` L21-24 | Yes, particle radius, not a rink grid |
| Wireframe look | Track-Generator L45-58 | Yes, Three.js tube mesh; SVG preview here uses the same color/opacity |
| Scene mesh on Vision Pro | Oasis `SpatialManager.swift` L171-187 | Maps the user's room, not the ice, and is untested on a Mac |
| Movement / stillness layer | Epic Universe pipeline L17-24 | Method exists on synthetic layers; no real video/Spotify/MIDI for this game |
| Pose estimator / video ingest | — | Missing |
| Slime chunk mesh block | — | Missing in repos; grid here is the new stand-in |

## Lindsey Stirling / Sterling

No mentions were found in the sources this run could search. Nothing from a Stirling/Sterling chat was applied, and none was invented. The process below uses her core Oroboro logic instead.


## Spotify bilingual conversion and tempo/mood (added)

No process named "bilingual" was found in her files. Bilingual here means:

- machine form: `spotify_bilingual.json`
- human-readable form: `spotify_bilingual.md`

both ingested through Transcriber / Nexus / Levy.

```bash
python3 convert_spotify.py
python3 test_spotify.py
python3 test_tempo_mood.py
```

`tempo_mood.py` measures BPM only from local files in `input/audio/` (none are there yet, so every song is `source=unmeasured`). A synthetic click-track test checks the estimator. Listening-mood is derived from titles and timing only, using her Oasis weights 0.30 / 0.25 / 0.25 / 0.20, and is labeled as such — not audio mood.

The Spotify header says 64 songs; the file lists 73 timestamped plays. That discrepancy is reported, not guessed. Ren appears 6 times. *Untamed — Lindsey Stirling* is at 20:57:57 PDT, in time chunk 20:45–21:00.

## Copyright / License
Copyright (c) 2026 Caitlyn Connor Randels. All rights reserved.

Viewing and interacting with the site at https://ccrandels.com/ is permitted. Copying, modifying, redistributing, or reusing the code, design, data, or concepts (including Oroboro, Orb logic, Unified System, and RMF) without written permission is prohibited.
