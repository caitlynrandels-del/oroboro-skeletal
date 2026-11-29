#!/usr/bin/env python3
"""
Oroboro skeletal chunking prototype.

Applies Caitlyn Randels' existing Oroboro mechanisms to a placeholder
joint/wireframe format, then recombines independent chunk results and
compares them to processing the whole frame at once.

This file does not modify any of her GitHub repos.

IMPORTANT
- example_joints.json is EXAMPLE DATA ONLY. It was not taken from the
  Oct 28, 2026 Avalanche vs Devils highlights. No video was downloaded
  or watched to produce this prototype.
- The spatial chunk grid is NEW. Prior review found no "slime chunk"
  implementation in oroboro-os or the other cloned repos. The grid is
  built from the chunking concept in Oroboro_Framework_Summary.md L15
  and from sector-style independent processing in oroboro-core.js
  L117-135, not from an existing slime-chunk module.

Sources this logic is adapted from (paths on the scan copy):
- /tmp/gscan/Oroboro/consciousness-mapping/Oroboro_Framework_Summary.md L15, L21-32
- /tmp/gscan/Oroboro/consciousness-mapping/Metastasis_HeatTrace_CaseStudy.md L8
- /tmp/gscan/oroboro-relay/oroboro-core.js L4-36, L83-95, L117-135
- /tmp/gscan/oroboro-relay/swift/Sources/OroboroRelay/OroboroRelayApp.swift L66-73, L171-190
- /tmp/gscan/oroboro-os/oroboro L66-73, L97-100
- /tmp/gscan/State-Engine-Interface/engine/World.py L8-31
- /tmp/gscan/State-Engine-Interface/engine/particle.py L31-39
- /tmp/gscan/Track-Generator/ORO DYNAMIC TRACK GENERATOR ENGINE L45-58
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


# Track-Generator wireframe look (ORO DYNAMIC TRACK GENERATOR ENGINE L49-53)
WIREFRAME_COLOR = "#00f3ff"
WIREFRAME_OPACITY = 0.6

# Relay recombine threshold is 0.2, but that code used Math.random()*0.1
# (oroboro-core.js L124, L131). Here the delta is a real residual.
COHERENCE_THRESHOLD = 0.2


# ---------------------------------------------------------------------------
# Oroboro-style components (faithful, deterministic ports)
# ---------------------------------------------------------------------------

class OroboroNexus:
    """Register, archive, telemeter — oroboro-core.js OroboroNexus L4-36."""

    def __init__(self):
        self.registry = {}
        self.archive = []
        self.subscribers = []
        self.metrics = {"deltas": 0, "reconciliations": 0, "isolations": 0}

    def register(self, id, data):
        record = dict(data)
        self.registry[id] = record
        self.archive.append({"type": "register", "id": id, "data": record})
        self.telemeter("register", {"id": id, "data": record})

    def subscribe(self, fn: Callable):
        self.subscribers.append(fn)

    def telemeter(self, event, payload):
        # Metastasis_HeatTrace_CaseStudy.md L8 / L27: Nexus telemetry
        for fn in self.subscribers:
            fn(event, payload)

    def get_independent_state(self, sector_id):
        # State reduction: return only what this sector needs (L24-28)
        sector = self.registry.get(sector_id)
        if sector is None:
            return None
        return {"local": sector, "peers": self.get_peer_summaries(sector_id)}

    def get_peer_summaries(self, sector_id):
        # Lightweight relational view of neighbors (L30-35)
        summaries = []
        for sid, data in self.registry.items():
            if sid == sector_id:
                continue
            summaries.append({
                "id": sid,
                "joint_count": data.get("joint_count", 0),
                "centroid": data.get("centroid"),
                "isolated": data.get("isolated", False),
            })
        return summaries


class OroboroTranscriber:
    """Chronicles — oroboro-os Transcriber L24-29 / oroboro-core.js L38-54."""

    def __init__(self):
        self.chronicles = []

    def ingest(self, text, source="pipeline", critical=False):
        entry = {"text": text, "source": source, "critical": critical}
        self.chronicles.append(entry)
        return entry


class OroboroLevy:
    """Toll / weight ledger — oroboro-core.js L83-95 and oroboro-os L32-37."""

    def __init__(self, transcriber: OroboroTranscriber):
        self.transcriber = transcriber
        self.total_weight = 0.0

    def assess(self, text, weight=1, critical=False):
        w = 10 if critical and weight == 1 else weight
        self.total_weight += w
        self.transcriber.ingest(text, source="levy", critical=critical)
        return {"text": text, "weight": w}


# ---------------------------------------------------------------------------
# Spatial chunk grid (NEW — not present in her repos)
# ---------------------------------------------------------------------------

@dataclass
class ChunkGrid:
    """New spatial partition built from the chunking concept.

    Not a port of any slime-chunk module (none was found). The grid is the
    'sector' used by processIndependent. Neighborhood uses a Chebyshev
    adjacency, analogous to particle.observe() radius checks in
    State-Engine-Interface/engine/particle.py L31-39, and World.step's
    spatial interactions in World.py L21-24.
    """

    width: float
    length: float
    nx: int
    nz: int

    def cell_size(self):
        return self.width / self.nx, self.length / self.nz

    def chunk_id(self, ix, iz):
        return f"chunk-{ix}-{iz}"

    def all_ids(self):
        return [self.chunk_id(ix, iz) for iz in range(self.nz) for ix in range(self.nx)]

    def locate(self, x, z):
        sx, sz = self.cell_size()
        ix = min(self.nx - 1, max(0, int(x // sx) if sx else 0))
        iz = min(self.nz - 1, max(0, int(z // sz) if sz else 0))
        # Clamp points that sit exactly on the far edge
        if x >= self.width:
            ix = self.nx - 1
        if z >= self.length:
            iz = self.nz - 1
        return self.chunk_id(ix, iz), ix, iz

    def origin(self, ix, iz):
        sx, sz = self.cell_size()
        return ix * sx, iz * sz, sx, sz

    def neighbors(self, ix, iz):
        out = []
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                nx, nz = ix + dx, iz + dz
                if 0 <= nx < self.nx and 0 <= nz < self.nz:
                    out.append((nx, nz, self.chunk_id(nx, nz)))
        return out


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def centroid(points: Iterable[list]):
    pts = list(points)
    if not pts:
        return None
    n = len(pts)
    return [sum(p[i] for p in pts) / n for i in range(3)]


def bone_length(joints, a, b):
    if a not in joints or b not in joints:
        return None
    return dist(joints[a], joints[b])


# ---------------------------------------------------------------------------
# Whole-system vs independent-chunk processing
# ---------------------------------------------------------------------------

def flatten_frame(frame):
    """All joints tagged with skeleton id."""
    items = []
    for skel in frame["skeletons"]:
        sid = skel["id"]
        for name, xyz in skel["joints"].items():
            items.append({"skeleton": sid, "joint": name, "xyz": list(map(float, xyz))})
    return items


def whole_system_metrics(frame, bones):
    """Process the entire frame together (the baseline the chunks must match)."""
    total = 0.0
    lengths = []
    missing = 0
    for skel in frame["skeletons"]:
        joints = skel["joints"]
        for a, b in bones:
            length = bone_length(joints, a, b)
            if length is None:
                missing += 1
                continue
            total += length
            lengths.append({"skeleton": skel["id"], "bone": f"{a}-{b}", "length": length})
    pts = [j["xyz"] for j in flatten_frame(frame)]
    return {
        "total_bone_length": total,
        "bone_count": len(lengths),
        "missing_bones": missing,
        "joint_count": len(pts),
        "centroid": centroid(pts),
        "bones": lengths,
    }


def assign_joints_to_chunks(frame, grid: ChunkGrid):
    buckets = defaultdict(list)
    for item in flatten_frame(frame):
        cid, ix, iz = grid.locate(item["xyz"][0], item["xyz"][2])
        item = dict(item)
        item["chunk"] = cid
        item["ix"], item["iz"] = ix, iz
        buckets[cid].append(item)
    return buckets


def process_independent(chunk_id, local_joints, bones, nexus: OroboroNexus):
    """Deterministic stand-in for OroboroRelationalSim.processIndependent.

    The original JS (oroboro-core.js L117-125) returns a random delta
    in [0, 0.1). This version computes a real local outcome from the
    reduced state: intra-chunk bone lengths only, plus a peer summary.
    Crossing bones (endpoints in different chunks) are left for recombine.
    """
    state = nexus.get_independent_state(chunk_id)
    by_skel = defaultdict(dict)
    for j in local_joints:
        by_skel[j["skeleton"]][j["joint"]] = j["xyz"]

    intra = []
    intra_total = 0.0
    crossing = 0
    for skel_id, joints in by_skel.items():
        for a, b in bones:
            a_in, b_in = a in joints, b in joints
            if a_in and b_in:
                length = dist(joints[a], joints[b])
                intra.append({"skeleton": skel_id, "bone": f"{a}-{b}", "length": length})
                intra_total += length
            elif a_in or b_in:
                crossing += 1

    pts = [j["xyz"] for j in local_joints]
    isolated = len(local_joints) == 0
    return {
        "sectorId": chunk_id,
        "processed": True,
        "localOutcome": {
            "joint_count": len(local_joints),
            "centroid": centroid(pts),
            "intra_bone_length": intra_total,
            "intra_bones": intra,
            "crossing_stubs": crossing,
            "isolated": isolated,
            "peer_count": len(state["peers"]) if state else 0,
        },
        # Filled in after recombine, once the whole-system value is known
        # for the same intra bones. Placeholder 0 here is deterministic.
        "delta": 0.0,
    }


def crossing_bone_lengths(frame, bones, grid: ChunkGrid):
    """Relational remainder: bones whose endpoints sit in different chunks.

    These cannot be finished inside processIndependent without violating
    state reduction, so recombine adds them — the same role as
    'recombine independent outcomes so the observable result matches
    whole-system processing' (Framework Summary L15).
    """
    items = []
    for skel in frame["skeletons"]:
        joints = skel["joints"]
        for a, b in bones:
            if a not in joints or b not in joints:
                continue
            ca, _, _ = grid.locate(joints[a][0], joints[a][2])
            cb, _, _ = grid.locate(joints[b][0], joints[b][2])
            if ca != cb:
                items.append({
                    "skeleton": skel["id"],
                    "bone": f"{a}-{b}",
                    "length": dist(joints[a], joints[b]),
                    "chunks": [ca, cb],
                })
    return items


def recombine(outcomes, crossing, whole):
    """Deterministic recombine — replaces the random-threshold stub.

    oroboro-core.js L128-135 sums local outcomes and sets
    matchedWholeSystem if every delta < 0.2. Here matchedWholeSystem is
    true only when the recombined total actually matches the whole-system
    total within the same threshold (absolute residual).
    """
    intra = sum(o["localOutcome"]["intra_bone_length"] for o in outcomes)
    cross = sum(c["length"] for c in crossing)
    observable_total = intra + cross
    residual = abs(observable_total - whole["total_bone_length"])
    # Per-chunk delta: share of residual attributed after the fact, plus
    # a local consistency check (intra bones must be finite).
    n = max(1, sum(1 for o in outcomes if o["localOutcome"]["joint_count"] > 0))
    for o in outcomes:
        if o["localOutcome"]["joint_count"] == 0:
            o["delta"] = 0.0
        else:
            o["delta"] = residual / n
    coherent = residual < COHERENCE_THRESHOLD and all(o["delta"] < COHERENCE_THRESHOLD for o in outcomes)
    return {
        "observable": {
            "total_bone_length": observable_total,
            "intra_bone_length": intra,
            "crossing_bone_length": cross,
            "crossing_count": len(crossing),
            "residual_vs_whole": residual,
            "coherent": coherent,
        },
        "matchedWholeSystem": coherent,
    }


def mesh_consensus(outcomes, nexus: OroboroNexus):
    """Isolate empty/degraded chunks, keep the rest in consensus.

    Mirrors OroboroRelayApp.swift L171-172: 'Isolating degraded nodes.
    Mesh consensus active.' Empty chunks are isolated; they do not veto
    recombination of chunks that contain joints.
    """
    isolated = []
    active = []
    for o in outcomes:
        if o["localOutcome"]["joint_count"] == 0:
            o["localOutcome"]["isolated"] = True
            isolated.append(o["sectorId"])
            nexus.metrics["isolations"] += 1
            if o["sectorId"] in nexus.registry:
                nexus.registry[o["sectorId"]]["isolated"] = True
        else:
            active.append(o)
    return {"isolated": isolated, "active_chunks": [o["sectorId"] for o in active]}


def movement_layer(prev_frame, frame):
    """Optional correlation layer, in the spirit of Epic Universe pipeline
    layer 5 (movement / stillness) — docs/Epic_Universe_Correlation_Pipeline.md
    L17-24. Uses only the placeholder frames, not video.
    """
    if prev_frame is None:
        return {"has_prior": False, "mean_joint_travel": 0.0, "still": True}
    prev = {(s["id"], j): xyz for s in prev_frame["skeletons"] for j, xyz in s["joints"].items()}
    travels = []
    for s in frame["skeletons"]:
        for j, xyz in s["joints"].items():
            key = (s["id"], j)
            if key in prev:
                travels.append(dist(prev[key], xyz))
    mean = sum(travels) / len(travels) if travels else 0.0
    return {"has_prior": True, "mean_joint_travel": mean, "still": mean < 0.5, "joint_comparisons": len(travels)}


@dataclass
class Pipeline:
    nexus: OroboroNexus = field(default_factory=OroboroNexus)
    transcriber: OroboroTranscriber = field(default_factory=OroboroTranscriber)
    levy: OroboroLevy = None
    telemetry: list = field(default_factory=list)

    def __post_init__(self):
        if self.levy is None:
            self.levy = OroboroLevy(self.transcriber)
        self.nexus.subscribe(lambda e, p: self.telemetry.append((e, p)))

    def boot_experience(self, record):
        # oroboro-os/oroboro L97-100
        self.nexus.register("experience:avalanche-1028", record)
        self.transcriber.ingest(
            "October 28 Avalanche vs Devils — Iron Flame night, EXECUTION_LOOP",
            source="experience",
        )
        self.levy.assess("Avalanche 10/28 experience", weight=record.get("weight", 8))

    def run_frame(self, frame, bones, grid: ChunkGrid, prev_frame=None):
        whole = whole_system_metrics(frame, bones)
        buckets = assign_joints_to_chunks(frame, grid)

        # Register each chunk's reduced local state, then process independently
        outcomes = []
        for cid in grid.all_ids():
            local = buckets.get(cid, [])
            pts = [j["xyz"] for j in local]
            self.nexus.register(cid, {
                "joint_count": len(local),
                "centroid": centroid(pts),
                "isolated": False,
            })
        for cid in grid.all_ids():
            outcomes.append(process_independent(cid, buckets.get(cid, []), bones, self.nexus))

        consensus = mesh_consensus(outcomes, self.nexus)
        crossing = crossing_bone_lengths(frame, bones, grid)
        combined = recombine(outcomes, crossing, whole)
        self.nexus.metrics["reconciliations"] += 1
        self.nexus.metrics["deltas"] += sum(1 for o in outcomes if o["delta"] > 0)

        move = movement_layer(prev_frame, frame)
        if not combined["matchedWholeSystem"]:
            self.levy.assess("chunk/whole residual exceeded threshold", weight=10, critical=True)
            self.transcriber.ingest("ALERT: recombine did not match whole-system processing", critical=True)
        else:
            self.transcriber.ingest(
                f"Delta reconciliation complete. residual={combined['observable']['residual_vs_whole']:.6f}"
            )

        return {
            "whole": whole,
            "outcomes": outcomes,
            "consensus": consensus,
            "crossing": crossing,
            "recombined": combined,
            "movement": move,
        }


def load_example(path: Path):
    data = json.loads(Path(path).read_text())
    if "EXAMPLE DATA ONLY" not in data.get("_warning", ""):
        raise ValueError("Refusing to load a joint file that is not clearly labeled as example data.")
    return data


def render_svg(frame, bones, grid: ChunkGrid, out_path: Path, title):
    """2D top-down wireframe (x, z) in Track-Generator colors. Not Three.js,
    but the same cyan wireframe styling from L49-53.
    """
    scale = 4
    pad = 20
    w = int(grid.width * scale + pad * 2)
    h = int(grid.length * scale + pad * 2)

    def xy(x, z):
        return pad + x * scale, pad + z * scale

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:#0b1020">',
        f'<title>{title}</title>',
        '<style>text{font-family:sans-serif;font-size:10px;fill:#9ad}</style>',
        f'<text x="{pad}" y="14">EXAMPLE DATA ONLY — not game footage. '
        f'Wireframe color {WIREFRAME_COLOR} opacity {WIREFRAME_OPACITY} '
        f'(Track-Generator L49-53). Chunk grid is NEW.</text>',
    ]
    # Chunk blocks
    sx, sz = grid.cell_size()
    for iz in range(grid.nz):
        for ix in range(grid.nx):
            x, z, cw, ch = grid.origin(ix, iz)
            px, pz = xy(x, z)
            parts.append(
                f'<rect x="{px:.1f}" y="{pz:.1f}" width="{cw*scale:.1f}" height="{ch*scale:.1f}" '
                f'fill="rgba(0,243,255,0.04)" stroke="rgba(0,243,255,0.25)" stroke-dasharray="4 3"/>'
            )
            parts.append(f'<text x="{px+4:.1f}" y="{pz+12:.1f}">{grid.chunk_id(ix, iz)}</text>')

    for skel in frame["skeletons"]:
        joints = skel["joints"]
        for a, b in bones:
            if a not in joints or b not in joints:
                continue
            x1, y1 = xy(joints[a][0], joints[a][2])
            x2, y2 = xy(joints[b][0], joints[b][2])
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{WIREFRAME_COLOR}" stroke-opacity="{WIREFRAME_OPACITY}" stroke-width="2"/>'
            )
        for name, xyz in joints.items():
            x, y = xy(xyz[0], xyz[2])
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{WIREFRAME_COLOR}" '
                f'fill-opacity="{WIREFRAME_OPACITY}"/>'
            )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts))
    return out_path


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Oroboro skeletal chunking prototype (example data only)")
    parser.add_argument("--joints", default=str(here / "example_joints.json"))
    parser.add_argument("--nx", type=int, default=4, help="chunk columns along width (x)")
    parser.add_argument("--nz", type=int, default=3, help="chunk rows along length (z)")
    parser.add_argument("--svg", default=str(here / "wireframe_preview.svg"))
    args = parser.parse_args()

    data = load_example(args.joints)
    space = data["space"]
    grid = ChunkGrid(width=space["width"], length=space["length"], nx=args.nx, nz=args.nz)
    pipe = Pipeline()
    pipe.boot_experience(data["experience_record"])

    prev = None
    reports = []
    for frame in data["frames"]:
        result = pipe.run_frame(frame, data["bones"], grid, prev_frame=prev)
        reports.append({"t": frame["t"], **{k: result[k] for k in ("whole", "consensus", "recombined", "movement")}})
        prev = frame
        print(f"t={frame['t']}: matched={result['recombined']['matchedWholeSystem']} "
              f"residual={result['recombined']['observable']['residual_vs_whole']:.6f} "
              f"crossing={result['recombined']['observable']['crossing_count']} "
              f"isolated={len(result['consensus']['isolated'])} "
              f"move={result['movement']['mean_joint_travel']:.3f}")

    render_svg(data["frames"][0], data["bones"], grid, Path(args.svg),
               "Example wireframe in new chunk grid")
    summary = {
        "warning": data["_warning"],
        "levy_total": pipe.levy.total_weight,
        "nexus_metrics": pipe.nexus.metrics,
        "chronicle_count": len(pipe.transcriber.chronicles),
        "frames": [
            {
                "t": r["t"],
                "matchedWholeSystem": r["recombined"]["matchedWholeSystem"],
                "residual_vs_whole": r["recombined"]["observable"]["residual_vs_whole"],
                "total_bone_length": r["recombined"]["observable"]["total_bone_length"],
                "whole_total": r["whole"]["total_bone_length"],
                "crossing_count": r["recombined"]["observable"]["crossing_count"],
                "isolated_chunks": r["consensus"]["isolated"],
                "movement": r["movement"],
            }
            for r in reports
        ],
        "svg": args.svg,
    }
    out = here / "run_report.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
