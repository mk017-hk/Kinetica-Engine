#!/usr/bin/env python3
"""Choose representative segments from a long match, using a survey CSV.

A full match cannot be processed interactively, so the workflow is:

  1. Survey the whole game cheaply, sampling one frame every few seconds:

       ./build/bin/kinetica_overlay match.mp4 --no-video --stride 150 \\
           --csv survey.csv \\
           --detector models/yolox_tiny_coco.onnx \\
           --pose models/rtmpose_t_body7_256x192.onnx

  2. Pick segments from that profile:

       python3 tools/pick_segments.py survey.csv --video match.mp4 --cut

Segments are chosen to cover the cases that stress different parts of the
pipeline, not simply the busiest moments.

Nothing here writes into the repository: cut clips go to --out-dir, which
should stay outside version control (video is gitignored).
"""

from __future__ import annotations

import argparse
import csv as csvmod
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sample:
    frame: int
    seconds: float
    detections: int
    tracked: int


@dataclass
class Window:
    start_s: float
    end_s: float
    mean: float
    stdev: float
    peak: int

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


def read_survey(path: Path) -> list[Sample]:
    out: list[Sample] = []
    with path.open(newline="") as fh:
        for row in csvmod.DictReader(fh):
            try:
                out.append(Sample(int(row["frame"]), float(row["seconds"]),
                                  int(row["detections"]), int(row["tracked"])))
            except (KeyError, ValueError):
                continue
    if not out:
        raise SystemExit(f"No usable rows in {path}")
    return out


def build_windows(samples: list[Sample], window_s: float) -> list[Window]:
    """Sliding windows over the survey, one per sample start."""
    windows: list[Window] = []
    n = len(samples)
    for i in range(n):
        start = samples[i].seconds
        chunk = [s for s in samples[i:] if s.seconds < start + window_s]
        if len(chunk) < 2:
            continue
        counts = [s.detections for s in chunk]
        windows.append(Window(
            start_s=start,
            end_s=chunk[-1].seconds,
            mean=statistics.fmean(counts),
            stdev=statistics.pstdev(counts) if len(counts) > 1 else 0.0,
            peak=max(counts),
        ))
    return windows


def non_overlapping(cands: list[Window], want: int, chosen: list[Window],
                    gap_s: float) -> list[Window]:
    """Greedily take the best candidates that do not collide with each other."""
    picked: list[Window] = []
    for w in cands:
        if len(picked) >= want:
            break
        clash = any(not (w.end_s + gap_s < o.start_s or w.start_s - gap_s > o.end_s)
                    for o in chosen + picked)
        if not clash:
            picked.append(w)
    return picked


def select(samples: list[Sample], window_s: float, per_category: int) -> dict[str, list[Window]]:
    windows = build_windows(samples, window_s)
    if not windows:
        raise SystemExit("Survey too short for the requested window length")

    active = [w for w in windows if w.mean >= 2.0]
    if not active:
        print("  ! No window averaged >=2 detections. Is the detector configured right?",
              file=sys.stderr)
        active = windows

    chosen: dict[str, list[Window]] = {}
    taken: list[Window] = []
    gap = window_s

    # Crowded play: most bodies in frame. Hardest case for tracking and the
    # most likely to produce ID switches.
    cands = sorted(active, key=lambda w: -w.mean)
    chosen["crowded"] = non_overlapping(cands, per_category, taken, gap)
    taken += chosen["crowded"]

    # Changing scenes: large swings in count, i.e. camera cuts, pans, players
    # entering and leaving. Stresses track persistence.
    cands = sorted(active, key=lambda w: -w.stdev)
    chosen["variable"] = non_overlapping(cands, per_category, taken, gap)
    taken += chosen["variable"]

    # Steady, moderately populated play: the cleanest material for hand
    # labelling and for pitch-line camera calibration.
    steady = [w for w in active if w.mean >= 4.0]
    cands = sorted(steady or active, key=lambda w: (w.stdev, -w.mean))
    chosen["steady"] = non_overlapping(cands, per_category, taken, gap)
    taken += chosen["steady"]

    # Sparse but non-empty: few players, good for a clean tracking baseline.
    sparse = [w for w in active if 1.0 <= w.mean <= 5.0]
    cands = sorted(sparse or active, key=lambda w: w.mean)
    chosen["sparse"] = non_overlapping(cands, per_category, taken, gap)

    return chosen


def hhmmss(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def cut(video: Path, w: Window, out: Path, duration: float, reencode: bool) -> bool:
    """Extract one segment with ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{w.start_s:.2f}", "-i", str(video),
           "-t", f"{duration:.2f}"]
    if reencode:
        # Re-encode so the clip starts on a real keyframe; copy mode can
        # otherwise begin with undecodable frames.
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an"]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(out))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"    ffmpeg failed: {res.stderr.strip()[:200]}", file=sys.stderr)
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("survey", type=Path, help="CSV written by kinetica_overlay --csv")
    ap.add_argument("--video", type=Path, help="source video, required with --cut")
    ap.add_argument("--window", type=float, default=15.0,
                    help="segment length in seconds (default 15)")
    ap.add_argument("--per-category", type=int, default=2,
                    help="segments per category (default 2)")
    ap.add_argument("--out-dir", type=Path, default=Path("segments"),
                    help="where to write cut clips (default ./segments)")
    ap.add_argument("--cut", action="store_true", help="actually extract the clips")
    ap.add_argument("--no-reencode", action="store_true",
                    help="stream-copy instead of re-encoding (faster, less exact)")
    args = ap.parse_args()

    if not args.survey.exists():
        print(f"Survey not found: {args.survey}", file=sys.stderr)
        return 1

    samples = read_survey(args.survey)
    span = samples[-1].seconds - samples[0].seconds
    counts = [s.detections for s in samples]

    print(f"\nSurvey: {len(samples)} samples over {hhmmss(span)} "
          f"({args.survey})")
    print(f"  detections/frame  mean {statistics.fmean(counts):.1f}  "
          f"peak {max(counts)}  min {min(counts)}")

    empty = sum(1 for c in counts if c == 0)
    if empty:
        print(f"  {empty} of {len(samples)} samples had zero detections "
              f"({100*empty/len(samples):.0f}%) — half-time, replays or crowd shots")

    chosen = select(samples, args.window, args.per_category)

    blurb = {
        "crowded":  "most players in frame — hardest tracking case",
        "variable": "biggest changes in count — cuts, pans, substitutions",
        "steady":   "stable play — best for hand labelling and pitch calibration",
        "sparse":   "few players — clean tracking baseline",
    }

    if args.cut:
        if not args.video:
            print("--cut requires --video", file=sys.stderr)
            return 1
        if not args.video.exists():
            print(f"Video not found: {args.video}", file=sys.stderr)
            return 1
        if not shutil.which("ffmpeg"):
            print("ffmpeg not found on PATH", file=sys.stderr)
            return 1
        args.out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0
    for name, wins in chosen.items():
        if not wins:
            continue
        print(f"\n  {name} — {blurb[name]}")
        for i, w in enumerate(wins):
            total += 1
            print(f"    {hhmmss(w.start_s)}  mean {w.mean:4.1f}  "
                  f"peak {w.peak:3d}  sd {w.stdev:4.1f}")
            if args.cut:
                out = args.out_dir / f"{name}_{i+1}_{int(w.start_s)}s.mp4"
                if cut(args.video, w, out, args.window, not args.no_reencode):
                    size = out.stat().st_size / 1e6
                    print(f"      -> {out}  ({size:.1f} MB)")
                    written += 1

    print(f"\n{total} segments selected"
          + (f", {written} written to {args.out_dir}" if args.cut else
             "\n(re-run with --cut --video <file> to extract them)"))

    if not args.cut:
        print("\nSuggested next step:")
        print(f"  python3 {sys.argv[0]} {args.survey} --video <match.mp4> --cut")
    return 0


if __name__ == "__main__":
    sys.exit(main())
