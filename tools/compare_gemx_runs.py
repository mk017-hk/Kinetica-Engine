#!/usr/bin/env python3
"""Compare two GEM-X results (motion.json) for the same clip and player.

Use it to check that a faster way of running GEM-X gives the same motion,
for example the Apple GPU against the CPU:

  python tools/kinetica_gemx.py VIDEO FRAMES cpu.json  --seed ... --device cpu
  python tools/kinetica_gemx.py VIDEO FRAMES mps.json  --seed ... --device mps
  python tools/compare_gemx_runs.py cpu.json mps.json

It prints how far apart the 2D keypoints (pixels) and the 3D joints
(millimetres) are: the middle value, the 95th percentile and the worst.
With --max-median-mm it fails (exit 1) when the upright joints differ by
more than that in the middle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = (("observations_px_score", "px"), ("joints_cam_m", "mm"), ("joints_upright_m", "mm"))


def frames(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if "frames" not in data or "joint_names" not in data:
        raise SystemExit(f"{path} is not a motion.json from tools/kinetica_gemx.py")
    return data["joint_names"], {f["frame"]: f for f in data["frames"]}


def differences(a: dict, b: dict) -> dict:
    """Per key, every per-joint distance over the frames both files have."""
    shared = sorted(set(a) & set(b))
    out = {}
    for key, unit in KEYS:
        values = []
        for frame in shared:
            if key not in a[frame] or key not in b[frame]:
                continue
            x = np.asarray(a[frame][key], float)
            y = np.asarray(b[frame][key], float)
            if unit == "px":
                values.append(np.linalg.norm(x[:, :2] - y[:, :2], axis=1))
            else:
                values.append(np.linalg.norm(x - y, axis=1) * 1000.0)
        if values:
            out[key] = np.concatenate(values)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("--max-median-mm", type=float, help="fail if upright joints differ more than this (median)")
    args = parser.parse_args(argv)

    names_a, a = frames(args.reference)
    names_b, b = frames(args.other)
    if names_a != names_b:
        print("The two files use different joints", file=sys.stderr)
        return 1
    if set(a) != set(b):
        print(f"The two files cover different frames ({len(a)} and {len(b)}); "
              "run both on the same clip, player and range", file=sys.stderr)
        return 1
    found = differences(a, b)
    print(f"{len(a)} frames, {len(names_a)} joints")
    for key, unit in KEYS:
        if key in found:
            d = found[key]
            print(f"{key:22s} median {np.median(d):8.2f}  95% {np.percentile(d, 95):8.2f}  "
                  f"worst {d.max():8.2f} {unit}")
    if args.max_median_mm is not None:
        upright = found.get("joints_upright_m")
        if upright is None:
            print("No upright joints to check", file=sys.stderr)
            return 1
        if np.median(upright) > args.max_median_mm:
            print(f"FAIL: upright joints differ by {np.median(upright):.2f} mm in the middle "
                  f"(limit {args.max_median_mm} mm)")
            return 1
        print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
