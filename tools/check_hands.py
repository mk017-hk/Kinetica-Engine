"""Check fitted hands against saved native77 observations, in original image pixels.

Use after check_preview.py --native. These are the pose model's observations,
so the error measures fit to that model, not independent ground truth.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def angles_outside(angles):
    a = np.asarray(angles)
    require(a.shape == (3,) and np.isfinite(a).all(), "Malformed wrist angles")
    return bool(((a < [-65.001, -35.001, -85.001]) | (a > [75.001, 20.001, 85.001])).any())


def check(directory, motion):
    samples = json.loads(Path(motion).read_text())["frames"]
    src = {s["frame"]: s for s in samples if "joints_upright_m" in s or s["camera"]["calibrated"]}
    totals = {}
    for side, joint in [("left", 14), ("right", 42)]:
        remaining = set(src)
        lengths, errors, times = [], [], []
        outside = tracked = 0
        with (Path(directory) / "frames.jsonl").open() as records:
            for line in records:
                row = json.loads(line)
                frame = row["frame"]
                pose = row.get("motion", row)
                if frame not in src:
                    require("hands" not in pose, f"Hands without placement at {frame}")
                    continue
                require(frame in remaining, f"Repeated frame {frame}")
                remaining.remove(frame)
                tag = f"{side} hand at {frame}"
                h = pose["hands"][side]
                require(h["mode"] in ("tracked", "estimated"), tag)
                require(0 <= h["blend"] <= 1 and not angles_outside(h["wrist_deg"]), tag)
                outside += angles_outside(h["native_deg"])
                times.append(h["fit_ms"])
                points = np.asarray(h["joints_m"], float)
                require(points.shape == (20, 3) and np.isfinite(points).all(), tag)
                wrist = np.asarray(pose["rig_local_m"][9 if side == "left" else 13])
                chain = np.concatenate([np.tile(wrist, (5, 1, 1)), points.reshape(5, 4, 3)], axis=1)
                lengths.append(np.linalg.norm(np.diff(chain, axis=1), axis=-1))
                sample = src[frame]
                obs = np.asarray(sample["observations_px_score"])
                select = [joint + 1 + 5 * digit + k for digit in range(5) for k in range(4)]
                target = obs[select, :2]
                # The radius gate excludes distant outliers. Recheck the accepted set within its logged span.
                distances = np.linalg.norm(target - obs[joint, :2], axis=1)
                valid = (obs[select, 2] >= .55) & (obs[joint, 2] >= .55)
                valid &= distances <= h["span_px"] + 1e-5
                require(valid.sum() == h["valid"], f"Observation count at {tag}")
                xy = np.asarray([h["before_xy"], h["after_xy"]])
                require(xy.shape == (2, 20, 2) and np.isfinite(xy).all(), tag)
                if valid.any():
                    err = np.linalg.norm(xy[:, valid] - target[valid], axis=-1)
                    require(np.allclose(err.mean(1), [h["before_px"],h["after_px"]], atol=1e-5), tag)
                if h["mode"] == "tracked":
                    require(valid.sum() >= 12 and h["span_px"] >= 35 and
                            (valid.reshape(5, 4).sum(1) >= 3).sum() >= 3, f"Insufficient landmarks at {tag}")
                    tracked += 1
                    errors.append(err)
        require(not remaining and lengths, "Missing hand frames")
        drift = float(np.ptp(lengths, axis=0).max())
        require(drift < 1e-5 and np.min(lengths) > .003, "Finger bone length changed or collapsed")
        totals[side] = dict(frames=len(lengths), tracked=tracked, estimated=len(lengths)-tracked,
                            native_outside=outside, max_link_drift_m=drift, mean_fit_ms=float(np.mean(times)),
                            mean_px_before_after=np.concatenate(errors, axis=1).mean(1).tolist() if errors else None)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--motion", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.motion), indent=2))
