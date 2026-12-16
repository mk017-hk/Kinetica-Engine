#!/usr/bin/env python3
"""Decode the preview and check each frame's measurement contract."""

import argparse
import json
import math
from pathlib import Path
import statistics

import cv2
import numpy as np
from rig import native


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(directory, motion=None):
    expected = {}
    upright = {}
    body_only = None
    rig_samples = []
    if motion is not None:
        document = json.loads(motion.read_text(encoding="utf-8"))
        samples = document["frames"]
        body_only = document.get("body_only", False)
        if body_only:
            from rig.skin import SOURCE
            native.validate_layout(document)
            upright = {s["frame"]: np.asarray(s["joints_upright_m"])[SOURCE] for s in samples}
        record_path = directory / "motion_record.json"
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            source, _ = native.read_record(record)
            require(source == document, "Motion record changed the input")
        expected = {sample["frame"]: sample["camera"]["calibrated"] for sample in samples}
        require(expected and len(expected) == len(samples), "Empty or duplicate motion frames")
    placed = 0
    cap = cv2.VideoCapture(str(directory / "preview.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    require(cap.isOpened() and fps > 0, "Missing or undecodable preview.mp4")
    counts = dict(frames=0, calibrated=0, populated=0, lifts=0, speeds=0)
    cuts, errors, offsets = [], [], []
    previous = None
    with (directory / "frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            frame = row["frame"]
            ok, image = cap.read()
            require(ok and image is not None, f"Missing decoded frame {frame}")
            require(abs(row["time_s"] - frame / fps) < 0.5 / fps,
                    f"Timestamp mismatch at {frame}")
            if previous is not None:
                require(frame == previous["frame"] + 1, f"Frame gap at {frame}")
            pose = row.get("motion", row)
            if "rig_local_m" in pose or "rig" in pose:
                require(pose["rig"] in ("c1", "c2"), "Unknown rig mode")
                rig_samples.append((pose["rig"], pose["rig_local_m"]))
            if body_only is None:
                body_only = row.get("body_only", False)
            require(body_only == row.get("body_only", False), f"Mixed playback modes at {frame}")
            if body_only:
                require(not row["calibrated"] and not {"camera", "players", "speed", "motion"} & row.keys(),
                        f"Body-only frame has pitch data at {frame}")
                joints = np.asarray(row["joints_body_m"])
                require(joints.shape == (22, 3) and np.isfinite(joints).all(), f"Bad joints at {frame}")
                # Native playback rebuilds the joints from GEM-X's rotations,
                # so they agree with the saved ones to its 1 mm gate, not bit for bit.
                native_row = row.get("native")
                if native_row is not None:
                    require(0 <= native_row["check_vs_saved_mm"] <= 1.0, f"Native joints off by more than 1 mm at {frame}")
                    counts["native"] = counts.get("native", 0) + 1
                if motion is not None:
                    require(expected.pop(frame, None) is False and
                            np.allclose(joints, upright[frame], atol=1e-3 if native_row else 1e-6, rtol=0),
                            f"Body mismatch at {frame}")
                counts["frames"] += 1
                counts["populated"] += 1
                previous = row
                continue
            if row["cut"]:
                cuts.append(frame)
            if "camera_source" in row:
                method = row["camera_source"]
                flow = row.get("grass_flow")
                require(method in ("direct", "line_tracked", "grass_tracked", "refused")
                        and (method == "refused") != row["calibrated"],
                        f"Incorrect camera provenance at {frame}")
                if method == "grass_tracked":
                    require(flow and flow["inliers"] >= 16 and 0 <= flow["mean_error_px"] <= 1.5
                            and not row["cut"] and row["continued"] == (flow["gap_frames"] == 0),
                            f"Invalid grass tracking at {frame}")
                if row["calibrated"]:
                    require((method != "direct" or not row["continued"])
                            and (method != "line_tracked" or row["continued"]),
                            f"Incorrect camera continuation at {frame}")
                else:
                    require("camera" not in row, f"Refused frame contains a camera at {frame}")
            if row["continued"]:
                require(previous and previous["calibrated"] and row["calibrated"]
                        and not row["cut"] and previous["segment"] == row["segment"],
                        f"Invalid continuation at {frame}")
            if motion is not None:
                require(("motion" in row) == (frame in expected), f"Motion coverage at {frame}")
                if frame in expected:
                    body = row["motion"]
                    require(body["placed"] == expected.pop(frame) == row["calibrated"],
                            f"Incorrect body placement at {frame}")
                    if body["placed"]:
                        joints = body["kinetica22_xyz_m"]
                        require(len(joints) == 22 and all(len(j) == 3 and all(
                            math.isfinite(v) for v in j) for j in joints),
                            f"Invalid motion joints at {frame}")
                        placed += 1
                    else:
                        require("kinetica22_xyz_m" not in body, f"Uncalibrated body at {frame}")
            players = row["players"]
            if not row["calibrated"]:
                require(not players and row.get("reason"), f"Invalid refusal at {frame}")
            ids = {p["id"] for p in players}
            require(len(ids) == len(players), f"Duplicate local IDs at {frame}")
            require(row["focus"] is None or row["focus"] in ids, f"Missing focus at {frame}")
            for p in players:
                require(p["from_feet"] and 1.30 <= p["span_m"] <= 2.30,
                        f"Invalid contact or span at {frame}")
                require(abs(p["x_m"]) <= 52.5 and abs(p["y_m"]) <= 34,
                        f"Position outside the pitch at {frame}")
                joints = p["coco17_xyz_m_score"]
                require(len(joints) == 17 and all(math.isfinite(v) for j in joints if j for v in j),
                        f"Invalid COCO joints at {frame}")
                ankles = [j[2] for j in joints[15:] if j]
                require(ankles and abs(min(ankles)) < 1e-4, f"Ungrounded ankles at {frame}")
                offsets.append(abs(min(ankles)))
                error = p["max_reprojection_px"]
                require(0 <= error <= 6, f"Reprojection outside the gate at {frame}")
                errors.append(error)
                if p["speed_m_s"] is not None:
                    require(row["continued"] and 0 <= p["speed_m_s"] <= 13.001,
                            f"Unusable speed at {frame}")
                    counts["speeds"] += 1
            counts["frames"] += 1
            counts["calibrated"] += row["calibrated"]
            counts["populated"] += bool(players)
            counts["lifts"] += len(players)
            previous = row
    require(not cap.read()[0], "More decoded frames than measurements")
    cap.release()
    if rig_samples:
        from rig.skin import PARENTS
        modes, positions = zip(*rig_samples)
        p = np.array(positions)
        require(len(set(modes)) == 1 and p.shape == (len(positions), 22, 3) and np.isfinite(p).all(),
                "Inconsistent rig output")
        require(len(p) == (counts["frames"] if body_only else placed if motion else len(p)),
                "Incomplete rig playback")
        bones = p[:, 1:] - p[:, PARENTS[1:]]
        lengths = np.linalg.norm(bones, axis=2)
        require(np.min(lengths) > 0 and np.max(np.ptp(lengths, axis=0)) < 1e-6, "Bone length changed")
        if modes[0] == "c2":
            directions = bones / lengths[:, :, None]
            for j in (8, 12, 15, 19):
                cosine = np.sum(directions[:, j-1] * directions[:, j], axis=1)
                limit = 150 if j < 15 else 155
                require(np.min(cosine) >= math.cos(math.radians(limit)) - 1e-6,
                        f"Joint {j} exceeds flexion limit")
        counts["rig_frames"] = len(p)
    if body_only:
        require(counts["frames"] and not expected, "Missing body frames")
        return dict(**counts, fps=fps, body_only=True)
    require(errors, "No lifted poses")
    if motion is not None:
        require(not expected and placed, "Missing motion frames or no placed body")
        counts["placed_bodies"] = placed
    return dict(**counts, fps=fps, cuts=cuts, max_lower_ankle_offset_m=max(offsets),
                median_worst_joint_error_px=statistics.median(errors),
                worst_joint_error_px=max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--motion", type=Path, help="also check motion coverage and the 22 joints")
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.motion), indent=2))
