"""Compare C2's estimated bone twist with GEM-X's native rotations (C3).

Reads the frames.jsonl of one `kinetica_preview --pose native --player-model`
run, which logs both the native rotations (`native`) and the player rig's
bone rotations (`rig_rotations_wxyz`, `rig_local_m`) for the same frames.
Since C4 that rig is the native transfer ("native"), so the table checks
that twist survived the transfer; rows from older runs say "c2". The keys
still say c2 for compatibility; "rig" in the report names the source:

    python3 tools/compare_native.py OUT/frames.jsonl report.json

For each bone, both sources' twist about the bone since the first frame,
relative to its parent bone (Hips: relative to the upright axes, i.e. the
body's heading), is measured the same way: the bone's frame is carried from frame 0 by the
shortest swing onto the new bone direction, and what remains is turning
about the bone. Bind conventions cancel, so the two tracks are comparable.
"Neck->Head" is the Neck joint's twist about the neck link (SOMA Neck1 to
Head), i.e. neck twist, not head roll. The head itself is measured
separately as "Head (about head-up)": the Head joint's rotation relative to
the chest, about an explicit head axis. Native uses Head to HeadEnd; C2,
which has no head-end joint, uses its Head frame's model up axis (glTF +Y,
which the rig refuses to load otherwise) carried by the logged rotation.

Also reported: frame-to-frame angular jumps of the same parent-relative frames, twist reversals and link
length change, with distributions and the worst frame IDs. Only NumPy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig import native  # noqa: E402

# Kinetica's 22 joints and the SOMA joint each is read from (BodyMotionLifter).
KINETICA = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm",
            "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg",
            "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
SOMA_OF = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Head", "LeftShoulder", "LeftArm", "LeftForeArm",
           "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftLeg", "LeftShin",
           "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase"]
# Bone (joint whose rotation drives it, child that ends it), by Kinetica name.
BONES = [("Hips", "Spine"), ("Spine2", "Neck"), ("Neck", "Head"),
         ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"),
         ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"),
         ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("LeftFoot", "LeftToeBase"),
         ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"), ("RightFoot", "RightToeBase")]
PARENT = {"Spine2": "Spine1", "Neck": "Spine2", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm",
          "RightArm": "RightShoulder", "RightForeArm": "RightArm", "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg",
          "LeftFoot": "LeftLeg", "RightUpLeg": "Hips", "RightLeg": "RightUpLeg", "RightFoot": "RightLeg"}
MODEL_UP = np.array([0.0, 1.0, 0.0])   # the C2 player model's rest up axis (glTF +Y)
HEAD = "Head (about head-up)"
REVERSAL_DEG = 5.0   # a twist reversal: velocity changes sign, both sides faster than this per frame


def matrices(wxyz):
    q = np.asarray(wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def swing(a, b):
    """Shortest rotation taking unit a onto unit b (stacks)."""
    v = np.cross(a, b)
    c = np.sum(a * b, -1)[..., None, None]
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    k[..., 1, 0], k[..., 2, 0], k[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    if np.any(c < -0.999):
        raise ValueError("A bone turned almost exactly end over end; twist is undefined there")
    return np.eye(3) + k + (k @ k) / (1 + c)


def twist_track(frames, directions):
    """Signed twist (degrees) about the bone since frame 0, unwrapped over time."""
    d = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    carried = swing(np.broadcast_to(d[0], d.shape), d) @ frames[0]
    residual = frames @ np.swapaxes(carried, -1, -2)          # rotation about d_t
    axis_part = np.stack([residual[:, 2, 1] - residual[:, 1, 2], residual[:, 0, 2] - residual[:, 2, 0],
                          residual[:, 1, 0] - residual[:, 0, 1]], -1) / 2
    sin = np.sum(axis_part * d, -1)
    cos = (np.trace(residual, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.unwrap(np.arctan2(sin, cos)))


def jumps(frames):
    """Angle (degrees) each bone frame turns between consecutive frames."""
    return native.rotation_angle_deg(frames[:-1], frames[1:])


def reversals(track):
    v = np.diff(track)
    flips = (np.sign(v[1:]) != np.sign(v[:-1])) & (np.abs(v[1:]) > REVERSAL_DEG) & (np.abs(v[:-1]) > REVERSAL_DEG)
    return np.nonzero(flips)[0] + 1


def summary(values, frame_ids):
    values = np.abs(np.asarray(values))
    worst = int(np.argmax(values))
    return {"median": round(float(np.median(values)), 3), "p95": round(float(np.percentile(values, 95)), 3),
            "max": round(float(values[worst]), 3), "worst_frame": int(frame_ids[worst])}


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any("native" not in r or "rig_rotations_wxyz" not in r for r in rows):
        raise ValueError("Every frame needs both native rotations and C2 rig rotations: run "
                         "kinetica_preview with --pose native and --player-model")
    return rows


def compare(rows):
    ids = np.array([r["frame"] for r in rows])
    public = {n: i + 1 for i, n in enumerate(native.NAMES)}
    k = {n: i for i, n in enumerate(KINETICA)}
    n_rot = matrices([r["native"]["upright_wxyz"] for r in rows])          # T, 78, 3, 3
    n_pos = np.array([r["native"]["upright_m"] for r in rows])
    c_rot = matrices([r["rig_rotations_wxyz"] for r in rows])              # T, 22, 3, 3
    c_pos = np.array([r["rig_local_m"] for r in rows])
    bones = {}
    worst_frames = {}
    for joint, child in BONES + [(HEAD, None)]:
        if joint == HEAD:
            # The head about its own up axis, relative to the chest (Spine2).
            nj, nc = public["Head"], public["HeadEnd"]
            n_frame, c_frame = n_rot[:, nj], c_rot[:, k["Head"]]
            n_dir = n_pos[:, nc] - n_pos[:, nj]
            c_dir = c_frame @ MODEL_UP
            parent_n, parent_c = public[SOMA_OF[k["Spine2"]]], k["Spine2"]
            n_len = c_len = None
        else:
            nj, nc = public[SOMA_OF[k[joint]]], public[SOMA_OF[k[child]]]
            n_frame, c_frame = n_rot[:, nj], c_rot[:, k[joint]]
            n_dir, c_dir = n_pos[:, nc] - n_pos[:, nj], c_pos[:, k[child]] - c_pos[:, k[joint]]
            n_len = np.linalg.norm(n_dir, axis=-1)
            c_len = np.linalg.norm(c_dir, axis=-1)
            parent_n = parent_c = None
            if joint != "Hips":
                parent_n, parent_c = public[SOMA_OF[k[PARENT[joint]]]], k[PARENT[joint]]
        if parent_n is not None:
            # Twist relative to the parent bone, so turning the whole body
            # (or the upper arm, for the forearm) does not count as twist.
            np_, cp = parent_n, parent_c
            n_frame = np.swapaxes(n_rot[:, np_], -1, -2) @ n_frame
            c_frame = np.swapaxes(c_rot[:, cp], -1, -2) @ c_frame
            n_dir = (np.swapaxes(n_rot[:, np_], -1, -2) @ n_dir[..., None])[..., 0]
            c_dir = (np.swapaxes(c_rot[:, cp], -1, -2) @ c_dir[..., None])[..., 0]
        native_twist = twist_track(n_frame, n_dir)
        c2_twist = twist_track(c_frame, c_dir)
        difference = c2_twist - native_twist
        name = joint if child is None else f"{joint}->{child}"
        bones[name] = {
            "native_twist_range_deg": round(float(np.ptp(native_twist)), 2),
            "c2_twist_range_deg": round(float(np.ptp(c2_twist)), 2),
            "c2_minus_native_twist_deg": summary(difference - difference[0], ids),
            "native_jump_deg": summary(jumps(n_frame), ids[1:]),
            "c2_jump_deg": summary(jumps(c_frame), ids[1:]),
            "native_twist_reversal_frames": [int(ids[i]) for i in reversals(native_twist)],
            "c2_twist_reversal_frames": [int(ids[i]) for i in reversals(c2_twist)],
        }
        if n_len is not None:
            bones[name]["native_length_change_mm"] = round(float(np.ptp(n_len) * 1000), 4)
            bones[name]["c2_length_change_mm"] = round(float(np.ptp(c_len) * 1000), 4)
        if joint == "Neck":
            bones[name]["note"] = "neck twist about the neck link, not head roll"
        worst_frames[name] = bones[name]["c2_minus_native_twist_deg"]["worst_frame"]
    rigs = {r.get("rig", "c2") for r in rows}
    if len(rigs) != 1:
        raise ValueError("Every frame must come from the same rig")
    return {"rig": rigs.pop(), "frames": [int(ids[0]), int(ids[-1])], "count": len(ids), "bones": bones,
            "native_check_vs_saved_mm_max": float(max(r["native"]["check_vs_saved_mm"] for r in rows)),
            "worst_twist_difference_frames": worst_frames}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("frames_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError(f"{args.output} exists; choose a new file")
    report = compare(load(args.frames_jsonl))
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    rig = report["rig"]
    print(f"rig compared with native rotations: {rig}")
    print(f"{'bone':28s} {'twist range nat/rig':>20s} {'rig-native med/p95/max (worst)':>36s} {'jump p95 nat/rig':>17s}")
    for name, b in report["bones"].items():
        d = b["c2_minus_native_twist_deg"]
        print(f"{name:28s} {b['native_twist_range_deg']:9.1f}/{b['c2_twist_range_deg']:<9.1f} "
              f"{d['median']:8.1f}/{d['p95']:6.1f}/{d['max']:6.1f} ({d['worst_frame']})   "
              f"{b['native_jump_deg']['p95']:6.1f}/{b['c2_jump_deg']['p95']:<6.1f}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as why:
        print(f"compare_native refused: {why}", file=sys.stderr)
        sys.exit(1)
