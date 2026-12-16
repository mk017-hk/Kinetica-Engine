#!/usr/bin/env python3
"""Check a game export (kinetica_preview --export) against the preview it came from.

The glTF file is read with this script's own reader (no Kinetica code), the
animation is played back by forward kinematics through the file's own node
tree at every key, and each body joint's world position and turn are
compared with the frame the preview recorded (frames.jsonl), moved into glTF
axes with the basis, origin and floor the export wrote in the animation's
extras. That proves the file holds the same motion the preview showed. It
does not prove how a given engine imports it: try that in the engine.

    python tools/check_gltf_animation.py OUT.glb PREVIEW_DIR [--motion motion.json]

With --motion, key times are checked against the video timestamps the
motion file recorded (phone video often has uneven frame spacing);
otherwise against the preview's frame times.
"""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

BODY = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
POSITION_LIMIT_M = 0.001
TURN_LIMIT_DEG = 0.1
TIME_LIMIT_S = 0.002


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_glb(path):
    data = Path(path).read_bytes()
    require(data[:4] == b"glTF", f"{path} is not a binary glTF")
    version, length = struct.unpack_from("<II", data, 4)
    require(version == 2 and length == len(data), "bad GLB header")
    json_length, kind = struct.unpack_from("<II", data, 12)
    require(kind == 0x4E4F534A, "first chunk is not JSON")
    document = json.loads(data[20:20 + json_length])
    at = 20 + json_length
    binary = b""
    if at < len(data):
        bin_length, kind = struct.unpack_from("<II", data, at)
        require(kind == 0x004E4942, "second chunk is not BIN")
        binary = data[at + 8:at + 8 + bin_length]
    return document, binary


def accessor(document, binary, index):
    a = document["accessors"][index]
    require(a["componentType"] == 5126, "expected float data")
    view = document["bufferViews"][a["bufferView"]]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    values = np.frombuffer(binary, "<f4", a["count"] * width, start).astype(float)
    return values.reshape(a["count"], width) if width > 1 else values


def quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wxyz_matrix(q):
    w, x, y, z = q
    return quat_matrix((x, y, z, w))


def local(node):
    m = np.eye(4)
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    m[:3, :3] = quat_matrix(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def turn_deg(a, b):
    c = (np.trace(a.T @ b) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def check(glb, preview, motion=None):
    document, binary = read_glb(glb)
    animations = document.get("animations", [])
    require(len(animations) == 1, "expected exactly one animation")
    animation = animations[0]
    extras = animation.get("extras", {})
    for key in ("basis_pitch_to_gltf", "origin_pitch_m", "floor_pitch_m", "source_frames", "root_mode"):
        require(key in extras, f"animation extras lack {key}")
    basis = np.array(extras["basis_pitch_to_gltf"], float)
    require(np.allclose(basis @ basis.T, np.eye(3), atol=1e-9) and np.linalg.det(basis) > 0,
            "basis is not a rotation (would mirror the player)")
    origin = extras["origin_pitch_m"]
    floor = extras["floor_pitch_m"]
    frames = extras["source_frames"]

    records = {}
    for line in (Path(preview) / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "rig_local_m" in r:
            records[r["frame"]] = r
    require(all(f in records for f in frames), "the preview lacks some exported frames")

    nodes = document["nodes"]
    names = [n.get("name", "") for n in nodes]
    skin = document["skins"][0]
    joint_nodes = skin["joints"]
    by_name = {names[j]: j for j in joint_nodes}
    require(all(b in by_name for b in BODY), "the skin lacks a body joint")
    require("root" in by_name, "no root joint in the skin")
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    require(parent.get(by_name["Hips"]) == by_name["root"], "Hips does not hang from root")

    times = None
    pose = {}   # node -> {"rotation": array, "translation": array}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        require(sampler.get("interpolation", "LINEAR") == "LINEAR", "expected linear keys")
        t = accessor(document, binary, sampler["input"])
        a = document["accessors"][sampler["input"]]
        require("min" in a and "max" in a, "time accessor lacks min/max")
        if times is None:
            times = t
        require(np.array_equal(times, t), "channels use different key times")
        values = accessor(document, binary, sampler["output"])
        target = channel["target"]
        require(target["path"] in ("rotation", "translation"), "unexpected channel " + target["path"])
        require(target["node"] not in pose or target["path"] not in pose[target["node"]], "node animated twice")
        pose.setdefault(target["node"], {})[target["path"]] = values
    require(len(times) == len(frames), "key count differs from the exported frames")
    require(np.all(np.diff(times) > 0) and abs(times[0]) < 1e-9, "times must start at 0 and increase")

    worst_unit = 0.0
    for tracks in pose.values():
        if "rotation" in tracks:
            q = tracks["rotation"]
            worst_unit = max(worst_unit, float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1))))
            dots = np.sum(q[1:] * q[:-1], axis=1)
            require(np.all(dots >= 0), "quaternion signs flip between keys")
    require(worst_unit < 1e-5, f"rotation not unit length ({worst_unit})")
    root_t = pose[by_name["root"]]["translation"]
    if extras["root_mode"] == "in-place":
        require(np.max(np.abs(root_t)) == 0, "in-place export moves the root")
    require(np.max(np.abs(root_t[:, 1])) == 0, "root leaves the floor")

    clock = {f: r["time_s"] for f, r in records.items()}
    if motion is not None:
        stamps = {s["frame"]: s.get("pts_ms") for s in json.loads(Path(motion).read_text(encoding="utf-8"))["frames"]}
        clock = {f: stamps[f] / 1000 for f in frames if stamps.get(f) is not None} if all(
            stamps.get(f) is not None for f in frames) else clock
    t0 = clock[frames[0]]
    worst_pos, worst_turn, worst_time = 0.0, 0.0, 0.0
    lowest = []
    for k, frame in enumerate(frames):
        r = records[frame]
        worst_time = max(worst_time, abs(times[k] - (clock[frame] - t0)))
        world = {}

        def global_of(i):
            if i in world:
                return world[i]
            m = local(nodes[i])
            tracks = pose.get(i, {})
            if "rotation" in tracks:
                m[:3, :3] = quat_matrix(tracks["rotation"][k])
            if "translation" in tracks:
                m[:3, 3] = tracks["translation"][k]
            if i in parent:
                m = global_of(parent[i]) @ m
            world[i] = m
            return m

        expected = np.array(r["rig_local_m"], float)
        shift = np.array([origin[0], origin[1], floor[k]])
        for j, name in enumerate(BODY):
            g = global_of(by_name[name])
            want = basis @ (expected[j] - shift)
            worst_pos = max(worst_pos, float(np.linalg.norm(g[:3, 3] - want)))
            worst_turn = max(worst_turn, turn_deg(g[:3, :3], basis @ wxyz_matrix(r["rig_rotations_wxyz"][j])))
        lowest.append(min(global_of(by_name[n])[1, 3] for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")))
    require(worst_time < TIME_LIMIT_S, f"key times differ from the video by {worst_time * 1000:.2f} ms")
    require(worst_pos < POSITION_LIMIT_M, f"a joint is {worst_pos * 1000:.3f} mm from the preview")
    require(worst_turn < TURN_LIMIT_DEG, f"a joint is turned {worst_turn:.3f} deg from the preview")
    travel = float(np.linalg.norm(root_t[-1] - root_t[0]))
    return {"keys": len(frames), "seconds": float(times[-1]), "joints": len(joint_nodes),
            "worst_joint_mm": worst_pos * 1000, "worst_turn_deg": worst_turn, "worst_time_ms": worst_time * 1000,
            "root_mode": extras["root_mode"], "root_travel_m": travel,
            "lowest_ankle_or_toe_joint_m": float(min(lowest))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("glb", type=Path)
    parser.add_argument("preview", type=Path, help="the kinetica_preview output directory the export came from")
    parser.add_argument("--motion", type=Path, help="the motion.json the preview played, for video timestamps")
    args = parser.parse_args()
    try:
        result = check(args.glb, args.preview, args.motion)
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    print(json.dumps(result, indent=2))
    print("OK: the file plays the preview's motion")
    return 0


if __name__ == "__main__":
    sys.exit(main())
