"""Tests for tools/check_gltf_animation.py on a small file built here."""

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from tools import check_gltf_animation as check

PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]


def offsets():
    out = [np.array([0.0, 1.0, 0.0])]
    for j in range(1, 22):
        out.append(np.array([0.1 * ((j % 3) - 1), 0.1, 0.05 * (j % 2)]))
    return out


def write_glb(path, document, binary):
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(text), 0x4E4F534A) + text +
                     struct.pack("<II", len(binary), 0x004E4942) + binary)


def y_turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def build(directory, spoil=False, flip=False):
    """Two keys: the hips turn 90 degrees about the vertical on the second."""
    rest = offsets()
    nodes = [{"name": "player", "children": [23]}]
    for j, name in enumerate(check.BODY):
        nodes.append({"name": name, "translation": list(rest[j]),
                      "children": [k + 1 for k in range(22) if PARENT[k] == j]})
    nodes.append({"name": "root", "children": [1]})
    binary = bytearray()
    views, accessors = [], []

    def add(values, kind, bounds=False):
        data = np.asarray(values, "<f4").tobytes()
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        a = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind}
        if bounds:
            a["min"], a["max"] = [float(min(values))], [float(max(values))]
        accessors.append(a)
        return len(accessors) - 1

    times = add([0.0, 0.04], "SCALAR", True)
    half = math.sin(math.pi / 4)
    q1 = [0, -half, 0, -half] if flip else [0, half, 0, half]
    hips_rot = add([[0, 0, 0, 1], q1], "VEC4")
    hips_at = [[0, 1, 0], [0.2, 0.95, 0.1]]
    hips_pos = add(hips_at, "VEC3")
    root_pos = add([[0, 0, 0], [0, 0, 0]], "VEC3")
    ibm = add([list(np.eye(4).ravel())] * 23, "MAT4")
    basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    origin, floor = [0.5, -0.25], 0.02
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
        "skins": [{"joints": list(range(1, 24)), "inverseBindMatrices": ibm, "skeleton": 23}],
        "animations": [{"name": "clip", "samplers": [
            {"input": times, "output": hips_rot, "interpolation": "LINEAR"},
            {"input": times, "output": hips_pos, "interpolation": "LINEAR"},
            {"input": times, "output": root_pos, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}},
                         {"sampler": 1, "target": {"node": 1, "path": "translation"}},
                         {"sampler": 2, "target": {"node": 23, "path": "translation"}}],
            "extras": {"basis_pitch_to_gltf": basis.tolist(), "origin_pitch_m": origin,
                       "floor_pitch_m": [floor, floor], "source_frames": [7, 8], "root_mode": "in-place"}}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    write_glb(directory / "out.glb", document, bytes(binary))
    # The preview's record of the same pose, in pitch axes (Z up).
    lines = []
    for k, turn in enumerate([0.0, math.pi / 2]):
        world_r, world_p = [], []
        for j in range(22):
            if j == 0:
                r, p = y_turn(turn), np.array(hips_at[k], float)
            else:
                r, p = world_r[PARENT[j]], world_p[PARENT[j]] + world_r[PARENT[j]] @ rest[j]
            world_r.append(r)
            world_p.append(p)
        pitch = [basis.T @ p + np.array([origin[0], origin[1], floor]) for p in world_p]
        if spoil and k == 1:
            pitch[9] = pitch[9] + np.array([0.0, 0.0, 0.01])
        rotations = []
        for r in world_r:
            rp = basis.T @ r
            w = math.sqrt(max(0.0, 1 + np.trace(rp))) / 2
            rotations.append([w, (rp[2, 1] - rp[1, 2]) / (4 * w), (rp[0, 2] - rp[2, 0]) / (4 * w),
                              (rp[1, 0] - rp[0, 1]) / (4 * w)])
        lines.append(json.dumps({"frame": 7 + k, "time_s": 7 / 25 + k * 0.04,
                                 "rig_local_m": [list(p) for p in pitch], "rig_rotations_wxyz": rotations}))
    (directory / "frames.jsonl").write_text("\n".join(lines) + "\n")


class CheckGltfAnimationTests(unittest.TestCase):
    def test_accepts_a_file_that_plays_the_preview(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            build(d)
            result = check.check(d / "out.glb", d)
            self.assertLess(result["worst_joint_mm"], 0.01)
            self.assertEqual(result["keys"], 2)

    def test_rejects_a_joint_that_moved(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            build(d, spoil=True)
            with self.assertRaisesRegex(ValueError, "mm from the preview"):
                check.check(d / "out.glb", d)

    def test_rejects_quaternion_sign_flips(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            build(d, flip=True)
            with self.assertRaisesRegex(ValueError, "signs flip"):
                check.check(d / "out.glb", d)


if __name__ == "__main__":
    unittest.main()
