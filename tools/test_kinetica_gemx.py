#!/usr/bin/env python3
"""Tests for the parts of tools/kinetica_gemx.py that do not need GEM-X itself.

Run with:  python3 -m unittest tools/test_kinetica_gemx.py
(Only numpy is needed; GEM-X, torch and OpenCV are not imported.)
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinetica_gemx as gx  # noqa: E402


def box(cx, cy, h=120.0):
    return [cx - h / 4, cy - h / 2, cx + h / 4, cy + h / 2, 0.9]


def turn_about_z(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def camera(R, focal=3800.0, centre=(0.0, -48.0, 14.0)):
    return {"focal_px": focal, "principal_px": [960.0, 540.0], "xyz_m": list(centre),
            "world_to_camera": list(np.asarray(R).reshape(-1))}


def rows_for(people_by_frame, cut_at=(), calibrated=None):
    rows = {}
    for f, people in people_by_frame.items():
        R = turn_about_z(0.0)
        rows[f] = {"frame": f, "cut": f in cut_at, "people_px": people, "players": [],
                   "calibrated": True if calibrated is None else f in calibrated, "camera": camera(R)}
    return rows


class Follow(unittest.TestCase):
    def test_follows_a_running_player_both_ways(self):
        rows = rows_for({f: [box(500 + 6 * f, 400), box(1400, 300)] for f in range(10)})
        track = gx.follow(rows, 5, np.array(box(530, 400)[:4]))
        self.assertEqual(sorted(track.boxes), list(range(10)))
        self.assertAlmostEqual(gx.centre(track.boxes[9])[0], 554.0)
        self.assertTrue(all(s == "detected" for s in track.source.values()))

    def test_stops_at_a_shot_cut(self):
        rows = rows_for({f: [box(500 + 6 * f, 400)] for f in range(10)}, cut_at={7})
        track = gx.follow(rows, 2, np.array(box(512, 400)[:4]))
        self.assertEqual(sorted(track.boxes), list(range(7)))

    def test_stops_rather_than_guess_between_two_players(self):
        people = {f: [box(500 + 6 * f, 400)] for f in range(10)}
        people[6] = [box(526, 400), box(534, 400)]   # both 4 px from where the player was
        track = gx.follow(rows_for(people), 2, np.array(box(512, 400)[:4]))
        self.assertEqual(max(track.boxes), 5)

    def test_bridges_two_missed_detections_but_not_three(self):
        people = {f: [box(500 + 6 * f, 400)] for f in range(12)}
        people[4] = people[5] = []
        track = gx.follow(rows_for(people), 0, np.array(box(500, 400)[:4]))
        self.assertEqual(track.source[4], "interpolated")
        self.assertAlmostEqual(gx.centre(track.boxes[5])[0], 530.0)
        self.assertIn(11, track.boxes)

        people[6] = []
        track = gx.follow(rows_for(people), 0, np.array(box(500, 400)[:4]))
        self.assertEqual(max(track.boxes), 3)


class Cameras(unittest.TestCase):
    def test_never_bridge_a_cut_with_a_camera_hint(self):
        rows = rows_for({f: [] for f in range(5)}, calibrated={0, 4}, cut_at={2})
        with self.assertRaisesRegex(gx.Refusal, "shot cut"):
            gx.cameras(rows, list(range(5)), max_gap=5)

    def test_bridges_a_gap_halfway_and_marks_it(self):
        rows = rows_for({f: [] for f in range(5)}, calibrated={0, 4})
        rows[0]["camera"] = camera(turn_about_z(0.0), focal=3600.0)
        rows[4]["camera"] = camera(turn_about_z(8.0), focal=4000.0)
        K, R, C, known = gx.cameras(rows, list(range(5)), max_gap=5)
        self.assertEqual(known, [True, False, False, False, True])
        self.assertAlmostEqual(float(K[2][0, 0]), 3800.0, places=2)
        np.testing.assert_allclose(R[2], turn_about_z(4.0), atol=1e-6)

    def test_refuses_a_gap_longer_than_allowed(self):
        rows = rows_for({f: [] for f in range(8)}, calibrated={0, 7})
        with self.assertRaisesRegex(gx.Refusal, "unknown for 6 frames"):
            gx.cameras(rows, list(range(8)), max_gap=5)

    def test_refuses_frames_past_the_last_calibration(self):
        rows = rows_for({f: [] for f in range(4)}, calibrated={0, 1})
        with self.assertRaisesRegex(gx.Refusal, "outside the calibrated frames"):
            gx.cameras(rows, list(range(4)), max_gap=5)

    def test_rotation_survives_the_round_trip_through_a_quaternion(self):
        R = turn_about_z(37.0) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
        np.testing.assert_allclose(gx.rotation(gx.quaternion(R)), R, atol=1e-12)


class PreviewFile(unittest.TestCase):
    def write(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        with handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        self.addCleanup(Path(handle.name).unlink)
        return Path(handle.name)

    def test_refuses_a_run_with_missing_frames(self):
        path = self.write([{"frame": 1, "people_px": []}, {"frame": 3, "people_px": []}])
        with self.assertRaisesRegex(gx.Refusal, "skips frames"):
            gx.load_frames(path)

    def test_refuses_a_run_from_an_older_preview(self):
        path = self.write([{"frame": 1}])
        with self.assertRaisesRegex(gx.Refusal, "no person boxes"):
            gx.load_frames(path)


class Performance(unittest.TestCase):
    def test_backend_selection(self):
        self.assertEqual(gx.backend("auto", False, 0, None), ("cpu", 4))
        self.assertEqual(gx.backend("auto", True, 92 * 1024**3, None), ("cuda", 32))
        self.assertEqual(gx.backend("cuda", True, 4 * 1024**3, 1), ("cuda", 1))
        self.assertEqual(gx.backend("cpu", True, 92 * 1024**3, None), ("cpu", 4))
        with self.assertRaises(gx.Refusal):
            gx.backend("cuda", False, 0, None)
        with self.assertRaises(gx.Refusal):
            gx.backend("auto", True, 1, 0)

    def test_apple_gpu_selection(self):
        # auto: NVIDIA first, then the Apple GPU, then the CPU.
        self.assertEqual(gx.backend("auto", False, 0, None, True), ("mps", 8))
        self.assertEqual(gx.backend("auto", True, 92 * 1024**3, None, True), ("cuda", 32))
        self.assertEqual(gx.backend("mps", False, 0, 2, True), ("mps", 2))
        self.assertEqual(gx.backend("cpu", False, 0, None, True), ("cpu", 4))
        with self.assertRaisesRegex(gx.Refusal, "Apple GPU"):
            gx.backend("mps", False, 0, None, False)
        # The short last stage and the body model stay on the CPU on a Mac.
        self.assertEqual(gx.motion_device("mps"), "cpu")
        self.assertEqual(gx.motion_device("cuda"), "cuda")
        self.assertEqual(gx.motion_device("cpu"), "cpu")

    def test_mps_fallback_only_on_a_mac(self):
        import os
        from unittest import mock
        for platform_name, expected in (("darwin", "1"), ("linux", None)):
            with mock.patch.object(gx.sys, "platform", platform_name), \
                    mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
                gx.use_mps_fallback()
                self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), expected)
        with mock.patch.object(gx.sys, "platform", "darwin"), \
                mock.patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}):
            gx.use_mps_fallback()
            self.assertEqual(os.environ["PYTORCH_ENABLE_MPS_FALLBACK"], "0")

    def test_cache_separates_inputs_and_models(self):
        import hashlib

        class Clip:
            width, height = 2, 3
            digest = hashlib.sha256(b"rgb")
            def __len__(self):
                return 1

        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "checkpoint"
            model.write_bytes(b"one")
            clip = Clip()
            def key(crop=3, focal=2):
                return gx.feature_key(clip, np.array([crop]), np.array([focal]), ["v1"], model)
            first = key()
            self.assertNotEqual(first, key(crop=4))
            self.assertNotEqual(first, key(focal=5))
            model.write_bytes(b"two")
            second = key()
            self.assertNotEqual(first, second)
            clip.digest.update(b"different")
            self.assertNotEqual(second, key())

    def test_cache_validates_hits_and_refuses_invalid_data(self):
        with tempfile.TemporaryDirectory() as folder:
            def load(callback, shape=(2,)):
                return gx.cached_features(Path(folder), "test", "hash", shape, callback, lambda _: None)
            data = np.array([1, 2], np.float32)
            np.testing.assert_array_equal(load(lambda: data), data)
            np.testing.assert_array_equal(load(lambda: self.fail("cache miss")), data)
            with self.assertRaises(gx.Refusal):
                load(lambda: data, (3,))
            np.savez(Path(folder)/"test-hash.npz", key="hash", data=data*np.nan)
            with self.assertRaises(gx.Refusal):
                load(lambda: data)


class BodyOnlyTest(unittest.TestCase):
    def test_lens_is_an_assumption(self):
        k, _, _, known = gx.assumed_camera(2, 400, 300)
        self.assertEqual(k[1, 0, 0], 500)
        self.assertEqual(known, [False, False])
        for f in (0, -1, math.inf, math.nan):
            with self.assertRaises(gx.Refusal):
                gx.assumed_camera(1, 1, 1, f)

    def test_levelling_keeps_height_and_removes_travel(self):
        names = ["Hips"] + gx.FOOT_JOINTS
        sole = dict.fromkeys(gx.FOOT_JOINTS, .05)
        world = np.array([[[0, 1, 0]] + [[x, .05, z] for x in [-.1, .1] for z in [0, .1, .2]]])
        world = np.concatenate([world, world + [2, .1, 4]])
        camera = world @ turn_about_z(25) + [0, 0, 10]
        result, spread = gx.upright_joints(camera, world, names, sole)
        np.testing.assert_allclose(result[:, 0, :2], 0, atol=1e-8)
        np.testing.assert_allclose(result[:, 0, 2], [.99, 1.09])
        self.assertAlmostEqual(spread, 8)
        with self.assertRaises(gx.Refusal):
            gx.upright_joints(camera * 0, world, names, sole)

    def test_saved_levelling_reproduces_the_upright_joints(self):
        names = ["Hips"] + gx.FOOT_JOINTS
        sole = dict.fromkeys(gx.FOOT_JOINTS, .05)
        world = np.array([[[0, 1, 0]] + [[x, .05, z] for x in [-.1, .1] for z in [0, .1, .2]]])
        world = np.concatenate([world, world + [2, .1, 4]])
        camera = world @ turn_about_z(25) + [0, 0, 10]
        result, spread, rotation, offset = gx.upright_joints(camera, world, names, sole, return_transforms=True)
        self.assertEqual(spread, gx.upright_joints(camera, world, names, sole)[1])
        for t in range(len(camera)):
            np.testing.assert_allclose(rotation[t] @ rotation[t].T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation[t]), 1.0)
            np.testing.assert_allclose(camera[t] @ rotation[t].T + offset[t], result[t], atol=1e-12)

    def test_planted_feet_set_each_frames_floor(self):
        # Three frames: the model puts the body 0.3 m too high on the middle
        # one, where the left foot is planted; nothing is planted on the last.
        names = ["Hips"] + gx.FOOT_JOINTS
        sole = dict.fromkeys(gx.FOOT_JOINTS, .05)
        stand = np.array([[0, 1, 0]] + [[x, .05, z] for x in [-.1, .1] for z in [0, .1, .2]])
        world = np.stack([stand, stand + [0, .3, 0], stand + [0, .5, 0]])
        camera = world @ turn_about_z(25) + [0, 0, 10]
        planted = {n: np.array([True, n.startswith("Left"), False]) for n in ("LeftFoot", "LeftToeBase", "RightFoot")}
        report = {}
        result, spread, rotation, offset = gx.upright_joints(camera, world, names, sole, return_transforms=True,
                                                             planted=planted, report=report)
        lowest = result[:, 1:, 2].min(axis=1) - .05
        np.testing.assert_allclose(lowest[:2], 0, atol=1e-9)       # planted soles on the floor
        self.assertAlmostEqual(lowest[2], .2)                       # unplanted: last floor held, still 0.2 m up
        self.assertAlmostEqual(spread, 40)                          # the model's own disagreement, unchanged
        self.assertEqual(report["floor_frames_from_contact"], 2)
        self.assertAlmostEqual(report["planted_sole_spread_cm"], 24)   # P90 - P10 of 0 and 0.3 m
        for t in range(3):
            np.testing.assert_allclose(camera[t] @ rotation[t].T + offset[t], result[t], atol=1e-12)
        with self.assertRaises(gx.Refusal):
            gx.upright_joints(camera, world, names, sole, planted={"Hips": np.ones(3, bool)})

    def test_floor_between_planted_frames_is_interpolated(self):
        floor, known = gx.floor_heights([.5, .5, .5, .5, .5], [[.1], [], [], [.4], []])
        np.testing.assert_allclose(floor, [.1, .2, .3, .4, .4])
        self.assertEqual(known, 2)
        # A sole lower than the interpolated floor lowers it: nothing sinks.
        floor, _ = gx.floor_heights([.5, .15, .5, .5, .5], [[.1], [], [], [.4], []])
        np.testing.assert_allclose(floor, [.1, .15, .3, .4, .4])
        floor, known = gx.floor_heights([.3, .1, .2, .4, .5], [[], [], [], [], []])
        np.testing.assert_allclose(floor, np.percentile([.3, .1, .2, .4, .5], 10))
        self.assertEqual(known, 0)


class OnnxManifestTest(unittest.TestCase):
    """The ONNX backbones are used only when their manifest says they were
    made from the very GEM-X weights loaded now."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.weights = self.dir / "body.ckpt"
        self.weights.write_bytes(b"weights")
        (self.dir / "body_backbone.onnx").write_bytes(b"onnx")
        (self.dir / "body_backbone_int8.onnx").write_bytes(b"onnx8")
        self.entry = {"file": "body_backbone.onnx", "source_sha256": gx.file_sha256(self.weights),
                      "int8": {"file": "body_backbone_int8.onnx"}}

    def write(self, manifest):
        (self.dir / "manifest.json").write_text(json.dumps(manifest))

    def files(self, precision="fp32"):
        return gx.onnx_backbone_files(self.dir, {"body": self.weights}, precision)

    def test_matching_manifest_gives_each_precision(self):
        self.write({"format": gx.ONNX_FORMAT, "networks": {"body": self.entry}})
        self.assertEqual(self.files()["body"].name, "body_backbone.onnx")
        self.assertEqual(self.files("int8")["body"].name, "body_backbone_int8.onnx")

    def test_refusals(self):
        with self.assertRaisesRegex(gx.Refusal, "export_gemx_onnx"):
            self.files()
        self.write({"format": "something else", "networks": {"body": self.entry}})
        with self.assertRaisesRegex(gx.Refusal, "not a Kinetica"):
            self.files()
        self.write({"format": gx.ONNX_FORMAT, "networks": {}})
        with self.assertRaisesRegex(gx.Refusal, "no body backbone"):
            self.files()
        self.write({"format": gx.ONNX_FORMAT, "networks": {"body": dict(self.entry, source_sha256="0" * 64)}})
        with self.assertRaisesRegex(gx.Refusal, "different GEM-X weights"):
            self.files()
        no8 = {k: v for k, v in self.entry.items() if k != "int8"}
        self.write({"format": gx.ONNX_FORMAT, "networks": {"body": no8}})
        with self.assertRaisesRegex(gx.Refusal, "no 8-bit"):
            self.files("int8")
        self.write({"format": gx.ONNX_FORMAT, "networks": {"body": self.entry}})
        (self.dir / "body_backbone.onnx").unlink()
        with self.assertRaisesRegex(gx.Refusal, "missing"):
            self.files()


class OnnxProviderTest(unittest.TestCase):
    """CoreML is skipped on an Intel Mac unless asked for."""

    def providers(self, platform_name, machine, available, env=None):
        import os
        import types
        from unittest import mock
        fake_ort = types.SimpleNamespace(get_available_providers=lambda: available)
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
                mock.patch.object(gx.sys, "platform", platform_name), \
                mock.patch("platform.machine", return_value=machine), \
                mock.patch.dict(os.environ, env or {}, clear=False):
            if not env:
                os.environ.pop("KINETICA_ORT_COREML", None)
            return gx.onnx_providers("cpu")

    def test_intel_mac_uses_the_cpu(self):
        both = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(self.providers("darwin", "x86_64", both), ["CPUExecutionProvider"])
        self.assertEqual(self.providers("darwin", "x86_64", both, {"KINETICA_ORT_COREML": "1"}), both)
        self.assertEqual(self.providers("darwin", "arm64", both), both)
        self.assertEqual(self.providers("linux", "x86_64", ["CPUExecutionProvider"]), ["CPUExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
