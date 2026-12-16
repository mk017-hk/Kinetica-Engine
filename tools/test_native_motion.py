"""Offline tests of the SOMA channels. Only NumPy is required."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig import native


class NativeMotionTests(unittest.TestCase):
    def setUp(self):
        self.params = {
            k: np.arange(2 * width, dtype=np.float32).reshape(1, 2, width)
            for k, width in (("global_orient", 3), ("transl", 3), ("body_pose", 228),
                             ("identity_coeffs", 128), ("scale_params", 57))
        }
        self.obs = np.arange(2 * 77 * 3, dtype=np.float32).reshape(2, 77, 3) / 500
        self.doc = {"joint_names": native.NAMES.copy(), "joint_parents": native.PARENTS.copy(),
                    "video": {"fps": 25}, "frames": [{"frame": 9}, {"frame": 10}]}

    def channels(self):
        return list(native.prediction_channels(self.params, self.obs, [360, 400]))

    def test_preserves_every_parameter_and_observation(self):
        frames = json.loads(json.dumps(self.channels()))
        self.assertEqual([f["pts_ms"] for f in frames], [360, 400])
        for name, x in self.params.items():
            np.testing.assert_array_equal([f["soma_incam"][name] for f in frames], x[0])
        np.testing.assert_array_equal([f["observations_px_score"] for f in frames], self.obs)

    def test_static_identity_is_shared(self):
        self.params["identity_coeffs"] = self.params["identity_coeffs"][:, 0]
        a, b = self.channels()
        self.assertEqual(a["soma_incam"]["identity_coeffs"], b["soma_incam"]["identity_coeffs"])

    def test_missing_rotation_and_nonfinite_score(self):
        self.params["body_pose"] = self.params["body_pose"][..., :-3]
        with self.assertRaisesRegex(ValueError, "body_pose"):
            self.channels()
        self.obs[1, 4, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "observations"):
            self.channels()

    def test_finger_swap_even_outside_the_22(self):
        names = self.doc["joint_names"]
        names[15], names[16] = names[16], names[15]
        with self.assertRaisesRegex(ValueError, "order"):
            native.validate_layout(self.doc)

    def test_wrong_parent_or_missing_joint(self):
        self.doc["joint_parents"][71] = 69
        with self.assertRaisesRegex(ValueError, "parents"):
            native.validate_layout(self.doc)
        del self.doc["joint_parents"]
        self.doc["joint_names"].pop()
        with self.assertRaisesRegex(ValueError, "order"):
            native.validate_layout(self.doc)

    def test_legacy_and_gaps(self):
        native.validate_layout(self.doc)
        self.doc["frames"][1]["frame"] = 12
        with self.assertRaisesRegex(ValueError, "consecutive"):
            native.validate_layout(self.doc)
        self.doc["frames"] = [{"frame": 9, "pts_ms": 360}, {"frame": 10, "pts_ms": 440}]
        with self.assertRaisesRegex(ValueError, "Timestamp"):
            native.validate_layout(self.doc)

    def test_pitch_transform_and_interpolation(self):
        q = np.tile([0.5, 1.0, 25.0], (77, 1))
        self.doc["rest_standing_height_m"] = 1.7
        for i, f in enumerate(self.doc["frames"]):
            f.update(joints_cam_m=q.tolist(), camera=dict(calibrated=i == 0, focal_px=1000,
                     xyz_m=[0, 5, 0], world_to_camera=np.eye(3).flatten().tolist()))
        placed = dict(depth_correction=1.0, joints_pitch_m=(q + [0, 5, 0]).tolist(),
                      shift_from_model_px=[0.] * 77)
        record = dict(schema="kinetica.motion_record/1", body_scale=1., standing_height_m=1.7,
                      source=self.doc, camera_axes=["right", "down", "away"],
                      pitch_axes=["length", "width", "up"],
                      frames=[dict(frame=9, pts_ms=None, camera_source="calibrated", placement=placed),
                              dict(frame=10, pts_ms=None, camera_source="interpolated", placement=None)])
        native.read_record(record)
        record["frames"][1]["placement"] = placed
        with self.assertRaisesRegex(ValueError, "camera"):
            native.read_record(record)
        record["frames"][1]["placement"] = None
        placed["joints_pitch_m"][15][1] += .01
        with self.assertRaisesRegex(ValueError, "pitch transform"):
            native.read_record(record)


def random_rotations(rng, count):
    q = rng.normal(size=(count, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


class NativeDecoderTests(unittest.TestCase):
    """The NumPy decoder of GEM-X's rotations, checked on known answers."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.joints = len(native.PUBLIC_PARENTS)
        self.orient = random_rotations(rng, self.joints)      # a non-identity bind pose
        self.orient[0] = np.eye(3)
        self.offsets = rng.normal(scale=0.1, size=(self.joints, 3))
        self.index = {n: i + 1 for i, n in enumerate(native.NAMES)}

    def decode(self, global_orient, body_pose, transl):
        local = native.native_local_rotations(global_orient, body_pose, self.orient)
        return native.forward_kinematics(local, self.offsets, transl)

    def test_exponential_map_is_a_rotation_and_stable_near_zero(self):
        for aa in ([0, 0, 0], [1e-9, 0, 0], [0, 2e-5, -1e-5], [0.3, -1.2, 0.7], [np.pi, 0, 0]):
            r = native.rotation_matrices(np.array(aa))
            np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r), 1.0, places=12)
            angle = np.linalg.norm(aa)
            self.assertAlmostEqual(np.degrees(angle), native.rotation_angle_deg(np.eye(3), r), places=7)
        # Across the series switch the two branches agree.
        a = native.rotation_matrices(np.array([0.99999e-4, 0, 0]))
        b = native.rotation_matrices(np.array([1.00001e-4, 0, 0]))
        np.testing.assert_allclose(a, b, atol=1e-8)

    def test_zero_pose_is_the_bind_pose(self):
        world = self.decode(np.zeros((1, 3)), np.zeros((1, 228)), np.array([[0.1, 0.2, 5.0]]))
        # With every axis-angle zero each joint's world orientation is O.
        np.testing.assert_allclose(world[0, :, :3, :3], self.orient, atol=1e-12)
        np.testing.assert_allclose(world[0, 1, :3, 3], [0.1, 0.2, 5.0], atol=1e-12)

    def test_pelvis_moves_once(self):
        a = self.decode(np.zeros((1, 3)), np.zeros((1, 228)), np.zeros((1, 3)))
        b = self.decode(np.zeros((1, 3)), np.zeros((1, 228)), np.array([[1.0, -2.0, 3.0]]))
        np.testing.assert_allclose(b[0, 1:, :3, 3] - a[0, 1:, :3, 3],
                                   np.broadcast_to([1.0, -2.0, 3.0], (self.joints - 1, 3)), atol=1e-12)

    def test_forearm_twist_keeps_the_hand_but_turns_it(self):
        hand, fore = self.index["LeftHand"], self.index["LeftForeArm"]
        rest = self.decode(np.zeros((1, 3)), np.zeros((1, 228)), np.zeros((1, 3)))
        # Twist the forearm about its own bone: the axis through the hand's
        # offset, expressed in the T-pose frame the axis-angle lives in.
        bone = self.orient[fore] @ self.offsets[hand]
        pose = np.zeros((1, 228))
        pose[0, 3 * (fore - 2):3 * (fore - 1)] = 1.2 * bone / np.linalg.norm(bone)
        twisted = self.decode(np.zeros((1, 3)), pose, np.zeros((1, 3)))
        np.testing.assert_allclose(twisted[0, hand, :3, 3], rest[0, hand, :3, 3], atol=1e-12)
        self.assertAlmostEqual(native.rotation_angle_deg(rest[0, hand, :3, :3], twisted[0, hand, :3, :3]),
                               np.degrees(1.2), places=9)
        # Fingers do move: twist is kept, not discarded as invisible.
        finger = self.index["LeftHandIndex1"]
        self.assertGreater(np.linalg.norm(twisted[0, finger, :3, 3] - rest[0, finger, :3, 3]), 1e-3)

    def test_left_and_right_are_independent(self):
        pose = np.zeros((1, 228))
        left = self.index["LeftArm"]
        pose[0, 3 * (left - 2):3 * (left - 1)] = [0.0, 0.0, 0.8]
        rest = self.decode(np.zeros((1, 3)), np.zeros((1, 228)), np.zeros((1, 3)))
        moved = self.decode(np.zeros((1, 3)), pose, np.zeros((1, 3)))
        for name in ("RightArm", "RightForeArm", "RightHand", "LeftLeg", "Head"):
            np.testing.assert_allclose(moved[0, self.index[name]], rest[0, self.index[name]], atol=1e-12)
        self.assertGreater(np.linalg.norm(moved[0, self.index["LeftHand"], :3, 3]
                                          - rest[0, self.index["LeftHand"], :3, 3]), 1e-3)

    def test_rest_offsets_round_trip(self):
        rng = np.random.default_rng(5)
        world = self.decode(rng.normal(size=(3, 3)), rng.normal(size=(3, 228)), rng.normal(size=(3, 3)))
        back = native.rest_offsets(world)
        np.testing.assert_allclose(back[:, 2:], np.broadcast_to(self.offsets[2:], back[:, 2:].shape), atol=1e-12)

    def test_refuses_wrong_sizes(self):
        with self.assertRaisesRegex(ValueError, "3 \\+ 228"):
            native.native_local_rotations(np.zeros((1, 3)), np.zeros((1, 225)), self.orient)
        with self.assertRaisesRegex(ValueError, "Root included"):
            native.native_local_rotations(np.zeros((1, 3)), np.zeros((1, 228)), self.orient[1:])


class CompareNativeTests(unittest.TestCase):
    """The twist measure used to compare C2 with native rotations."""

    def setUp(self):
        import compare_native
        self.c = compare_native

    @staticmethod
    def about(axis, degrees):
        return native.rotation_matrices(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(degrees))

    def test_pure_twist_is_measured_exactly(self):
        bone = np.array([0.2, -1.0, 0.3])
        frames = np.stack([self.about(bone, 12.0 * t) for t in range(20)])   # 0..228 degrees
        directions = np.broadcast_to(bone, (20, 3))
        np.testing.assert_allclose(self.c.twist_track(frames, directions), 12.0 * np.arange(20), atol=1e-9)

    def test_swing_alone_is_not_twist(self):
        frames, directions = [], []
        for t in range(15):
            r = self.about([1.0, 0.0, 0.0], 8.0 * t)        # tilt the bone, no turning about it
            frames.append(r)
            directions.append(r @ [0.0, 0.0, 1.0])
        np.testing.assert_allclose(self.c.twist_track(np.array(frames), np.array(directions)), 0.0, atol=1e-9)

    def test_twist_survives_a_swing(self):
        frames, directions = [], []
        for t in range(10):
            swing = self.about([1.0, 0.0, 0.0], 6.0 * t)
            frames.append(swing @ self.about([0.0, 0.0, 1.0], -5.0 * t))
            directions.append(swing @ [0.0, 0.0, 1.0])
        np.testing.assert_allclose(self.c.twist_track(np.array(frames), np.array(directions)),
                                   -5.0 * np.arange(10), atol=1e-9)

    def test_reversals_need_fast_turns_both_ways(self):
        # +10, +10, -8, -8, +0.5 ... : one fast reversal at frame 2; the slow
        # creep after frame 4 does not count.
        track = np.array([0, 10, 20, 12, 4, 4.5, 5, 20])
        self.assertEqual([int(i) for i in self.c.reversals(track)], [2])
        self.assertEqual([int(i) for i in self.c.reversals(np.array([0, 10, 20, 12, 4, 12.0]))], [2, 4])
        self.assertEqual(list(self.c.reversals(np.array([0, 1, 0, 1, 0.0]))), [])

    def test_refuses_runs_without_both_rotations(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frames.jsonl"
            path.write_text(json.dumps({"frame": 1, "native": {}}) + "\n")
            with self.assertRaisesRegex(ValueError, "--pose native and --player-model"):
                self.c.load(path)
