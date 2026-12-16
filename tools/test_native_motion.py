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

    def test_head_is_measured_about_an_explicit_head_axis(self):
        # Native and C2 heads both turn 0..40 degrees about the head's up axis
        # while the neck stays still. The neck link shows no twist; the head does.
        rng = np.random.default_rng(1)
        n_pos = rng.normal(size=(78, 3))
        head, end = native.NAMES.index("Head") + 1, native.NAMES.index("HeadEnd") + 1
        n_pos[end] = n_pos[head] + [0, 0, 0.2]                # head-up is pitch +z here
        c_pos = rng.normal(size=(22, 3))
        model_to_pitch = self.about([1, 0, 0], 90)            # model +Y onto pitch +Z
        rows = []
        for t in range(9):
            yaw = self.about([0, 0, 1], 5.0 * t)
            n_rot = np.broadcast_to(np.eye(3), (78, 3, 3)).copy()
            n_rot[head] = yaw
            c_rot = np.broadcast_to(model_to_pitch, (22, 3, 3)).copy()
            c_rot[5] = yaw @ model_to_pitch                    # Kinetica joint 5 is Head
            rows.append({"frame": t, "native": {"upright_wxyz": _matrix_to_wxyz(n_rot).tolist(),
                                                "upright_m": n_pos.tolist(), "check_vs_saved_mm": 0.0},
                         "rig_rotations_wxyz": _matrix_to_wxyz(c_rot).tolist(), "rig_local_m": c_pos.tolist()})
        report = self.c.compare(rows)["bones"]
        head_row = report[self.c.HEAD]
        self.assertAlmostEqual(head_row["native_twist_range_deg"], 40.0, places=6)
        self.assertAlmostEqual(head_row["c2_twist_range_deg"], 40.0, places=6)
        self.assertLess(head_row["c2_minus_native_twist_deg"]["max"], 1e-6)
        self.assertAlmostEqual(report["Neck->Head"]["native_twist_range_deg"], 0.0, places=6)
        self.assertIn("not head roll", report["Neck->Head"]["note"])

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


def _matrix_to_wxyz(m):
    """Rotation matrices (..., 3, 3) to {w, x, y, z}, sign chosen per matrix as an exporter might."""
    m = np.asarray(m, float)
    out = np.zeros(m.shape[:-2] + (4,))
    flat_m, flat_q = m.reshape(-1, 3, 3), out.reshape(-1, 4)
    for i, r in enumerate(flat_m):
        w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
        x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
        y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
        z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
        q = np.array([w, x, y, z]) / np.linalg.norm([w, x, y, z])
        flat_q[i] = -q if i % 3 == 1 else q          # arbitrary signs
    return out


def _continuous(q):
    q = q.copy()
    for t in range(1, len(q)):
        q[t][np.sum(q[t] * q[t - 1], -1) < 0] *= -1
    return q


class CheckPlaybackTests(unittest.TestCase):
    """The checker rebuilds native playback from the motion file alone (C3 review finding 1)."""

    def setUp(self):
        rng = np.random.default_rng(3)
        joints, count = len(native.PUBLIC_PARENTS), 6
        orient = native.rotation_matrices(rng.normal(size=(joints, 3)) * 0.7)
        orient[0] = np.eye(3)
        offsets = rng.normal(size=(joints, 3)) * 0.08
        go = rng.normal(size=(count, 3)) * 0.5
        go[:, 2] = np.linspace(-2.9, 3.1, count)          # heading crosses 180 degrees
        pose = rng.normal(size=(count, 228)) * 0.3
        transl = np.c_[rng.normal(size=(count, 2)) * 0.1, np.full(count, 9.0)]
        local = native.native_local_rotations(go, pose, orient)
        world = native.forward_kinematics(local, offsets, transl)
        camera = world[:, 1:, :3, 3]
        level = native.rotation_matrices(np.array([1.3, 0.2, -0.4]))
        shift = np.array([0.5, -0.2, 1.1])
        upright = camera @ level.T + shift
        self.doc = {"soma_rest": {"joint_orient": orient.reshape(-1, 9).tolist(),
                                  "rest_offsets_m": offsets.tolist()},
                    "frames": [{"frame": 100 + t,
                                "soma_incam": {"global_orient": go[t].tolist(), "body_pose": pose[t].tolist(),
                                               "transl": transl[t].tolist()},
                                "joints_cam_m": camera[t].tolist(), "joints_upright_m": upright[t].tolist(),
                                "upright_from_camera": {"rotation": level.ravel().tolist(),
                                                        "offset_m": shift.tolist()}}
                               for t in range(count)]}
        self.raw_world = _matrix_to_wxyz(level @ world[..., :3, :3])
        local_q = _continuous(_matrix_to_wxyz(local))
        world_q = _continuous(self.raw_world)
        positions = world[..., :3, 3] @ level.T + shift
        self.rows = [{"frame": 100 + t, "native": {
            "local_wxyz": local_q[t].tolist(), "upright_wxyz": world_q[t].tolist(),
            "upright_m": positions[t].tolist(), "check_vs_saved_mm": 0.0}} for t in range(count)]

    def rows_copy(self):
        return json.loads(json.dumps(self.rows))

    def test_accepts_faithful_playback(self):
        report = native.check_playback(self.doc, self.rows)
        self.assertEqual(report["frames"], 6)
        self.assertEqual(report["levelling"], "saved")
        self.assertLess(report["upright_m_mm_max"], 1e-6)
        self.assertLess(report["local_wxyz_deg_max"], 1e-4)

    def test_codex_corruption_of_one_frame_is_refused(self):
        # Codex's reproduction: identity rotations at joint 14 plus 1 m on x.
        rows = self.rows_copy()
        rows[2]["native"]["local_wxyz"][14] = [1, 0, 0, 0]
        rows[2]["native"]["upright_wxyz"][14] = [1, 0, 0, 0]
        rows[2]["native"]["upright_m"][14][0] += 1.0
        with self.assertRaisesRegex(ValueError, "frame 102, joint 14"):
            native.check_playback(self.doc, rows)

    def test_rotation_only_corruption_at_a_terminal_joint_is_refused(self):
        # HeadEnd has no children, so its rotation moves no logged position.
        end = native.NAMES.index("HeadEnd") + 1
        rows = self.rows_copy()
        q = np.asarray(rows[4]["native"]["upright_wxyz"][end])
        turn = np.array([np.cos(0.05), 0, 0, np.sin(0.05)])        # about 5.7 degrees
        w1, v1, w2, v2 = q[0], q[1:], turn[0], turn[1:]
        rows[4]["native"]["upright_wxyz"][end] = [w1 * w2 - v1 @ v2, *(w1 * v2 + w2 * v1 + np.cross(v1, v2))]
        with self.assertRaisesRegex(ValueError, f"upright_wxyz is .* off at frame 104, joint {end}"):
            native.check_playback(self.doc, rows)

    def test_missing_native_frame_is_refused(self):
        rows = self.rows_copy()
        del rows[3]["native"]
        with self.assertRaisesRegex(ValueError, "No native playback at frame 103"):
            native.check_playback(self.doc, rows)
        with self.assertRaisesRegex(ValueError, "exactly the motion's frames"):
            native.check_playback(self.doc, self.rows_copy()[:-1])

    def test_shape_finiteness_and_unit_length_are_required(self):
        rows = self.rows_copy()
        rows[0]["native"]["local_wxyz"].pop()
        with self.assertRaisesRegex(ValueError, "local_wxyz"):
            native.check_playback(self.doc, rows)
        rows = self.rows_copy()
        rows[1]["native"]["upright_m"][5][2] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            native.check_playback(self.doc, rows)
        rows = self.rows_copy()
        rows[1]["native"]["upright_wxyz"][5] = [2 * v for v in rows[1]["native"]["upright_wxyz"][5]]
        with self.assertRaisesRegex(ValueError, "not a unit quaternion at frame 101, joint 5"):
            native.check_playback(self.doc, rows)

    def test_sign_reversals_across_half_a_turn_are_refused(self):
        # Per-matrix conversion flips signs as the heading crosses 180 degrees.
        self.assertTrue(native.negative_steps(self.raw_world))
        self.assertEqual(native.negative_steps(_continuous(self.raw_world)), [])
        rows = self.rows_copy()
        for t, row in enumerate(rows):
            row["native"]["upright_wxyz"] = self.raw_world[t].tolist()
        with self.assertRaisesRegex(ValueError, "changes sign"):
            native.check_playback(self.doc, rows)

    def test_older_files_without_levelling_are_recovered(self):
        for f in self.doc["frames"]:
            del f["upright_from_camera"]
        self.assertEqual(native.check_playback(self.doc, self.rows)["levelling"], "recovered")

    def test_logged_check_must_match_the_rebuilt_joints(self):
        rows = self.rows_copy()
        rows[0]["native"]["check_vs_saved_mm"] = 0.5
        with self.assertRaisesRegex(ValueError, "check_vs_saved_mm"):
            native.check_playback(self.doc, rows)


class DistanceRuleTests(unittest.TestCase):
    """One 1 mm rule: straight-line distance per joint (C3 review finding 3)."""

    def test_boundary_case_from_the_review(self):
        a = np.zeros((2, 3))
        b = a.copy()
        b[1, :2] = 0.0008                              # 0.8 mm on x and on y
        self.assertTrue(np.allclose(a, b, atol=1e-3, rtol=0))   # the old componentwise test passed it
        self.assertAlmostEqual(native.worst_joint_mm(a, b), 1.1314, places=4)
        self.assertGreater(native.worst_joint_mm(a, b), native.PLAYBACK_LIMIT_MM)
        b[1, :2] = 0.0007
        self.assertLessEqual(native.worst_joint_mm(a, b), native.PLAYBACK_LIMIT_MM)

    def test_mismatched_or_non_finite_input(self):
        with self.assertRaises(ValueError):
            native.worst_joint_mm(np.zeros((2, 3)), np.zeros((3, 3)))
        self.assertEqual(native.worst_joint_mm([[0, 0, np.nan]], [[0, 0, 0]]), np.inf)


class CheckTransferTests(unittest.TestCase):
    """Transferred bones must point along GEM-X's (C4)."""

    def rows(self):
        rng = np.random.default_rng(5)
        out = []
        for t in range(4):
            src = rng.normal(size=(78, 3))
            rig = 1.1 * src[np.asarray(native.KINETICA_SOMA) + 1] + [0.3, 0.0, 0.1]   # other size, same directions
            out.append({"frame": 50 + t, "rig": "native", "rig_local_m": rig.tolist(),
                        "native": {"upright_m": src.tolist()}})
        return out

    def test_bone_lists(self):
        exact, spanning = native.transfer_bones()
        self.assertEqual(len(exact), 16)
        self.assertEqual(spanning, [(4, 5)])   # Neck -> Head spans SOMA's Neck2

    def test_accepts_matching_directions_and_refuses_a_bent_bone(self):
        rows = self.rows()
        report = native.check_transfer(rows)
        self.assertLess(report["exact_bone_deg_max"], 1e-9)
        rows[2]["rig_local_m"][8][0] += 0.05          # LeftForeArm moves: two bones bend
        with self.assertRaisesRegex(ValueError, "frame 52"):
            native.check_transfer(rows)

    def test_needs_native_rig_rows(self):
        rows = self.rows()
        rows[1]["rig"] = "c2"
        with self.assertRaisesRegex(ValueError, "native rig"):
            native.check_transfer(rows)


class CheckC5Tests(unittest.TestCase):
    """Whole-body constraints (C5) checked from the logged rows alone."""

    def rows(self):
        rng = np.random.default_rng(9)
        base = rng.normal(size=(78, 3))
        base[1] = [0.0, 0.0, 0.9]                        # GEM-X hips 0.9 m up
        out = []
        for t in range(3):
            src = base.copy()
            src[:, :2] += 0.01 * t                       # the body slides; links keep their length
            k = 1.1
            hips = np.array([src[1, 0], src[1, 1], src[1, 2] * k])
            rig = hips + k * (src[np.asarray(native.KINETICA_SOMA) + 1] - src[1])   # every target met
            c5 = {"stop": "converged", "iterations": 3, "accepted": 3, "rejected": 0,
                  "cost_before": {"total": 1e-3}, "cost_after": {"total": 1e-4},
                  "limits_before": [], "limits_after": [], "pelvis_shift_m": [0.0, 0.0, 0.0],
                  "target_cm_before_after": {n: [1.0, 0.0] for n in native.KINETICA_NAMES}}
            out.append({"frame": 10 + t, "rig": "native_c5", "rig_local_m": rig.tolist(),
                        "native": {"upright_m": src.tolist()}, "c5": c5})
        return out

    def test_accepts_a_consistent_run(self):
        report = native.check_c5(self.rows())
        self.assertLess(report["target_rebuild_mm"], 1e-9)
        self.assertLess(report["bone_deg_from_gemx"]["max"], 1e-6)

    def test_refuses_a_worse_end_or_a_broken_hard_limit(self):
        rows = self.rows()
        rows[1]["c5"]["cost_after"]["total"] = 2e-3
        with self.assertRaisesRegex(ValueError, "worse"):
            native.check_c5(rows)
        rows = self.rows()
        rows[2]["c5"]["limits_after"] = [{"joint": "LeftLeg", "what": "bend", "hard": True}]
        with self.assertRaisesRegex(ValueError, "hard joint limit"):
            native.check_c5(rows)

    def test_refuses_a_stretched_bone_or_a_misreported_target(self):
        rows = self.rows()
        rows[1]["rig_local_m"][9][0] += 0.01             # LeftHand moves off its forearm's length
        with self.assertRaisesRegex(ValueError, "changes length"):
            native.check_c5(rows)
        rows = self.rows()
        rows[0]["c5"]["target_cm_before_after"]["RightFoot"] = [1.0, 0.5]
        with self.assertRaisesRegex(ValueError, "rebuilt targets"):
            native.check_c5(rows)

    def test_refuses_a_bone_turned_far_from_gemx(self):
        rows = self.rows()
        for r in rows:                                   # fold each left hand back along its forearm
            rig = np.asarray(r["rig_local_m"])
            forearm = rig[9] - rig[8]
            rig[9] = rig[8] - forearm                    # same length, opposite direction
            r["rig_local_m"] = rig.tolist()
        with self.assertRaisesRegex(ValueError, "degrees off GEM-X"):
            native.check_c5(rows)


class CheckC6Tests(unittest.TestCase):
    """Planted feet (C6) checked from the logged rows alone."""

    def rows(self):
        rows = CheckC5Tests().rows()
        anchor = [0.30, 0.10, 0.0]
        for i, r in enumerate(rows):
            r["rig"] = "native_c6"
            toe = [anchor[0] + 0.001 * i, anchor[1], anchor[2]]        # held to within a millimetre
            free = [0.5, -0.1, 0.2]
            soles = {"left": {"heel": [0.05, 0.1, 0.0], "toe": toe}, "right": {"heel": free, "toe": free}}
            r["c6"] = {"state": ["toe_pivot", "airborne"], "heel_weight": [0.0, 0.0], "toe_weight": [1.0, 0.0],
                       "why": ["", ""], "root_change_m": [0.0, 0.0, 0.0],
                       "anchors_m": {"left_heel": None, "left_toe": anchor, "right_heel": None, "right_toe": None},
                       "soles_before_m": {"left": {"heel": [0.0, 0.1, 0.0], "toe": [0.3 + 0.05 * i, 0.1, 0.0]},
                                          "right": {"heel": free, "toe": free}},
                       "soles_after_m": soles}
            del r["c5"]["target_cm_before_after"]["LeftToeBase"]   # replaced by the held toe
        return rows

    def test_accepts_a_held_toe_and_reports_the_slip_it_removed(self):
        rows = self.rows()
        native.check_c5(rows)
        report = native.check_c6(rows)
        self.assertEqual(report["held_point_frames"], 3)
        self.assertEqual(report["held_slip_m"]["pairs"], 2)
        self.assertAlmostEqual(report["held_slip_m"]["before"]["median"], 0.05)
        self.assertAlmostEqual(report["held_slip_m"]["after"]["max"], 0.001)

    def test_a_missing_target_is_only_excused_while_that_point_is_held(self):
        rows = self.rows()
        rows[1]["c6"]["toe_weight"][0] = 0.5
        rows[1]["c6"]["state"][0] = "release"
        with self.assertRaisesRegex(ValueError, "No target error logged for LeftToeBase"):
            native.check_c5(rows)

    def test_refuses_a_sliding_or_unanchored_or_airborne_hold(self):
        rows = self.rows()
        rows[2]["c6"]["soles_after_m"]["left"]["toe"] = [0.315, 0.10, 0.0]   # 1.5 cm off, 1.4 cm slide
        with self.assertRaisesRegex(ValueError, "slides"):
            native.check_c6(rows)
        rows = self.rows()
        rows[2]["c6"]["soles_after_m"]["left"]["toe"] = [0.30, 0.10, 0.05]  # 5 cm above its anchor
        with self.assertRaisesRegex(ValueError, "off its anchor"):
            native.check_c6(rows)
        rows = self.rows()
        rows[0]["c6"]["anchors_m"]["left_toe"] = None
        with self.assertRaisesRegex(ValueError, "no anchor"):
            native.check_c6(rows)
        rows = self.rows()
        rows[0]["c6"]["state"][0] = "airborne"
        with self.assertRaisesRegex(ValueError, "airborne foot is held"):
            native.check_c6(rows)

    def test_a_raised_body_keeps_gemx_scale_for_the_targets(self):
        rows = self.rows()
        for r in rows:                                   # C6 lifted the whole body 4 cm
            r["c6"]["root_change_m"] = [0.0, 0.0, 0.04]
            r["rig_local_m"] = (np.asarray(r["rig_local_m"]) + [0.0, 0.0, 0.04]).tolist()
        self.assertLess(native.check_c5(rows)["target_rebuild_mm"], 1e-9)


class CheckC7Tests(unittest.TestCase):
    """Smoothing records: present on every frame, finite, within limits, consecutive."""

    @staticmethod
    def rows(n=8):
        out = []
        for i in range(n):
            joints = [[0.01 * j, 0.0, 0.02 * j + 0.001 * i * i] for j in range(22)]
            out.append({"frame": 100 + i, "rig": "native_c7", "rig_local_m": joints,
                        "c7": {"largest_turn_deg": 2.0, "hips_move_m": 0.01, "foot_lock_move_m": 0.005, "cutoff_hz": 6.0}})
        return out

    def test_accepts_a_smoothed_run_and_reports_its_jerk(self):
        report = native.check_c7(self.rows())
        self.assertEqual(report["frames"], 8)
        self.assertAlmostEqual(report["largest_turn_deg_max"], 2.0)
        self.assertAlmostEqual(report["jerk_mm_per_frame3"]["median"], 0.0, places=6)   # a parabola has no jerk

    def test_refuses_missing_records_gaps_and_large_changes(self):
        rows = self.rows()
        del rows[3]["c7"]
        with self.assertRaises(ValueError):
            native.check_c7(rows)
        rows = self.rows()
        rows[4]["frame"] += 1
        with self.assertRaises(ValueError):
            native.check_c7(rows)
        rows = self.rows()
        rows[2]["c7"]["largest_turn_deg"] = native.C7_TURN_LIMIT_DEG + 1
        with self.assertRaises(ValueError):
            native.check_c7(rows)
        rows = self.rows()
        rows[5]["c7"]["foot_lock_move_m"] = float("nan")
        with self.assertRaises(ValueError):
            native.check_c7(rows)
        rows = self.rows()
        rows[1]["c7"]["hips_move_m"] = 0.2
        with self.assertRaises(ValueError):
            native.check_c7(rows)


class CheckPitchPlaybackTests(unittest.TestCase):
    """Native rotations on the pitch are rebuilt from the motion file and the motion record."""

    def setUp(self):
        rng = np.random.default_rng(7)
        joints, count = len(native.PUBLIC_PARENTS), 7
        orient = native.rotation_matrices(rng.normal(size=(joints, 3)) * 0.7)
        orient[0] = np.eye(3)
        offsets = rng.normal(size=(joints, 3)) * 0.08
        go = rng.normal(size=(count, 3)) * 0.5
        pose = rng.normal(size=(count, 228)) * 0.3
        transl = np.c_[rng.normal(size=(count, 2)) * 0.1, np.full(count, 30.0)]
        local = native.native_local_rotations(go, pose, orient)
        world = native.forward_kinematics(local, offsets, transl)
        camera = world[:, 1:, :3, 3]
        scale = 1.07
        frames, placements, rows = [], [], []
        raw_pitch = []
        for t in range(count):
            R = native.rotation_matrices(np.array([1.4 + 0.01 * t, -0.3, 0.2]))
            centre = np.array([-10.0 + t, 40.0, 18.0])
            k = 0.97 + 0.01 * t
            frames.append({"frame": 500 + t, "joints_cam_m": camera[t].tolist(),
                           "camera": {"world_to_camera": R.ravel().tolist(), "xyz_m": centre.tolist()},
                           "soma_incam": {"global_orient": go[t].tolist(), "body_pose": pose[t].tolist(),
                                          "transl": transl[t].tolist()}})
            p = world[t, :, :3, 3]
            pitch = scale * (p + p[1] * (k - 1)) @ R + centre
            if t == 3:   # an uncalibrated frame: not placed, so a gap
                placements.append({"frame": 500 + t, "placement": None})
                continue
            placements.append({"frame": 500 + t, "placement": {"joints_pitch_m": pitch[1:].tolist(),
                                                               "depth_correction": k}})
            raw_pitch.append(_matrix_to_wxyz(R.T[None] @ world[t, :, :3, :3]))
            rows.append({"frame": 500 + t, "cut": t == 5, "native": {
                "local_wxyz": None, "pitch_wxyz": None, "pitch_m": pitch.tolist(),
                "check_vs_saved_mm": 0.0, "check_vs_placed_mm": 0.0}})
        self.local = [_matrix_to_wxyz(local[r["frame"] - 500]) for r in rows]
        self.raw_pitch = raw_pitch
        self.doc = {"soma_rest": {"joint_orient": orient.reshape(-1, 9).tolist(), "rest_offsets_m": offsets.tolist()},
                    "joint_names": native.NAMES, "frames": frames}
        self.record = {"body_scale": scale, "frames": placements}
        self.rows = rows
        self.fill(self.rows)

    def fill(self, rows):
        """Signs continuous within each run (frames 500-502, 504, 505-506: a gap, then a cut)."""
        runs = [(0, 3), (3, 4), (4, 6)]
        for a, b in runs:
            loc = _continuous(np.asarray(self.local[a:b]))
            pit = _continuous(np.asarray(self.raw_pitch[a:b]))
            for i in range(a, b):
                rows[i]["native"]["local_wxyz"] = loc[i - a].tolist()
                rows[i]["native"]["pitch_wxyz"] = pit[i - a].tolist()

    def rows_copy(self):
        return json.loads(json.dumps(self.rows))

    def test_accepts_faithful_playback(self):
        report = native.check_pitch_playback(self.doc, self.record, self.rows)
        self.assertEqual(report["frames"], 6)
        self.assertEqual(report["runs"], 3)
        self.assertLess(report["pitch_m_mm_max"], 1e-6)
        self.assertLess(report["placed_joints_mm_max"], 1e-6)
        self.assertLess(report["pitch_wxyz_deg_max"], 1e-4)

    def test_a_sign_may_reset_after_a_gap_or_cut_but_not_within_a_run(self):
        rows = self.rows_copy()
        for i in (3, 4):   # first frame after the gap, first frame of the cut's run
            rows[i]["native"]["pitch_wxyz"] = [[-v for v in q] for q in rows[i]["native"]["pitch_wxyz"]]
        rows[5]["native"]["pitch_wxyz"] = [[-v for v in q] for q in rows[5]["native"]["pitch_wxyz"]]
        native.check_pitch_playback(self.doc, self.record, rows)
        rows[1]["native"]["pitch_wxyz"][9] = [-v for v in rows[1]["native"]["pitch_wxyz"][9]]
        with self.assertRaisesRegex(ValueError, "pitch_wxyz changes sign at frame 501, joint 9"):
            native.check_pitch_playback(self.doc, self.record, rows)

    def test_a_moved_joint_is_refused(self):
        rows = self.rows_copy()
        rows[2]["native"]["pitch_m"][20][1] += 0.0011
        with self.assertRaisesRegex(ValueError, "pitch_m is 1.100 mm off at frame 502, joint 20"):
            native.check_pitch_playback(self.doc, self.record, rows)

    def test_a_turned_joint_is_refused(self):
        rows = self.rows_copy()
        q = np.asarray(rows[4]["native"]["pitch_wxyz"][30])
        turn = np.array([np.cos(np.radians(0.1)), np.sin(np.radians(0.1)), 0, 0])   # 0.2 degrees
        w1, x1, y1, z1 = turn
        w2, x2, y2, z2 = q
        rows[4]["native"]["pitch_wxyz"][30] = [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                                               w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]
        with self.assertRaisesRegex(ValueError, "pitch_wxyz is 0.200 degrees off at frame 505, joint 30"):
            native.check_pitch_playback(self.doc, self.record, rows)

    def test_a_record_that_disagrees_with_the_camera_is_refused(self):
        record = json.loads(json.dumps(self.record))
        record["frames"][1]["placement"]["joints_pitch_m"][4][2] += 0.002
        with self.assertRaisesRegex(ValueError, "2.000 mm from the placed joints at frame 501, joint 5"):
            native.check_pitch_playback(self.doc, record, self.rows)

    def test_a_missing_placed_frame_is_refused(self):
        with self.assertRaisesRegex(ValueError, "exactly the placed frames"):
            native.check_pitch_playback(self.doc, self.record, self.rows_copy()[:-1])
