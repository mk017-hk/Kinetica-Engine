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
