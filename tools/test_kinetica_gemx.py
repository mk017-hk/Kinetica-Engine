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


class Timing(unittest.TestCase):
    def test_prints_each_named_step_and_sums_every_step(self):
        lines = []
        watch = gx.Stopwatch(lines.append)
        with watch.step("keypoints", "GEM-X 1/4: 2D keypoints"):
            pass
        with watch.step("following"):   # timed, but prints nothing
            pass
        with watch.step("keypoints", "GEM-X 1/4: 2D keypoints"):
            pass
        self.assertEqual(lines[0], "GEM-X 1/4: 2D keypoints")
        self.assertRegex(lines[1], r"^  took \d+\.\d s$")
        self.assertEqual(len(lines), 4)
        self.assertRegex(watch.summary(),
                         r"^time: keypoints \d+\.\d s, following \d+\.\d s; in all \d+\.\d s$")

    def test_writes_long_steps_in_minutes(self):
        self.assertEqual(gx.duration(3.04), "3.0 s")
        self.assertEqual(gx.duration(187.4), "3 min 07 s")


if __name__ == "__main__":
    unittest.main()
