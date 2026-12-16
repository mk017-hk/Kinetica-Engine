"""Tests for tools/kinetica_ball.py: ball path, placement and cones, without video or models."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinetica_ball as kb  # noqa: E402

# Camera 1.5 m up, looking along upright +x, tipped 20 degrees down.
# Camera axes: x right, y down, z forward.
_T = np.radians(20)
_FWD = np.array([np.cos(_T), 0, -np.sin(_T)])
_RIGHT = np.array([0, -1.0, 0])
_DOWN = np.cross(_FWD, _RIGHT)
ROT = np.stack([_RIGHT, _DOWN, _FWD], 1)   # upright = ROT @ camera + OFFSET
OFFSET = np.array([-4.0, 0.0, 1.5])
FOCAL, PRINCIPAL = 1000.0, (500.0, 500.0)


def project(p):
    c = ROT.T @ (np.asarray(p, float) - OFFSET)
    return FOCAL * c[0] / c[2] + PRINCIPAL[0], FOCAL * c[1] / c[2] + PRINCIPAL[1], c[2]


class PlacementTests(unittest.TestCase):
    def test_floor_point_inverts_projection(self):
        x, y, _ = project([1.0, 0.5, 0.0])
        p, depth = kb.floor_point(x, y, FOCAL, PRINCIPAL, ROT.ravel(), OFFSET)
        np.testing.assert_allclose(p, [1.0, 0.5, 0.0], atol=1e-9)
        self.assertGreater(depth, 0)

    def test_ball_on_the_grass_is_placed_on_the_grass(self):
        centre = [0.5, -0.3, 0.11]
        x, y, z = project(centre)
        p, how = kb.place(x, y, FOCAL * 0.22 / z, FOCAL, PRINCIPAL, ROT.ravel(), OFFSET)
        self.assertEqual(how, "ground")
        np.testing.assert_allclose(p, centre, atol=1e-6)

    def test_ball_high_in_the_air_is_placed_by_its_size(self):
        centre = [0.0, 0.0, 1.4]   # at head height: its line of sight hits the floor far behind
        x, y, z = project(centre)
        p, how = kb.place(x, y, FOCAL * 0.22 / z, FOCAL, PRINCIPAL, ROT.ravel(), OFFSET)
        self.assertEqual(how, "size")
        np.testing.assert_allclose(p, centre, atol=1e-3)


class PathTests(unittest.TestCase):
    def test_prefers_the_ball_at_the_players_feet_over_a_better_scored_far_one(self):
        cands = [[(0.9, 100, 100, 10, 10), (0.5, 300, 300, 10, 10)] for _ in range(5)]
        away = [[5.0, 0.3] for _ in range(5)]
        path = kb.choose_path(cands, away, [200.0] * 5)
        self.assertEqual(path, [1] * 5)

    def test_a_frame_with_no_candidate_is_missing(self):
        cands = [[(0.8, 300, 300, 10, 10)], [], [(0.8, 302, 300, 10, 10)]]
        path = kb.choose_path(cands, [[0.2], [], [0.2]], [200.0] * 3)
        self.assertEqual(path, [0, None, 0])

    def test_a_ball_the_player_never_reaches_is_dropped(self):
        cands = [[(0.9, 100, 100, 10, 10)] for _ in range(4)]
        away = [[3.3] for _ in range(4)]
        path = kb.keep_owned([0, 0, 0, 0], cands, away, [200.0] * 4)
        self.assertEqual(path, [None] * 4)
        kept = kb.keep_owned([0, 0, 0, 0], cands, [[3.3], [2.0], [0.8], [0.4]], [200.0] * 4)
        self.assertEqual(kept, [0] * 4)

    def test_short_gaps_are_bridged_long_ones_stay_missing(self):
        pts = [[0, 0, 0.11], None, None, [0.3, 0, 0.11]] + [None] * (kb.MAX_BRIDGE + 1) + [[1, 0, 0.11]]
        filled, states = kb.bridge(pts)
        self.assertEqual(states[:4], ["seen", "bridged", "bridged", "seen"])
        np.testing.assert_allclose(filled[1], [0.1, 0, 0.11])
        self.assertTrue(all(s == "missing" for s in states[4:-1]))
        self.assertIsNone(filled[5])


class ConeTests(unittest.TestCase):
    @staticmethod
    def pitch_with_cone(cx, base, w=40, h=22):
        import cv2
        img = np.zeros((300, 400, 3), np.uint8)
        img[:] = (40, 140, 60)   # grass (BGR)
        pts = np.array([[cx - w // 2, base], [cx + w // 2, base], [cx, base - h]], np.int32)
        cv2.fillPoly(img, [pts], (245, 245, 245))
        return img

    def test_finds_a_white_cone_on_grass(self):
        found = kb.find_cones(self.pitch_with_cone(200, 200))
        self.assertEqual(len(found), 1)
        cx, bottom, w, h, _ = found[0]
        self.assertAlmostEqual(cx, 200, delta=2)
        self.assertAlmostEqual(bottom, 201, delta=2)

    def test_a_white_line_marking_or_a_square_is_not_a_cone(self):
        import cv2
        img = self.pitch_with_cone(200, 200)
        img[:] = (40, 140, 60)
        cv2.rectangle(img, (20, 100), (380, 104), (245, 245, 245), -1)   # a line
        cv2.rectangle(img, (150, 200), (180, 220), (245, 245, 245), -1)  # a box: not narrower at the top
        self.assertEqual(kb.find_cones(img), [])

    def test_cones_are_followed_through_a_pan(self):
        # Two cones, the camera panning 35 px per sample: further than a
        # cone moves without prediction.
        frames = [[(50 + 35 * k, 200, 30, 18, (240,) * 3), (120 + 35 * k, 220, 30, 18, (240,) * 3)] for k in range(8)]
        frames[3].append((390, 40, 30, 18, (240,) * 3))   # a one-off glint
        tracks = kb.track_cones(frames)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(sorted(len(t) for t in tracks), [8, 8])
        self.assertAlmostEqual(kb.cone_at(tracks[0], 2.5)[0], 50 + 35 * 2.5, delta=1e-6)

    def test_running_median_removes_a_one_frame_jump_and_keeps_gaps(self):
        pts = [[1, 0, 0], [1, 0, 0], [9, 0, 0], [1, 0, 0], None, [1, 0, 0]]
        out = kb.running_median(pts)
        self.assertEqual(out[2], [1.0, 0.0, 0.0])
        self.assertIsNone(out[4])


if __name__ == "__main__":
    unittest.main()
