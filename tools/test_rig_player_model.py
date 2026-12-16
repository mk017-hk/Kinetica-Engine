"""Tests for tools/rig_player_model.py: refusals, and the weight clean-up that stops clothing tearing."""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig_player_model as rig  # noqa: E402


def glb(doc: dict) -> bytes:
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sII", b"glTF", 2, 20 + len(text)) + struct.pack("<I4s", len(text), b"JSON") + text


class Refusals(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_not_a_glb(self):
        with self.assertRaisesRegex(rig.Refusal, "not a glTF binary"):
            rig.Glb(self.write("a.glb", b"hello"))

    def test_already_rigged(self):
        with self.assertRaisesRegex(rig.Refusal, "already has a skeleton"):
            rig.Glb(self.write("b.glb", glb({"asset": {"version": "2.0"}, "skins": [{"joints": [0]}]})))

    def test_compressed(self):
        with self.assertRaisesRegex(rig.Refusal, "extensions"):
            rig.Glb(self.write("c.glb", glb({"asset": {"version": "2.0"},
                                             "extensionsRequired": ["KHR_draco_mesh_compression"]})))

    def test_not_a_person_in_metres(self):
        import numpy as np
        tall = np.array([[0, 0, 0], [0, 180, 0]], dtype=float)   # centimetres
        with self.assertRaisesRegex(rig.Refusal, "metres"):
            rig.place_joints(tall)

    def test_will_not_overwrite(self):
        existing = self.write("out.glb", b"keep me")
        with self.assertRaisesRegex(rig.Refusal, "exists"):
            rig.main([str(self.write("in.glb", b"x")), str(existing)])


def sheet(nx, ny, step):
    """A flat grid of points in the x-y plane and its triangles."""
    import numpy as np
    xs, ys = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step)
    points = np.c_[xs.ravel(), ys.ravel(), np.zeros(nx * ny)]
    tri = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            tri += [(a, a + 1, a + nx), (a + 1, a + nx + 1, a + nx)]
    return points, np.array(tri)


def tube(radius, length, around=16, along=10):
    """A closed-round open-ended tube along +y, centred on the y axis."""
    import numpy as np
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    y = np.linspace(0, length, along)
    points = np.array([[radius * np.cos(t), h, radius * np.sin(t)] for h in y for t in a])
    tri = []
    for j in range(along - 1):
        for i in range(around):
            p, q = j * around + i, j * around + (i + 1) % around
            tri += [(p, q, p + around), (q, q + around, p + around)]
    return points, np.array(tri)


class WeightCleanUp(unittest.TestCase):
    def test_surface_blur_spreads_a_hard_edge_and_keeps_sums(self):
        import numpy as np
        points, tri = sheet(30, 3, 0.02)          # 58 cm long strip
        w = np.zeros((len(points), 2))
        left = points[:, 0] < 0.29
        w[left, 0], w[~left, 1] = 1.0, 1.0
        out = rig.smooth_on_surface(w, tri, points, 0.08)
        np.testing.assert_allclose(out.sum(1), 1.0, atol=1e-6)
        step = np.abs(np.diff(out[:30, 0]))       # one row along the strip
        self.assertLess(step.max(), 0.25)         # was a jump of 1 across one edge
        self.assertGreater(out[0, 0], 0.95)       # far ends barely change
        self.assertLess(out[29, 0], 0.05)

    def test_blur_does_not_mix_pieces_that_share_no_edge(self):
        import numpy as np
        a, ta = sheet(5, 5, 0.02)
        b, tb = sheet(5, 5, 0.02)
        points = np.r_[a, b + [0, 0, 0.001]]     # a sleeve lying on an arm
        tri = np.r_[ta, tb + len(a)]
        w = np.zeros((len(points), 2))
        w[:len(a), 0], w[len(a):, 1] = 1.0, 1.0
        out = rig.smooth_on_surface(w, tri, points, 0.08)
        np.testing.assert_allclose(out, w, atol=1e-9)

    def test_limb_fades_out_along_the_surface_beyond_where_it_is_wrapped(self):
        import numpy as np
        points, tri = sheet(40, 3, 0.01)          # 39 cm strip of shirt
        arm, spine = rig.JOINTS.index("LeftArm"), rig.JOINTS.index("Spine2")
        nearest = np.where(points[:, 0] < 0.005, arm, spine)   # the arm owns one edge
        w = np.zeros((len(points), len(rig.JOINTS)))
        w[:, arm], w[:, spine] = 0.5, 0.5
        rig.limit_limb_reach(w, nearest, tri, np.zeros(len(tri), dtype=int), points, (0.05, 0.15))
        x = points[:, 0]
        np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-9)
        np.testing.assert_allclose(w[x < 0.045, arm], 0.5, atol=1e-9)
        np.testing.assert_allclose(w[x > 0.155, arm], 0.0, atol=1e-9)
        middle = w[(x > 0.06) & (x < 0.14) & (points[:, 1] == 0), arm]
        self.assertTrue(np.all(np.diff(middle) < 0))   # a gradual fade, not a step

    def _unwrap(self, points, tri):
        import numpy as np
        arm, spine = rig.JOINTS.index("LeftArm"), rig.JOINTS.index("Spine2")
        segs = [(arm, np.array([0.0, -0.1, 0.0]), np.array([0.0, 0.5, 0.0])),
                (spine, np.array([0.3, -0.1, 0.0]), np.array([0.3, 0.5, 0.0]))]
        dist, closest = rig.closest_on_segments(points, segs)
        nearest = np.full(len(points), arm)
        rig.unwrap_limbs(nearest, np.full(len(points), 0.05), tri, np.zeros(len(tri), dtype=int),
                         points, segs, dist, closest)
        return nearest, arm, spine

    def test_a_sleeve_that_wraps_the_arm_keeps_following_it(self):
        points, tri = tube(0.05, 0.3)
        nearest, arm, _ = self._unwrap(points, tri)
        self.assertTrue((nearest == arm).all())

    def test_shirt_beside_a_hanging_arm_follows_the_body_instead(self):
        import numpy as np
        points, tri = sheet(6, 10, 0.03)          # a flat patch beside the arm, nearer the arm
        points = points + [0.06, 0.0, 0.02]
        nearest, _, spine = self._unwrap(points, tri)
        self.assertTrue((nearest == spine).all())


class StraightSpine(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("KINETICA_PLAYER_GLB"), "set KINETICA_PLAYER_GLB to the player model")
    def test_spine_joints_lie_on_the_line_from_hips_to_neck(self):
        import numpy as np
        g = rig.Glb(Path(os.environ["KINETICA_PLAYER_GLB"]))
        joints = rig.place_joints(np.concatenate([p.positions for p in rig.read_parts(g)]))
        hips, neck = joints["Hips"], joints["Neck"]
        axis = (neck - hips) / np.linalg.norm(neck - hips)
        for name in rig.SPINE:
            off = joints[name] - hips
            self.assertLess(np.linalg.norm(off - (off @ axis) * axis), 1e-9, name)


class FittedKit(unittest.TestCase):
    def test_profile_rebuild_and_layer_isolation(self):
        import hashlib
        import numpy as np

        path = Path(__file__).resolve().parents[1] / "assets/player_model/player.glb"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), rig.KIT_SOURCE_SHA256)
        parts = rig.read_parts(rig.Glb(path))
        joints = rig.place_joints(np.concatenate([p.positions for p in parts]))
        skin = rig.fit_kit(parts, joints)
        for part, (indices, weights) in zip(parts, skin):
            self.assertTrue(np.isfinite(weights).all())
            self.assertTrue((weights >= 0).all())
            np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-6)
            x, y, _ = part.positions.T
            if part.name == "Legs":
                self.assertLess(y.max(), .72)
            if part.name == "Shirt":
                chest = (np.abs(x) < .04) & (y > 1.22)
                self.assertTrue(chest.any())
                allowed = [rig.JOINTS.index(b) for b in ("Hips", "Spine2")]
                self.assertTrue(np.isin(indices[chest][weights[chest] > 0], allowed).all())
            if part.name == "Shorts":
                for sign, name in [(1, "LeftUpLeg"), (-1, "RightUpLeg")]:
                    hem = (x * sign > .06) & (y < .69)
                    self.assertTrue(hem.any())
                    self.assertTrue((indices[hem, 0] == rig.JOINTS.index(name)).all())
                for bone in np.unique(indices[weights > 0]):
                    self.assertIn(rig.JOINTS[bone], ("LeftUpLeg", "RightUpLeg", "Hips"))

        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = Path(tmp) / "rebuilt.glb"
            rig.write_rigged(rig.Glb(path), parts, joints, skin, rebuilt, path.stem, fitted=True)
            self.assertEqual(rebuilt.read_bytes(), path.with_name("player_rigged.glb").read_bytes())


class FingerRig(unittest.TestCase):
    def test_split_synthetic_hand_both_sides(self):
        import numpy as np
        for sign in [1,-1]:
            points, edges = [], []
            for k in range(5):
                start=len(points)
                points.extend([[sign*.25, (.83 if k==0 else .74)+i*.003,.14-k*.025] for i in range(7)])
                edges.extend([[start+i,start+i+1] for i in range(6)])
                if k>1:
                    points.append([sign*.25,.84,.1])
                    edges.extend([[start,len(points)-1],[7,len(points)-1]])
            groups=rig.digit_groups(np.array(points),np.array(edges),sign,np.array([0,.906,0]))
            self.assertEqual([int(g.min()) for g in groups],[0,7,14,22,30])

    def test_only_distal_arms_change_and_all_digits_have_weight(self):
        import numpy as np
        path=Path(__file__).resolve().parents[1]/"assets/player_model/player.glb"
        parts=rig.read_parts(rig.Glb(path))
        joints=rig.place_joints(np.concatenate([p.positions for p in parts]))
        weights=rig.fit_kit(parts,joints)
        names, parents, ends=rig.hand_layout()
        self.assertEqual(len(names),54)
        for part,(indices,w) in zip(parts,weights):
            before,bw=rig.kit_weights(part)
            keep=part.positions[:,1]>1.19 if part.name=="Arms" else np.ones(len(indices),bool)
            for i in range(len(rig.JOINTS)):
                np.testing.assert_allclose(((indices==i)*w).sum(1)[keep],((before==i)*bw).sum(1)[keep],atol=1e-6)
            if part.name=="Arms":
                for i in range(22,54):
                    self.assertGreater(w[indices==i].sum(),0)
                    self.assertLess(parents[i],i)
                    self.assertGreater(joints[names[i]][0]*(1 if names[i].startswith("Left") else -1),0)


if __name__ == "__main__":
    unittest.main()
