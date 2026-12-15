"""Tests for tools/rig_player_model.py: it refuses files it cannot rig, with a reason."""
import json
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


if __name__ == "__main__":
    unittest.main()
