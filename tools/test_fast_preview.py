"""Check command routing without loading model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import fast_preview


class BodyPipeline(unittest.TestCase):
    def execute(self, duration):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.mp4"
            src.touch()
            model = root / "model.glb"
            model.touch()
            out = root / "out"
            commands = []
            def run(cmd, **options):
                commands.append(cmd)
                if len(commands) == 2:
                    (out / "motion.json").write_text(json.dumps({
                        "body_only": True, "frames": [{"frame": 20+i} for i in range(duration)]}))
            args = ["fast_preview", str(src), str(out), "--preview", sys.executable,
                    "--device", "cpu", "--body-only", "--seed-px", "20:300,500",
                    "--start", "20", "--frames", "8", "--player-model", str(model)]
            with patch.object(sys, "argv", args), patch.object(fast_preview.subprocess, "run", run):
                fast_preview.main()
            return commands

    def test_original_video_used_to_generate_and_play_motion(self):
        measure, reconstruct, render, check = self.execute(8)
        self.assertEqual(measure[-2:], ("--measure", "body"))
        self.assertIn("--body-only", reconstruct)
        self.assertEqual(measure[1], reconstruct[2])
        self.assertEqual(render[1], measure[1])
        self.assertIn("--player-model", render)
        self.assertNotIn("--reuse", render)
        self.assertNotIn("--start", render)
        self.assertEqual(render[-1], check[-1])

    def test_truncated_track_stops_before_render(self):
        with self.assertRaisesRegex(ValueError, "cover"):
            self.execute(7)
