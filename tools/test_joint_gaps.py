"""CPU checks for the private five-frame experiment. Fit test needs PyTorch."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_joint_gaps as gaps


def track():
    window = np.ones((11, 12, 3), dtype=float)
    t = np.arange(11)
    window[:, :, 0] = t[:, None] ** 2
    window[:, :, 1] = t[:, None] * 2
    return window


class JointGaps(unittest.TestCase):
    def test_hidden_joint_never_used_as_input(self):
        a = track()
        base, features = gaps.inputs(a, 10)
        a[3:8, 10] = np.nan
        masked = gaps.inputs(a, 10)
        np.testing.assert_array_equal(base, masked[0])
        np.testing.assert_array_equal(features, masked[1])
        np.testing.assert_allclose(base[:, 1], np.arange(3, 8)*2)
        np.testing.assert_allclose(features[:, 1, :], 0, atol=1e-12)

    def test_no_examples_with_hidden_labels(self):
        a = track()
        a[5, :, 2] = 0.
        with self.assertRaises(ValueError):
            gaps.examples([('a', a)])

    def test_refuses_to_estimate_with_unseen_parent_or_endpoint(self):
        for time, joint in [(5, 8), (8, 10), (0, 10)]:
            a = track()
            a[time, joint, 2] = .1
            self.assertIsNone(gaps.inputs(a, 10))

    def test_source_identity_and_overlapping_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ('a', 'b'):
                np.savez(p / name, first=5, sha256='0'*64, joints=track())
            for split in ('train', 'holdout'):
                other = 8 if split == 'train' else 9
                with self.assertRaisesRegex(ValueError, 'leakage'):
                    gaps.load_windows([('train', 'a.npz', 5, 8), (split, 'b.npz', other, 15)], p)

    def test_no_window_crosses_shots(self):
        with self.assertRaises(ValueError):
            gaps.examples([('a', track()[:6]), ('b', track()[6:])])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires PyTorch')
    def test_fit_and_inference_are_translation_invariant(self):
        a = track()
        data = gaps.examples([('a', a)])
        weights = gaps.fit(data).numpy()
        self.assertTrue(np.isfinite(weights).all())
        pred = gaps.predict(a, 10, weights)
        a[:, :, :2] += [100, -35]
        np.testing.assert_allclose(gaps.predict(a, 10, weights), pred + [100, -35])


if __name__ == '__main__':
    unittest.main()
