"""Finite-sample checks for the DEV-only paired-head diagnostic."""

import unittest
import numpy as np
import torch
from experiments.reach_dev.pool.lfcode.openfirst_fork_dev import Replay, contrast


class TestHeadFork(unittest.TestCase):
    def test_two_correct_groups(self):
        a = [0, 1] * 4
        np.testing.assert_allclose(contrast(a, a), [0, 4 / 7, 4 / 7, 0, 4 / 7])

    def test_one_correct_group_and_misses(self):
        a = [None, 0] * 4
        np.testing.assert_allclose(contrast(a, a), [2 / 7, 2 / 7, 0, 0, 0])
        np.testing.assert_allclose(contrast([None] * 8, [None] * 8), [0] * 5)

    def test_finite_sample_negative_estimates_preserved(self):
        a = [None, 0] * 4
        self.assertLess(contrast(a, a[::-1])[0], 0)
        self.assertEqual(contrast(a, a[::-1])[2], 0)

    def test_only_one_column_on_first_step(self):
        ids = torch.arange(8)
        probabilities = torch.arange(1, 11, dtype=torch.float) / 55

        def original(z):
            return dict(
                x0=torch.zeros((8, 4), dtype=torch.long),
                rank_probs=z,
                raw_probs=z,
                sample_probs=z,
            )

        replay = Replay({}, ids.tolist())
        f = replay.tokens(original)
        z = probabilities.expand(8, 4, -1)
        out = f(z)
        self.assertEqual(replay.n, 4)
        self.assertTrue(torch.equal(out["x0"][:, 0], ids))
        self.assertFalse(out["x0"][:, 1:].any())
        for name in ("raw", "sample", "rank"):
            self.assertTrue(
                torch.equal(out[f"chosen_{name}_probs"][:, 0], probabilities[ids])
            )
        self.assertFalse(f(z)["x0"].any())


if __name__ == "__main__":
    unittest.main()
