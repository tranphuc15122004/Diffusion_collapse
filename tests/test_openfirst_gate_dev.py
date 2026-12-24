"""Checks for the F3 DEV gate. Pure arithmetic, no model or benchmark cells."""

from itertools import combinations
from statistics import fmean
import unittest

from experiments.reach_dev.pool.lfcode.openfirst_gate_score import (
    expected,
    decide,
    pairs,
)


class Gate(unittest.TestCase):
    def test_eh_exact(self):
        for groups in [[], [0], [2, 3], [1, 1, 2, 4], [0, 0, 0, 0, 1, 1, 2, 2]]:
            for m in range(len(groups) + 1):
                brute = fmean(len(set(sub)) for sub in combinations(groups, m))
                self.assertAlmostEqual(expected(groups, m), brute)

    def test_keep_low_hit_prompts(self):
        def score(g):
            return dict(hits=g, acc=0, groups=0, recall=0, starts=0)

        for h in [[], [1]]:
            p = pairs(score(h), score([2, 3]))
            self.assertEqual(p["eh"], 0)
            self.assertIsNone(p["pair_diff"])

    def test_three_criteria(self):
        def check(lower=-3, det=1, eh=0.2, tlc=0.01):
            d = dict(
                det=dict(acc=[0, lower, 3], recall=[det]),
                egi=dict(eh=[eh]),
                tlc10=dict(recall=[tlc]),
            )
            return decide(d)[1]

        self.assertTrue(check())
        self.assertFalse(check(lower=-3.01))
        self.assertFalse(check(det=0))
        self.assertFalse(check(eh=0))
        self.assertFalse(check(tlc=0))


if __name__ == "__main__":
    unittest.main()
