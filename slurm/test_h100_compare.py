import unittest

import numpy as np

from slurm.h100_compare import projections
from slurm.v100_scale import token_cycle


class TestH100(unittest.TestCase):
    def test_batch_replay(self):
        full = token_cycle(0, 256, 512, 50304, True)
        single = token_cycle(0, 32, 512, 50304, True)
        for x, y in zip(full, single, strict=True):
            np.testing.assert_array_equal(x[:, :32], y)

    def test_break_even(self):
        p = projections(725984, 113435)
        self.assertAlmostEqual(p["break_even_efficiency"], 0.8)
        case = next(s for s in p["scenarios"] if s["efficiency"] == 0.8)
        self.assertEqual(case["tokens_s"], 725984)
        self.assertEqual(case["minutes_saved"], 0)
        self.assertAlmostEqual(case["hours_10B"], 3.8262, places=4)
