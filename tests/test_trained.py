"""Test pilot recovery, split isolation and readout equivalence."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import digit_audit
import digit_transfer as digits
import pilot_paths as pilot


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


class TransferTests(unittest.TestCase):
    def test_pilot(self):
        k = np.arange(-5, 6)
        self.assertAlmostEqual(pilot.center(k, np.vstack([2 * k + 4, k + 2])), -2)
        self.assertEqual(pilot.choose(k, [0, 0, 1.8]), [5, 4, 7])
        data = read("pilot_paths")
        self.assertEqual([r["seed"] for r in data["runs"]], list(range(620, 700)))
        self.assertEqual(
            data["summary"],
            pilot.summarize(data["runs"], ("donor", "direct", *pilot.ARMS)),
        )

    def test_split(self):
        y = np.repeat(np.arange(10), 100)
        groups = digits.split(y, np.random.default_rng(7))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([a for g in groups for a in g])), np.arange(len(y))
        )
        for i, (train, cal, test) in enumerate(groups):
            self.assertEqual((len(train), len(cal), len(test)), (200, 150, 150))
            for part in (train, cal, test):
                self.assertTrue(np.all(y[part] // 5 == i))

    def test_equivalent_head(self):
        rng = np.random.default_rng(22)
        a, b, w, c = [rng.normal(size=s) for s in [(30, 12), (30, 14), (14, 5), (5,)]]
        a[:, 1] = a[:, 0]
        u = digits.fold(a, b, (w, c))
        v = digit_audit.regress(a, b @ w + c)
        for x, y in zip(u, v, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-10)

    def test_digits(self):
        data = read("digit_transfer")
        self.assertEqual(data["summary"], digits.summarize(data["runs"]))
        self.assertEqual(len(data["runs"]), 80)
        for r, a in zip(data["runs"], read("digit_audit"), strict=True):
            self.assertEqual(
                (r["seed"], r["donor_group"], r["real"]),
                (a["seed"], a["donor_group"], a["accuracy"]),
            )
            self.assertEqual(a["different_predictions"], 0)
            self.assertLess(a["max_absolute_difference"], 1e-8)
            self.assertTrue(r["unchanged"])
