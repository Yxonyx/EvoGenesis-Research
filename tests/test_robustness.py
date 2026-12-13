"""Regression controls for reference noise and quadratic transport."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from correction import compare, correct, extract
from nonlinear import train
from robustness import perturbations, summarize, trial


class RobustnessTests(unittest.TestCase):
    def test_noise_magnitude(self):
        rng = np.random.default_rng(42)
        w = train(rng)[2]
        data = dict(perturbations(w, w, rng))
        self.assertEqual(len(data), 18)
        diff = data["all/0.003"] - data["clean"]
        np.testing.assert_allclose(
            np.linalg.norm(diff, axis=(-2, -1)) / np.linalg.norm(w, axis=(-2, -1)),
            0.003,
        )
        np.testing.assert_array_equal(data["scales/0.001"][:, :3], data["clean"][:, :3])

    def test_exact_correction(self):
        rng = np.random.default_rng(203)
        enc, _, w = train(rng)
        x = rng.uniform(-1, 1, (3, 256))
        for restricted in (False, True):
            q = extract(w[4], restricted)
            v = correct(enc(x), q, -1)
            np.testing.assert_allclose(v, 2 * enc(x / 2) * 2 - enc(x), atol=1e-10)
            np.testing.assert_allclose(correct(v, q, 1), enc(x), atol=1e-10)

    def test_summary(self):
        for name, methods in [
            ("robustness", ("cutoff", "rank3")),
            ("correction", ("rank3", "quadratic", "restricted")),
        ]:
            d = json.loads((ROOT / "results" / f"{name}.json").read_text())
            self.assertEqual(len(d["runs"]), 40)
            self.assertEqual(summarize(d["runs"], methods), d["summary"])
            for cond in d["summary"].values():
                for stats in cond.values():
                    for check in ("single", "eight"):
                        c = stats[check]
                        self.assertEqual(
                            stats["both"],
                            c["accepted"] - c["false_accepts"] + c["false_rejects"],
                        )

    def test_fresh_pair(self):
        r = trial(210, compare)["conditions"]
        for target in ("rotation", "shear"):
            self.assertLess(r["clean"]["quadratic"][target], 1e-8)
            self.assertLess(r["all/0.003"]["quadratic"][target], 0.01)
