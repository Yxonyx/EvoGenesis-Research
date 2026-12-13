"""Checks for nonlinear transfer and failure accounting."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from nonlinear import apply, features, summarize, train, trial


class NonlinearTests(unittest.TestCase):
    def test_linear_terms_first_and_origin_fixed(self):
        x = np.array([[0.2, 0], [0.4, 0], [0.8, 0]])
        y = features(x, 8)
        self.assertEqual(y.shape, (164, 2))
        np.testing.assert_array_equal(y[:3], x)
        np.testing.assert_array_equal(y[:, 1], np.zeros(164))

    def test_curvature_and_reference_scaling(self):
        enc, dec, w = train(np.random.default_rng(42))
        x = np.random.default_rng(43).uniform(-1, 1, (3, 32))
        self.assertGreater(np.linalg.norm(enc(2 * x) - 2 * enc(x)), 0.01)
        np.testing.assert_allclose(apply(dec, enc(x), 2), x, atol=1e-8)
        np.testing.assert_allclose(apply(w[3], enc(x), 4), enc(0.5 * x), atol=1e-8)
        np.testing.assert_allclose(apply(w[4], enc(x), 4), enc(2 * x), atol=1e-8)

    def test_unseen_seed(self):
        result = trial(120)
        for scores in result["scores"].values():
            self.assertLess(scores["depth10"], 0.01)
            self.assertGreater(scores["mismatch"], 0.01)

    def test_recorded_failures(self):
        d = json.loads((ROOT / "results" / "nonlinear.json").read_text())
        self.assertEqual([r["seed"] for r in d["runs"]], list(range(80, 120)))
        self.assertEqual(summarize(d["runs"]), d["summary"])
        for scores in d["summary"].values():
            self.assertEqual(scores["axis"]["passed"], 0)
            self.assertLess(scores["axis"]["attempted"], 40)
            self.assertEqual(scores["depth10"]["nonfinite"], 0)
