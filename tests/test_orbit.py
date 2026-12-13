"""Regression tests for the two directions of the fitted bridge."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from nonlinear import terms
from orbit import (
    Bridge,
    coordinates,
    derivative,
    detrend,
    references,
    summarize,
    trajectory,
)
from point_check import paired


class OrbitTests(unittest.TestCase):
    def test_return_path(self):
        def linear(a, degree):
            w = np.zeros((3, terms(degree).shape[1]))
            w[:, :3] = np.diag(a)
            return w

        src = (linear([2, 3, 4], 5), linear([0.5, 1 / 3, 0.25], 5))
        dst = (linear([0.5, 1 / 3, 0.25], 5), linear([2, 3, 4], 5))
        bridge = Bridge(src, dst, np.roll(np.eye(3), 1, axis=0))
        x = np.random.default_rng(42).normal(size=(3, 8))
        np.testing.assert_allclose(
            bridge.execute(x, linear([1, 1, 1], 6)), x, atol=1e-10
        )

    def test_contraction(self):
        rng = np.random.default_rng(1)
        for family in ["tanh", "sine"]:
            e, d = coordinates(rng, family)
            x = rng.uniform(-1, 1, (3, 100))
            np.testing.assert_allclose(d(e(x)), x, atol=1e-12)
            refs = references((e, d), rng, 0.003)
            restored = detrend(refs)[-1]
            np.testing.assert_allclose(derivative(restored), np.eye(3) * 0.5, atol=1e-8)
            tangent, _ = trajectory(restored, e(x))
            np.testing.assert_allclose(tangent, derivative(e) @ x, atol=0.002)

    def test_reports(self):
        for stem, start in [("orbit", 220), ("drift", 260), ("point_check", 300)]:
            data = json.loads((ROOT / "results" / f"{stem}.json").read_text())
            self.assertEqual(
                [r["seed"] for r in data["runs"]], list(range(start, start + 40))
            )
            self.assertEqual(summarize(data["runs"]), data["summary"])
            if stem == "point_check":
                self.assertEqual(paired(data["runs"]), data["paired"])
                for stats in data["summary"].values():
                    for cond in ("clean", "distorted", "nonlinear"):
                        self.assertEqual(stats[cond]["mismatch"]["both"], 0)
