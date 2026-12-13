"""Check the ambiguity, path selection and paired outcomes."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import path_sampling as sampling
import paths


class PathTests(unittest.TestCase):
    def test_witness(self):
        w = paths.witness()
        self.assertGreater(w["minimum_derivative"], 0)
        self.assertLess(max([w["anchor_error"], *w["reference_errors"][:5]]), 1e-12)
        self.assertGreater(min(w["reference_errors"][5:]), 0.03)
        self.assertGreater(min(w["target_errors"].values()), 0.005)

    def test_rational_period(self):
        x = np.random.default_rng(42).normal(size=(3, 64))

        def warp(x):
            y = x.copy()
            y[2] += 0.015 * np.sin(16 * np.pi * x[2])
            return y

        actions = paths.physical(2, sampling.SETS["rational"])
        for action in actions:
            np.testing.assert_allclose(warp(action(x)), action(warp(x)), atol=1e-12)
        for i in [3, 5]:
            np.testing.assert_allclose(actions[i + 1](actions[i](x)), x, atol=1e-12)

    def test_selection_against_physical_rollout(self):
        for steps in sampling.SETS.values():
            pool = np.random.default_rng(41).integers(0, 3 + 2 * len(steps), (2048, 12))
            ids = sampling.select(pool, 0.75, steps, np.random.default_rng(15))
            self.assertEqual(len(set(ids)), 1024)
            levels = paths.rollout(
                np.hstack([paths.P, paths.P]), paths.physical(len(steps), steps), pool
            )[2]
            targets = np.random.default_rng(15).permutation(
                np.linspace(-1.35, 1.35, 1024)
            )
            for idx, target in zip(ids, targets, strict=True):
                dist = abs(levels - target)
                self.assertAlmostEqual(dist[idx], min(dist), places=11)
                levels[idx] = np.inf

    def test_records(self):
        for name, start, end in [
            ("paths", 460, 500),
            ("path_sampling", 500, 540),
            ("path_replication", 540, 620),
        ]:
            data = json.loads((ROOT / "results" / (name + ".json")).read_text())
            rows = data.pop("runs")
            self.assertEqual([r["seed"] for r in rows], list(range(start, end)))
            if name == "paths":
                self.assertEqual(data["summary"], paths.summarize(rows))
            else:
                sets = sampling.SETS if start == 500 else {"one": paths.STEPS[:1]}
                self.assertEqual(data, sampling.report(rows, sets))
