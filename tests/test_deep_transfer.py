"""Verify 021 isolation, feature factorization and stored comparisons."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import deep_transfer as study


class DeepTests(unittest.TestCase):
    def test_isolation_and_factorization(self):
        y = np.repeat(np.arange(10), 72)
        x = np.random.default_rng(42).random((len(y), 64))
        parts, models, maps, _ = study.prepare(780, x, y)
        missing = x.copy()
        missing[y >= 6] = np.nan
        _, _, masked, _ = study.prepare(780, missing, y)
        for i, bridge in enumerate(maps):
            for key, layer in bridge.items():
                for p, q in zip(layer, masked[i][key], strict=True):
                    self.assertFalse(p.flags.writeable)
                    self.assertTrue(np.isfinite(q).all())
                    np.testing.assert_array_equal(p, q)
            recipient, _, initial = models[1 - i]
            self.assertEqual(len(recipient), 4)
            for k in (0, 2):
                self.assertFalse(np.array_equal(recipient[k], initial[k]))
            z, _ = study.features(
                x[parts[2][2]], recipient, initial, models[i][0], bridge
            )
            np.testing.assert_allclose(z["primary"], z["first"], atol=1e-8)
            self.assertFalse(np.allclose(z["primary"], z["pixels"]))

    def test_records(self):
        data = json.loads((ROOT / "results/deep_transfer.json").read_text())
        rows = data["runs"]
        self.assertEqual(
            [(r["seed"], r["donor_group"]) for r in rows],
            [(s, i) for s in range(780, 820) for i in range(2)],
        )
        self.assertEqual(data["summary"], study.summarize(rows))
        for r in rows:
            self.assertTrue(r["unchanged"])
            self.assertLess(r["first_error"], 1e-8)
            for task in study.TASKS:
                self.assertEqual(r[task]["primary"], r[task]["first"])
