"""Check 020 calibration isolation and the pixel reconstruction control."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import future_heads as study
import pixel_audit


class FutureTests(unittest.TestCase):
    def test_isolation(self):
        y = np.repeat(np.arange(10), 70)
        x = np.random.default_rng(16).random((len(y), 64))
        parts, _, first, _ = study.prepare(740, x, y)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([idx for group in parts for idx in group])),
            np.arange(len(y)),
        )
        for i, (_, cal, _) in enumerate(parts[:2]):
            self.assertEqual(len(cal), 90)
            self.assertTrue(np.all(y[cal] // 3 == i))
        x[y >= 6] = np.nan
        _, _, second, _ = study.prepare(740, x, y)
        for a, b in zip(first, second, strict=True):
            for key in a:
                for u, v in zip(a[key], b[key], strict=True):
                    self.assertFalse(u.flags.writeable)
                    self.assertTrue(np.isfinite(v).all())
                    np.testing.assert_array_equal(u, v)

    def test_pixel_decoder(self):
        y = np.repeat(np.arange(10), 70)
        x = np.random.default_rng(17).random((len(y), 64))
        for row in pixel_audit.check(740, x, y):
            self.assertLess(row["max_abs_error"], 1e-8)

    def test_records(self):
        data = json.loads((ROOT / "results/future_heads.json").read_text())
        audit = json.loads((ROOT / "results/pixel_audit.json").read_text())
        self.assertEqual(data["summary"], study.summarize(data["runs"]))
        expected = [(seed, i) for seed in range(740, 780) for i in range(2)]
        for rows in [audit, data["runs"]]:
            self.assertEqual([(r["seed"], r["donor_group"]) for r in rows], expected)
        self.assertTrue(all(r["unchanged"] for r in data["runs"]))
        self.assertLess(max(r["max_abs_error"] for r in audit), 1e-8)
