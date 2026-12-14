"""Check 022 scaling, calibration isolation and paired reporting."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import layer_transfer as study


class LayerTests(unittest.TestCase):
    def test_scaling(self):
        rng = np.random.default_rng(42)
        pair = (rng.normal(size=(90, 64)), rng.normal(size=(90, 64)) * 100)
        z = study.states(pair, study.scales(pair))
        for key in study.LAYERS:
            self.assertAlmostEqual(float(np.mean((z[key] - z[key].mean(0)) ** 2)), 1)
        np.testing.assert_array_equal(z["joint"], np.hstack([z["first"], z["second"]]))

    def test_isolation(self):
        y = np.repeat(np.arange(10), 70)
        x = np.random.default_rng(42).random((len(y), 64))
        _, _, original, _ = study.prepare(820, x, y, fit=study.calibrate)
        x[y >= 6] = np.nan
        _, _, masked, _ = study.prepare(820, x, y, fit=study.calibrate)
        for a, b in zip(original, masked, strict=True):
            self.assertEqual(a[:2], b[:2])
            for key, layer in a[2].items():
                for p, q in zip(layer, b[2][key], strict=True):
                    self.assertFalse(p.flags.writeable)
                    self.assertTrue(np.isfinite(q).all())
                    np.testing.assert_array_equal(p, q)

    def test_paired(self):
        rows = [{"identity": {"first": v, "second": 0.5}} for v in (0.25, 0.5, 0.75, 1)]
        self.assertEqual(
            study.compare(rows, "identity", "first", "second"),
            {"gain": 0.125, "wins": 2, "losses": 1, "ties": 1},
        )

    def test_records(self):
        data = json.loads((ROOT / "results/layer_transfer.json").read_text())
        rows = data["runs"]
        self.assertEqual(
            [(r["seed"], r["donor_group"]) for r in rows],
            [(s, i) for s in range(820, 860) for i in range(2)],
        )
        self.assertEqual(data["summary"], study.summarize(rows))
        self.assertTrue(all(r["unchanged"] for r in rows))
