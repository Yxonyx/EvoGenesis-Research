"""One-point controls on exact coordinates and recorded trials."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from ambiguity import bridges
from learned_transfer import rotation
from one_point import anchor


class AnchorTests(unittest.TestCase):
    def test_point_geometry(self):
        refs = [rotation(2, t) for t in (0.51, 1.12, -0.83)]
        change = rotation(1, 0.75)
        q, _ = bridges(refs, [change @ r @ change.T for r in refs], 1e-4)
        p = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(anchor(q, p, change @ p), change, atol=1e-10)
        z = np.array([0.0, 0.0, 1.0])
        self.assertIsNone(anchor(q, z, change @ z))
        self.assertIsNone(anchor(np.eye(9).reshape(9, 3, 3), p, change @ p))

    def test_recorded_controls(self):
        d = json.loads((ROOT / "results" / "one_point.json").read_text())
        self.assertEqual(len(d["replay"]), 20)
        self.assertEqual(len(d["fresh"]), 40)
        for r in d["replay"] + d["fresh"]:
            s = r["targets"]["x"]["scores"]
            self.assertLess(s["anchor"], 0.01)
            self.assertGreater(s["mismatch"], 0.01)
            self.assertGreater(s["unanchored"], 0.01)
            self.assertIsNone(s["axis"])
            self.assertIsNone(s["no_references"])
            self.assertLess(r["check_error"]["anchor"], 0.01)
            self.assertGreater(r["check_error"]["mismatch"], 0.01)
