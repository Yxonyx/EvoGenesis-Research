"""Test shuffling, ambiguity and sign recovery independently of the readout."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import discovery as study
import orientation
import reorient


class DiscoveryTests(unittest.TestCase):
    def test_permutation_and_absence(self):
        rng = np.random.default_rng(2027)
        t = study.angles(rng)
        model = study.coordinates(rng, "sine")
        x = rng.uniform(-1, 1, (3, 32))
        ops, labels, rate = study.menu(model, t, rng, 0)
        for _ in range(5):
            idx = rng.permutation(len(ops))
            order, measured, _ = study.identify([ops[i] for i in idx], x)
            self.assertEqual([labels[idx[j]] for j in order], [0, 1, 2, 6])
            self.assertAlmostEqual(measured, rate, places=7)
        for mode in ("missing", "ambiguous"):
            bad = study.menu(model, t, rng, 0, mode)[0]
            self.assertIsNone(study.identify(bad, x))

    def test_new_orientation_case(self):
        row = reorient.trial(460)
        self.assertEqual(len(row["clean"]), 8)
        for item in row["clean"]:
            self.assertEqual(item["selected"], item["pattern"])

    def test_reports(self):
        for module, start in [(study, 340), (orientation, 380), (reorient, 420)]:
            data = json.loads(
                (ROOT / "results" / f"{module.__name__}.json").read_text()
            )
            self.assertEqual(
                [r["seed"] for r in data["runs"]], list(range(start, start + 40))
            )
            self.assertEqual(module.summarize(data["runs"]), data["summary"])
            if module is reorient:
                for r in data["runs"]:
                    for cond in ("clean", "distorted"):
                        self.assertEqual(
                            [tuple(i["pattern"]) for i in r[cond]], reorient.SIGNS
                        )
