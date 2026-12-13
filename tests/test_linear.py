"""CPU checks for the synthetic experiments and the published audit trail."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from ambiguity import bridges, transport
from learned_transfer import rotation, summarize, trial


class TransferTests(unittest.TestCase):
    def test_incomplete_coverage(self):
        for maps in [[], np.array([np.diag([1.0, 0.0, 0.0])])]:
            self.assertEqual(transport(maps, np.eye(3)), (None, None))

    def test_axis_ambiguity(self):
        refs = [rotation(2, a) for a in [0.51, 1.12, -0.83]]
        q, _ = bridges(refs, refs, 1e-8)
        self.assertEqual(len(q), 3)
        expected = rotation(2, 1.31)
        candidate, residual = transport(q, expected)
        np.testing.assert_allclose(candidate, expected, atol=1e-10)
        self.assertLess(residual, 1e-10)
        self.assertGreater(transport(q, rotation(0, 1.31))[1], 0.01)

    def test_independent_fit(self):
        r = trial(3, [2, 2, 2], attempts=5)
        self.assertEqual(r["maps"], 3)
        self.assertLess(r["targets"]["z"]["scores"]["all"], 0.01)
        self.assertGreater(r["targets"]["x"]["residual"], 0.01)

    def test_saved_reports(self):
        for stem in ["learned_transfer", "restarts"]:
            data = json.loads((ROOT / "results" / f"{stem}.json").read_text())
            self.assertEqual(len(data["runs"]), 40)
            self.assertEqual(summarize(data["runs"]), data["summary"])
            for row in data["runs"]:
                self.assertEqual(set(row["targets"]), {"x", "z"})
                self.assertEqual(
                    row["maps"] == 0,
                    all(t["scores"]["all"] is None for t in row["targets"].values()),
                )


if __name__ == "__main__":
    unittest.main()
