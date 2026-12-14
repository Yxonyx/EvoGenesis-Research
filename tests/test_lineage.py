"""Audit the two-world intervention and separation of training and measurement."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import lineage as study


class LineageTests(unittest.TestCase):
    def test_isolation(self):
        y = np.repeat(np.arange(10), 100)
        x = np.random.default_rng(42).normal(size=(1000, 64))
        _, anchors, local, test = study.split(y, np.random.default_rng(860))
        self.assertEqual(
            len(np.unique(np.concatenate([anchors, local.ravel(), test.ravel()]))), 900
        )

        def trace(images):
            log = []
            update = study.update

            def record(*args):
                out = update(*args)
                log.append(out)
                return out

            with patch.object(study, "update", record):
                study.trial(860, images, y)
            return log

        old = trace(x)
        x[test] = np.nan
        new = trace(x)
        self.assertEqual(len(old), 5)
        for a, b in zip(old, new, strict=True):
            for k in study.METHODS:
                self.assertEqual(a[k].shape, (200, 2))
                self.assertTrue(np.all(np.isfinite(b[k])))
                np.testing.assert_array_equal(a[k], b[k])

    def test_separate_worlds(self):
        rng = np.random.default_rng(13)
        messages = {k: np.zeros((200, 2)) for k in study.METHODS}
        for i in range(5):
            a = rng.normal(size=(200, 32))
            local = rng.normal(size=(80, 32))
            y = study.targets(i, 80)
            np.testing.assert_array_equal(y[:, 1], y[:, 0] * (-1 if i == 0 else 1))
            decode = study.decoder(a)
            both = study.update(messages, i, a, local, y, decode)
            for w in range(2):
                single = study.update(
                    {k: v[:, w] for k, v in messages.items()},
                    i,
                    a,
                    local,
                    y[:, w],
                    decode,
                )
                for k in study.METHODS:
                    np.testing.assert_allclose(single[k], both[k][:, w], atol=1e-10)
            messages = both

    def test_saved_data(self):
        data = json.loads((ROOT / "results/lineage.json").read_text())
        rows = data["runs"]
        self.assertEqual([r["seed"] for r in rows], list(range(860, 940)))
        self.assertEqual(study.summarize(rows), data["summary"])
        for r in rows:
            for k, history in r["history"].items():
                self.assertEqual(history[0], r["history"]["last"][0])
                for i, item in enumerate(history):
                    self.assertAlmostEqual(
                        item["by_pair"][0],
                        0.5 + item["first_both"] - 0.5 * item["first_flips"],
                    )
                    if i and k == "last":
                        self.assertEqual(item["first_flips"] + item["other_flips"], 0)
