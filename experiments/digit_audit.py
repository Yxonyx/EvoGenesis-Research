"""Verify logit regression equivalence and export one standalone recipient."""

import argparse
import json
from pathlib import Path

import numpy as np
from digit_transfer import ROOT, fold, hidden, logits, split, train


def regress(h, scores):
    x = h - h.mean(0)
    penalty = 0.001 * np.sum(x * x) / x.shape[1]
    # Independent augmented least squares implementation.
    a = np.vstack([x, np.sqrt(penalty) * np.eye(x.shape[1])])
    b = np.vstack([scores - scores.mean(0), np.zeros((x.shape[1], scores.shape[1]))])
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    return w, scores.mean(0) - h.mean(0) @ w


def audit(seed, x, y, export=None):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    splits = split(y, rng[0])
    models = [train(x[t], y[t] % 5, rng[j + 1]) for j, (t, _, _) in enumerate(splits)]
    errors = []
    for i in range(2):
        donor, head, _ = models[i]
        recipient, old, _ = models[1 - i]
        cal = splits[1 - i][1]
        test = splits[i][2]
        a = hidden(x[cal], recipient)
        b = hidden(x[cal], donor)
        added = fold(a, b, head)
        alternative = regress(a, logits(b, head))
        h = hidden(x[test], recipient)
        scores = logits(h, added)
        other = logits(h, alternative)
        errors.append(
            {
                "seed": seed,
                "donor_group": i,
                "max_absolute_difference": float(np.max(abs(scores - other))),
                "different_predictions": int(
                    np.sum(scores.argmax(1) != other.argmax(1))
                ),
                "accuracy": float(np.mean(scores.argmax(1) == y[test] % 5)),
            }
        )
        if export and i == 0:
            np.savez(
                export,
                encoder=recipient[0],
                bias=recipient[1],
                low=added[0],
                low_bias=added[1],
                high=old[0],
                high_bias=old[1],
            )
            with np.load(export, allow_pickle=False) as archive:
                for task, idx, expected in [
                    ("low", test, scores),
                    (
                        "high",
                        splits[1][2],
                        logits(hidden(x[splits[1][2]], recipient), old),
                    ),
                ]:
                    actual = logits(
                        hidden(x[idx], (archive["encoder"], archive["bias"])),
                        (archive[task], archive[task + "_bias"]),
                    )
                    np.testing.assert_array_equal(actual, expected)
    return errors


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export", type=Path, help="Save seed 700 recipient as a .npz file"
    )
    args = parser.parse_args()
    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [
        r
        for s in range(700, 740)
        for r in audit(s, x, y, args.export if s == 700 else None)
    ]
    print(
        max(r["max_absolute_difference"] for r in rows),
        sum(r["different_predictions"] for r in rows),
    )
    (ROOT / "results" / "digit_audit.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
