"""020. Fit both bridges before training any future task head."""

import argparse
import json
from pathlib import Path

import numpy as np
from digit_transfer import ROOT, hidden, logits, ridge_map, train

TASKS = {"identity": 4, "parity": 2}
METHODS = ("donor", "pre", "post", "random", "direct", "shuffle", "scores")


def partition(y, rng):
    groups = [rng.permutation(np.flatnonzero(y == k)) for k in range(10)]
    return [
        tuple(
            np.concatenate([g[s] for g in part])
            for s in (slice(60, None), slice(30, 60), slice(30))
        )
        for part in (groups[:3], groups[3:6], groups[6:])
    ]


def calibrate(images, recipient, initial, donor, rng):
    a = hidden(images, recipient)
    b = logits(images, donor)
    maps = {
        "pre": ridge_map(a, b),
        "post": ridge_map(a, np.maximum(b, 0)),
        "random": ridge_map(hidden(images, initial), b),
        "shuffle": ridge_map(a, rng.permutation(b)),
    }
    for pair in maps.values():
        for array in pair:
            array.setflags(write=False)
    return maps


def run_head(z, head):
    return logits(hidden(z, head[0]), head[1])


def labels(y, task):
    return y - 6 if task == "identity" else y % 2


def prepare(seed, x, y):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(9)]
    parts = partition(y, rng[0])
    models = [
        train(x[t], y[t] % 3, rng[i + 1], 3) for i, (t, _, _) in enumerate(parts[:2])
    ]
    maps = [
        calibrate(
            x[parts[1 - i][1]],
            models[1 - i][0],
            models[1 - i][2],
            models[i][0],
            rng[i + 3],
        )
        for i in range(2)
    ]
    return parts, models, maps, rng[5:]


def trial(seed, x, y, export=None):
    parts, models, maps, streams = prepare(seed, x, y)
    t, _, test = parts[2]
    rows = []
    for i, bridges in enumerate(maps):
        donor = models[i][0]
        recipient, old, initial = models[1 - i]
        _, cal, old_test = parts[1 - i]
        before = logits(hidden(x[old_test], recipient), old)
        a = hidden(x[test], recipient)
        features = {
            "direct": a,
            "donor": hidden(x[test], donor),
            "post": logits(a, bridges["post"]),
            "pre": hidden(a, bridges["pre"]),
            "shuffle": hidden(a, bridges["shuffle"]),
            "random": hidden(hidden(x[test], initial), bridges["random"]),
        }
        row = {"seed": seed, "donor_group": i}
        heads = {}
        for j, (task, n) in enumerate(TASKS.items()):
            head = train(
                hidden(x[t], donor), labels(y[t], task), streams[2 * i + j], n
            )[:2]
            heads[task] = head
            target = labels(y[test], task)
            row[task] = {
                key: float(np.mean(run_head(z, head).argmax(1) == target))
                for key, z in features.items()
            }
        after = logits(hidden(x[old_test], recipient), old)
        row["unchanged"] = bool(np.array_equal(before, after))
        row["old_accuracy"] = float(np.mean(after.argmax(1) == y[old_test] % 3))
        rows.append(row)
        if export and i == 0:
            layers = {"encoder": recipient, "old": old, "bridge": bridges["pre"]}
            for task, head in heads.items():
                layers[task + "_hidden"], layers[task] = head
            np.savez(
                export,
                **{
                    key + suffix: value
                    for key, pair in layers.items()
                    for suffix, value in zip(("_w", "_b"), pair, strict=True)
                },
            )
            with np.load(export, allow_pickle=False) as archive:
                np.testing.assert_array_equal(
                    predict(archive, x[old_test], "old"), before
                )
                for task, head in heads.items():
                    np.testing.assert_array_equal(
                        predict(archive, x[test], task), run_head(features["pre"], head)
                    )
        # Diagnostic only. Neither calibration nor primary predictions read these scores.
        for task, head in heads.items():
            comparator = ridge_map(
                hidden(x[cal], recipient), run_head(hidden(x[cal], donor), head)
            )
            row[task]["scores"] = float(
                np.mean(logits(a, comparator).argmax(1) == labels(y[test], task))
            )
    return rows


def predict(archive, x, task):
    def layer(key):
        return archive[key + "_w"], archive[key + "_b"]

    z = hidden(x, layer("encoder"))
    if task == "old":
        return logits(z, layer("old"))
    return run_head(hidden(z, layer("bridge")), (layer(task + "_hidden"), layer(task)))


def summarize(rows):
    result = {}
    for i in range(2):
        group = [r for r in rows if r["donor_group"] == i]
        stats = {
            "unchanged": sum(r["unchanged"] for r in group),
            "old_accuracy": float(np.mean([r["old_accuracy"] for r in group])),
        }
        for task in TASKS:
            stats[task] = {
                key: float(np.mean([r[task][key] for r in group])) for key in METHODS
            }
        result[str(i)] = stats
    return result


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [
        row
        for seed in range(740, 780)
        for row in trial(seed, x, y, args.export if seed == 740 else None)
    ]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "future_heads.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
