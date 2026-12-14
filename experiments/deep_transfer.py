"""021. Compare feature and pixel reconstruction in two-layer encoders."""

import json

import numpy as np
from digit_transfer import ROOT, hidden, logits, ridge_map, train
from future_heads import TASKS, labels, partition, run_head

CONTROLS = ("pixels", "clipped", "random")


def encode(x, model):
    return hidden(hidden(x, model[:2]), model[2:])


def calibrate(x, recipient, initial, donor, rng):
    a = encode(x, recipient)
    first = hidden(x, donor[:2])
    b = logits(first, donor[2:])
    maps = {
        "primary": ridge_map(a, b),
        "first": ridge_map(a, first),
        "pixels": ridge_map(a, x),
        "random": ridge_map(encode(x, initial), b),
        "shuffle": ridge_map(a, rng.permutation(b)),
    }
    for layer in maps.values():
        for param in layer:
            param.setflags(write=False)
    return maps


def prepare(seed, x, y, fit=calibrate):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(9)]
    parts = partition(y, streams[0])
    models = [
        train(x[t], y[t] % 3, streams[j + 1], 3, deep=True)
        for j, (t, _, _) in enumerate(parts[:2])
    ]
    maps = [
        fit(
            x[parts[1 - i][1]],
            models[1 - i][0],
            models[1 - i][2],
            models[i][0],
            streams[i + 3],
        )
        for i in range(2)
    ]
    return parts, models, maps, streams[5:]


def features(x, recipient, initial, donor, maps):
    a = encode(x, recipient)
    pixels = logits(a, maps["pixels"])
    z = {
        "primary": hidden(a, maps["primary"]),
        "pixels": encode(pixels, donor),
        "clipped": encode(np.clip(pixels, 0, 1), donor),
        "first": hidden(logits(a, maps["first"]), donor[2:]),
        "direct": a,
        "donor": encode(x, donor),
        "random": hidden(encode(x, initial), maps["random"]),
        "shuffle": hidden(a, maps["shuffle"]),
    }
    return z, float(np.sqrt(np.mean((pixels - x) ** 2)))


def trial(seed, x, y):
    parts, models, bridges, streams = prepare(seed, x, y)
    t, _, test = parts[2]
    rows = []
    for i, maps in enumerate(bridges):
        recipient, old, initial = models[1 - i]
        donor = models[i][0]
        old_x = x[parts[1 - i][2]]
        before = logits(encode(old_x, recipient), old)
        z, rmse = features(x[test], recipient, initial, donor, maps)
        row = {
            "seed": seed,
            "donor_group": i,
            "rmse": rmse,
            "first_error": float(np.max(abs(z["primary"] - z["first"]))),
        }
        for j, (task, n) in enumerate(TASKS.items()):
            head = train(
                encode(x[t], donor), labels(y[t], task), streams[2 * i + j], n
            )[:2]
            preds = {key: run_head(v, head).argmax(1) for key, v in z.items()}
            row[task] = {
                key: float(np.mean(pred == labels(y[test], task)))
                for key, pred in preds.items()
            }
            row[task + "_disagreement"] = {
                key: float(np.mean(preds["primary"] != preds[key]))
                for key in ("pixels", "clipped")
            }
        row["unchanged"] = bool(
            np.array_equal(before, logits(encode(old_x, recipient), old))
        )
        rows.append(row)
    return rows


def summarize(rows):
    out = {}
    for i in range(2):
        group = [r for r in rows if r["donor_group"] == i]
        stats = {
            "rmse": float(np.mean([r["rmse"] for r in group])),
            "first_error": max(r["first_error"] for r in group),
            "unchanged": sum(r["unchanged"] for r in group),
        }
        passed = stats["unchanged"] == len(group)
        for task in TASKS:
            means = {
                key: float(np.mean([r[task][key] for r in group]))
                for key in group[0][task]
            }
            stats[task] = means
            passed &= means["primary"] >= 0.8
            pairs = {}
            for key in CONTROLS:
                diff = np.array([r[task]["primary"] - r[task][key] for r in group])
                pairs[key] = {
                    "gain": float(diff.mean()),
                    "wins": int(sum(diff > 0)),
                    "losses": int(sum(diff < 0)),
                }
                if key != "random":
                    pairs[key]["disagreement"] = float(
                        np.mean([r[task + "_disagreement"][key] for r in group])
                    )
                passed &= pairs[key]["gain"] >= (0.05 if key == "random" else 0.02)
            stats[task + "_paired"] = pairs
        stats["passed"] = passed
        out[str(i)] = stats
    return out


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [r for seed in range(780, 820) for r in trial(seed, x, y)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "deep_transfer.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
