"""022. Compare individual and concatenated recipient states."""

import json

import numpy as np
from deep_transfer import encode, prepare
from digit_transfer import ROOT, hidden, logits, ridge_map, train
from future_heads import TASKS, labels, run_head

LAYERS = ("first", "second", "joint")
CONTROLS = {
    "first": 0.02,
    "second": 0.02,
    "joint_pixels": 0.02,
    "joint_clipped": 0.02,
    "random": 0.05,
}


def blocks(x, model):
    a = hidden(x, model[:2])
    return a, hidden(a, model[2:])


def scales(pair):
    return tuple(
        max(1e-12, float(np.sqrt(np.mean((v - v.mean(0)) ** 2)))) for v in pair
    )


def states(pair, scale):
    a, b = (v / s for v, s in zip(pair, scale, strict=True))
    return {"first": a, "second": b, "joint": np.hstack([a, b])}


def calibrate(x, recipient, initial, donor, rng):
    pair = blocks(x, recipient)
    rand = blocks(x, initial)
    scale = scales(pair)
    baseline = scales(rand)
    z = states(pair, scale)
    target = logits(hidden(x, donor[:2]), donor[2:])
    maps = {}
    for key, v in z.items():
        maps[key] = ridge_map(v, target)
        maps[key + "_pixels"] = ridge_map(v, x)
    maps["random"] = ridge_map(states(rand, baseline)["joint"], target)
    maps["shuffle"] = ridge_map(z["joint"], rng.permutation(target))
    for layer in maps.values():
        for param in layer:
            param.setflags(write=False)
    return scale, baseline, maps


def evaluate(x, recipient, initial, donor, bridge):
    scale, baseline, maps = bridge
    z = states(blocks(x, recipient), scale)
    random = states(blocks(x, initial), baseline)["joint"]
    features = {
        "donor": encode(x, donor),
        "shuffle": hidden(z["joint"], maps["shuffle"]),
        "random": hidden(random, maps["random"]),
    }
    rmse = {}
    for key, v in z.items():
        features[key] = hidden(v, maps[key])
        pixels = logits(v, maps[key + "_pixels"])
        rmse[key] = float(np.sqrt(np.mean((pixels - x) ** 2)))
        features[key + "_pixels"] = encode(pixels, donor)
        features[key + "_clipped"] = encode(np.clip(pixels, 0, 1), donor)
    return features, rmse


def trial(seed, x, y):
    parts, models, bridges, streams = prepare(seed, x, y, fit=calibrate)
    t, _, test = parts[2]
    rows = []
    for i, bridge in enumerate(bridges):
        recipient, old, initial = models[1 - i]
        donor = models[i][0]
        old_x = x[parts[1 - i][2]]
        before = logits(encode(old_x, recipient), old)
        z, rmse = evaluate(x[test], recipient, initial, donor, bridge)
        row = {"seed": seed, "donor_group": i, "rmse": rmse}
        for j, (task, n) in enumerate(TASKS.items()):
            head = train(
                encode(x[t], donor), labels(y[t], task), streams[2 * i + j], n
            )[:2]
            truth = labels(y[test], task)
            row[task] = {
                key: float(np.mean(run_head(v, head).argmax(1) == truth))
                for key, v in z.items()
            }
        row["unchanged"] = bool(
            np.array_equal(before, logits(encode(old_x, recipient), old))
        )
        rows.append(row)
    return rows


def compare(group, task, left, right):
    d = np.array([r[task][left] - r[task][right] for r in group])
    return {
        "gain": float(d.mean()),
        "wins": int(sum(d > 0)),
        "losses": int(sum(d < 0)),
        "ties": int(sum(d == 0)),
    }


def summarize(rows):
    out = {}
    for i in range(2):
        group = [r for r in rows if r["donor_group"] == i]
        stats = {"unchanged": sum(r["unchanged"] for r in group)}
        passed = stats["unchanged"] == len(group)
        for key in ("rmse", *TASKS):
            stats[key] = {
                k: float(np.mean([r[key][k] for r in group])) for k in group[0][key]
            }
        for task in TASKS:
            pairs = {k: compare(group, task, "joint", k) for k in CONTROLS}
            stats[task + "_joint_vs"] = pairs
            stats[task + "_first_vs_second"] = compare(group, task, "first", "second")
            passed &= stats[task]["joint"] >= 0.8 and all(
                pairs[k]["gain"] >= threshold - 1e-12
                for k, threshold in CONTROLS.items()
            )
        stats["passed"] = passed
        out[str(i)] = stats
    return out


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [r for seed in range(820, 860) for r in trial(seed, x, y)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "layer_transfer.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
