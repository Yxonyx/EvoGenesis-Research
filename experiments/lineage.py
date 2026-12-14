"""023. Intervene on the first private rule of a five-handoff lineage."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("refresh", "delta", "mean", "last")
WORLDS = 2


def split(y, rng):
    order = rng.permutation(10)
    ids = np.stack([rng.permutation(np.flatnonzero(y == k))[:90] for k in order])
    # Anchor order must not encode the digit pairing or signs.
    anchors = rng.permutation(ids[:, 30:50].ravel())
    return order, anchors, ids[:, 50:].reshape(5, 80), ids[:, :30].reshape(5, 60)


def targets(i, n):
    t = np.repeat([1.0, -1.0], n // 2)
    return np.column_stack((t, -t if i == 0 else t))


def decoder(h):
    g = h.T @ h
    return np.linalg.solve(g + 0.01 * np.mean(g.diagonal()) * np.eye(len(g)), h.T)


def update(messages, i, a, local, y, decode):
    fit = decoder(local)
    only = a @ (fit @ y)
    out = {"last": only, "mean": (i * messages["mean"] + only) / (i + 1)}
    for key in ("refresh", "delta"):
        incoming = messages[key]
        inherited = decode @ incoming
        correction = fit @ (y - local @ inherited)
        out[key] = (
            a @ (inherited + correction)
            if key == "refresh"
            else incoming + a @ correction
        )
    return out


def metrics(scores):
    count = len(scores)
    truth = np.stack([targets(i, 60) for i in range(count)])
    pred = scores >= 0
    correct = pred == (truth > 0)
    flips = pred[:, :, 0] != pred[:, :, 1]
    return {
        "accuracy": float(correct.mean()),
        "by_pair": correct.mean(axis=(1, 2)).tolist(),
        "first_both": float(correct[0].all(axis=1).mean()),
        "first_flips": float(flips[0].mean()),
        "other_flips": float(flips[1:].mean()) if count > 1 else None,
    }


def trial(seed, x, y):
    rng = np.random.default_rng(seed)
    order, anchors, local, test = split(y, rng)
    center = x[anchors].mean(0)
    history = {k: [] for k in METHODS}
    messages = {k: np.zeros((len(anchors), WORLDS)) for k in METHODS}
    for i in range(6):
        w = rng.normal(size=(x.shape[1], 128))

        def features(indices, weights=w):
            return np.maximum((x[indices] - center) @ weights, 0)

        a = features(anchors)
        decode = decoder(a)
        if i:
            test_features = features(test[:i])
            for k in METHODS:
                history[k].append(metrics(test_features @ (decode @ messages[k])))
        if i < 5:
            messages = update(
                messages, i, a, features(local[i]), targets(i, 80), decode
            )
    return {"seed": seed, "pairs": order.reshape(5, 2).tolist(), "history": history}


def summarize(rows):
    out = {}
    for key in METHODS:
        stages = []
        for i in range(5):
            values = [r["history"][key][i] for r in rows]
            stages.append(
                {
                    k: np.mean([v[k] for v in values], axis=0).tolist()
                    if values[0][k] is not None
                    else None
                    for k in values[0]
                }
            )
        out[key] = stages
    paired = {}
    for k in ("refresh", "mean", "last"):
        d = np.array(
            [
                r["history"]["delta"][-1]["accuracy"] - r["history"][k][-1]["accuracy"]
                for r in rows
            ]
        )
        paired[k] = {
            "gain": float(d.mean()),
            "wins": int(sum(d > 0)),
            "ties": int(sum(d == 0)),
            "losses": int(sum(d < 0)),
        }
    f = out["delta"][-1]
    passed = bool(
        f["accuracy"] >= 0.8
        and f["by_pair"][0] >= 0.7
        and f["first_both"] >= 0.5
        and f["other_flips"] <= 0.1
        and all(paired[k]["gain"] >= 0.02 - 1e-12 for k in ("refresh", "mean"))
        and out["last"][-1]["first_flips"] == out["last"][-1]["other_flips"] == 0
    )
    return {"stages": out, "delta_vs": paired, "passed": passed}


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x = x / 16
    runs = [trial(seed, x, y) for seed in range(860, 940)]
    stats = summarize(runs)
    print(stats["passed"], stats["delta_vs"])
    for k, v in stats["stages"].items():
        print(k, v[-1])
    (ROOT / "results" / "lineage.json").write_text(
        json.dumps({"summary": stats, "runs": runs}, indent=2, allow_nan=False) + "\n"
    )
