"""019. Transfer a classifier head between disjoint digit tasks."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def hidden(x, encoder):
    w, b = encoder
    return np.maximum(x @ w + b, 0)


def logits(h, head):
    return h @ head[0] + head[1]


def train(x, y, rng, classes=5, *, deep=False):
    params = [
        rng.normal(size=(64, 64)) / np.sqrt(32),
        np.zeros(64),
        rng.normal(size=(64, classes)) / 8,
        np.zeros(classes),
    ]
    if deep:
        params[2:2] = [rng.normal(size=(64, 64)) / np.sqrt(32), np.zeros(64)]
    initial = [v.copy() for v in params[:-2]]
    m = [np.zeros_like(v) for v in params]
    v2 = [np.zeros_like(v) for v in params]
    step = 0
    for _ in range(60):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            idx = order[start : start + 64]
            h = hidden(x[idx], params[:2])
            if deep:
                first = h
                h = hidden(first, params[2:4])
            z = logits(h, params[-2:])
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1
            p /= len(idx)
            dh = (p @ params[-2].T) * (h > 0)
            grads = [h.T @ p, p.sum(0)]
            if deep:
                grads[:0] = [first.T @ dh, dh.sum(0)]
                dh = (dh @ params[2].T) * (first > 0)
            grads[:0] = [x[idx].T @ dh, dh.sum(0)]
            step += 1
            for i, grad in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v2[i] = 0.999 * v2[i] + 0.001 * grad**2
                params[i] -= (
                    0.003
                    * (m[i] / (1 - 0.9**step))
                    / (np.sqrt(v2[i] / (1 - 0.999**step)) + 1e-8)
                )
    return params[:-2], params[-2:], initial


def ridge_map(a, b):
    x = a - a.mean(0)
    gram = x.T @ x
    penalty = 0.001 * np.trace(gram) / len(gram)
    transform = np.linalg.solve(
        gram + penalty * np.eye(len(gram)), x.T @ (b - b.mean(0))
    )
    return transform, b.mean(0) - a.mean(0) @ transform


def fold(a, b, head):
    transform, offset = ridge_map(a, b)
    w, bias = head
    return transform @ w, offset @ w + bias


def split(y, rng):
    groups = [rng.permutation(np.flatnonzero(y == k)) for k in range(10)]
    return [
        (
            np.concatenate([g[60:] for g in part]),
            np.concatenate([g[30:60] for g in part]),
            np.concatenate([g[:30] for g in part]),
        )
        for part in (groups[:5], groups[5:])
    ]


def evaluate(seed, i, x, y, splits, models, rng):
    donor, head, _ = models[i]
    recipient, old, initial = models[1 - i]
    _, cal, test = splits[1 - i]
    target = splits[i][2]
    before = logits(hidden(x[test], recipient), old)

    def accuracy(enc, readout):
        return float(
            np.mean(logits(hidden(x[target], enc), readout).argmax(1) == y[target] % 5)
        )

    real = x[cal]
    delta = rng.choice([-0.25, 0.25], size=(75, 64))
    probes = np.clip(real.mean(0) + np.vstack([delta, -delta]), 0, 1)
    mixed = x[np.concatenate([s[1].reshape(5, 30)[:, :15].ravel() for s in splits])]
    result = {
        "seed": seed,
        "donor_group": i,
        "donor": accuracy(donor, head),
        "direct": accuracy(recipient, head),
    }
    heads = [old]
    for name, data in [
        ("real", real),
        ("synthetic", probes),
        ("mixed", mixed),
        ("shuffled", real),
    ]:
        b = hidden(data, donor)
        if name == "shuffled":
            b = rng.permutation(b)
        added = fold(hidden(data, recipient), b, head)
        heads.append(added)
        result[name] = accuracy(recipient, added)
        if name in ("real", "synthetic"):
            result["random_" + name] = accuracy(
                initial, fold(hidden(data, initial), b, head)
            )
    after = logits(hidden(x[test], recipient), heads[0])
    result["original"] = float(np.mean(before.argmax(1) == y[test] % 5))
    result["unchanged"] = bool(np.array_equal(before, after))
    return result


def trial(seed, x, y):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    splits = split(y, rng[0])
    models = [train(x[t], y[t] % 5, rng[j + 1]) for j, (t, _, _) in enumerate(splits)]
    return [evaluate(seed, j, x, y, splits, models, rng[j + 3]) for j in range(2)]


def summarize(rows):
    out = {}
    for i in range(2):
        subset = [r for r in rows if r["donor_group"] == i]
        stats = {
            k: float(np.mean([r[k] for r in subset]))
            for k in subset[0]
            if k not in ("seed", "donor_group", "unchanged")
        }
        stats["unchanged"] = sum(r["unchanged"] for r in subset)
        for key in ["real", "random_synthetic"]:
            stats["gain_over_" + key] = float(
                np.mean([r["synthetic"] - r[key] for r in subset])
            )
        out[str(i)] = stats
    return out


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [row for seed in range(700, 740) for row in trial(seed, x, y)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "digit_transfer.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
