"""017: fit a coordinate change by synchronizing noncontracting actions."""

import json
from dataclasses import dataclass

import numpy as np
from discovery import evaluation
from nonlinear import ROOT, apply, error, features, rotation
from orbit import RULES, P, coordinates
from orientation import PROBE
from robustness import finite, passed

ANGLES = (0.51, 1.12, -0.83)
STEPS = (
    np.array([[0.39], [0.11], [0.25]]),
    np.array([[-0.08], [0.33], [np.sqrt(2) / 4]]),
)
DEGREE = 7


def physical(n, steps=STEPS):
    actions = [rotation(2, t).__matmul__ for t in ANGLES]
    for step in steps[:n]:
        actions.extend([lambda x, t=step: x + t, lambda x, t=step: x - t])
    return actions


def alternative(x):
    y = x.copy()
    y[2] += 0.03 * np.sin(8 * np.pi * x[2])
    return y


def witness():
    x = np.random.default_rng(1701).uniform(-1, 1, (3, 4096))

    def discrepancy(fn):
        return error(alternative(fn(x)), fn(alternative(x)))

    return {
        "anchor_error": error(
            alternative(np.hstack([P, PROBE])), np.hstack([P, PROBE])
        ),
        "reference_errors": [discrepancy(fn) for fn in physical(2)],
        "target_errors": {k: discrepancy(fn) for k, fn in RULES.items()},
        "minimum_derivative": float(1 - 0.24 * np.pi),
    }


def rollout(start, actions, indices):
    z = np.repeat(start, len(indices) // 2, axis=1)
    for step in indices.T:
        for i, op in enumerate(actions):
            mask = step == i
            z[:, mask] = op(z[:, mask])
    return z


def endpoints(pair, indices, n, steps=STEPS):
    enc, dec = pair
    ops = [lambda z, fn=fn: enc(fn(dec(z))) for fn in physical(n, steps)]
    return rollout(enc(np.hstack([P, PROBE])), ops, indices)


def regress(x, y):
    coeff, _, rank, _ = np.linalg.lstsq(features(x, DEGREE).T, y.T, rcond=1e-8)
    return coeff.T, int(rank)


@dataclass
class Converter:
    inbound: np.ndarray
    outbound: np.ndarray

    def execute(self, z, w):
        return apply(self.outbound, apply(w, apply(self.inbound, z, DEGREE), 6), DEGREE)


def fit_pair(left, right):
    inbound, i = regress(right, left)
    outbound, j = regress(left, right)
    return Converter(inbound, outbound), [i, j]


def trial(seed):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    src, dst = ("tanh", "sine") if seed < 480 else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    fits = {}
    for n, key in enumerate(("rotations", "one", "two")):
        indices = rng[2 + n].integers(0, 3 + 2 * n, size=(2048, 12))
        left = endpoints((e, d), indices, n)
        right = endpoints((f, g), indices, n)
        fits[key] = fit_pair(left, right)
        if n == 2:
            fits["mismatch"] = fit_pair(
                left, right[:, rng[5].permutation(right.shape[1])]
            )
    return score(seed, src, rng, e, d, f, g, fits)


def score(seed, src, rng, e, d, f, g, fits):
    weights, test, z, donor = evaluation(rng, e, d, f)
    out = {"seed": seed, "donor_family": src, "donor": donor, "direct": {}}
    for (name, rule), w in zip(RULES.items(), weights, strict=True):
        truth = rule(test)
        out["direct"][name] = finite(error(g(apply(w, z, 6)), truth))
        for key, (model, rank) in fits.items():
            item = out.setdefault(key, {"ranks": rank})
            with np.errstate(over="ignore", invalid="ignore"):
                item[name] = finite(error(g(model.execute(z, w)), truth))
    return out


def summarize(rows, keys=("donor", "direct", "rotations", "one", "two", "mismatch")):
    out = {}
    for key in keys:
        ok = [all(passed(r[key][t]) for t in RULES) for r in rows]
        out[key] = {
            "both": sum(ok),
            "by_donor": {
                family: sum(
                    s
                    for s, r in zip(ok, rows, strict=True)
                    if r["donor_family"] == family
                )
                for family in ["tanh", "sine"]
            },
        }
        for target in RULES:
            values = [r[key][target] for r in rows if r[key][target] != "nonfinite"]
            out[key][target] = {
                "passed": sum(passed(v) for v in values),
                "nonfinite": len(rows) - len(values),
                "median_finite": float(np.median(values)) if values else None,
            }
    return out


if __name__ == "__main__":
    check = witness()
    print(check, flush=True)
    rows = [trial(seed) for seed in range(460, 500)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "paths.json").write_text(
        json.dumps(
            {"witness": check, "summary": stats, "runs": rows},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
