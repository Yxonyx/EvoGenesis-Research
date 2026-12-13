"""014: perturb reference weights and test two pre-transfer checks."""

import itertools
import json

import numpy as np
from nonlinear import (
    ROOT,
    anchor,
    apply,
    bridges,
    error,
    fit,
    move,
    rotation,
    shear,
    train,
    transfer,
)

LEVELS = (1e-5, 1e-4, 0.001, 0.003, 0.01)
P = np.array([[0.25], [0.5], [0.75]])
PROBE = np.array([[0.75], [-0.25], [0.5]])
CORNERS = np.array(list(itertools.product([-0.75, 0.75], repeat=3))).T
DEPTH = 10
TOL = 0.01


def perturbations(a, b, rng):
    weights = np.stack([a, b])
    yield "clean", weights
    for dtype in (np.float32, np.float16):
        yield dtype.__name__, weights.astype(dtype).astype(np.float64)

    def norm(w):
        return np.linalg.norm(w, axis=(-2, -1), keepdims=True)

    noise = rng.normal(size=weights.shape)
    noise *= norm(weights) / norm(noise)
    for name, subset in [
        ("rotations", slice(3)),
        ("scales", slice(3, None)),
        ("all", slice(None)),
    ]:
        for level in LEVELS:
            w = weights.copy()
            w[:, subset] += noise[:, subset] * level
            yield f"{name}/{level:g}", w


def compress(x, w):
    for _ in range(DEPTH):
        x = apply(w, x, 4)
    return x[:, 0]


def finite(v):
    return float(v) if np.isfinite(v) else "nonfinite"


def checks(e, f, a, b, u):
    first = error(move(e(PROBE), a[3], u, b[4], DEPTH), f(PROBE))

    def worst(x, y, w, v, z):
        delta = move(x, w, v, z, DEPTH) - y
        return np.max(np.linalg.norm(delta, axis=0) / np.linalg.norm(y, axis=0))

    fw = worst(e(CORNERS), f(CORNERS), a[3], u, b[4])
    bw = worst(f(CORNERS), e(CORNERS), b[3], np.linalg.inv(u), a[4])
    return {"single": finite(first), "eight": finite(np.maximum(fw, bw))}


def trial(seed, extra=None):
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    e, _, a0 = train(rngs[0])
    f, g, b0 = train(rngs[1])
    rules = {"rotation": lambda x: rotation(0, 1.31) @ x, "shear": shear}
    x = rngs[2].uniform(-1, 1, (3, 1024))
    weights = fit(e(x), np.vstack([e(rule(x)) for rule in rules.values()]), 8).reshape(
        2, 3, -1
    )
    test = rngs[3].uniform(-1, 1, (3, 256))
    z = f(test)
    out = {}
    for name, (a, b) in perturbations(a0, b0, rngs[4]):
        basis, s = bridges(a[:3, :, :3], b[:3, :, :3], np.inf)
        selected = basis[s < 1e-4]
        source, dest = compress(e(P), a[3]), compress(f(P), b[3])
        record = {"dimension": len(selected), "singular": s.tolist()}
        for policy, q in [("cutoff", selected), ("rank3", basis[-3:])]:
            if policy == "rank3" and len(selected) == 3:
                record[policy] = record["cutoff"]
                continue
            u = anchor(q, source, dest)
            if u is None:
                record[policy] = None
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                item = checks(e, f, a, b, u)
                for (key, rule), w in zip(rules.items(), weights, strict=True):
                    y = transfer(z, a[3:], b[3:], u, w, DEPTH)
                    item[key] = finite(error(apply(g, y, 2), rule(test)))
            record[policy] = item
        if extra is not None:
            record.update(extra(e, f, g, a, b, basis[-3:], test, rules, weights))
        out[name] = record
    return {"seed": seed, "conditions": out}


def passed(x):
    return x != "nonfinite" and x < TOL


def summarize(rows, policies=("cutoff", "rank3")):
    summary = {}
    for name in rows[0]["conditions"]:
        summary[name] = {}
        for policy in policies:
            arms = [row["conditions"][name][policy] for row in rows]
            valid = [arm for arm in arms if arm is not None]
            good = [passed(a["rotation"]) and passed(a["shear"]) for a in valid]
            stats = {
                "missing": len(rows) - len(valid),
                "nonfinite_targets": sum(
                    "nonfinite" in [a["rotation"], a["shear"]] for a in valid
                ),
                "both": sum(good),
            }
            for target in ("rotation", "shear"):
                stats[target] = sum(passed(a[target]) for a in valid)
            for check in ("single", "eight"):
                flags = [passed(a[check]) for a in valid]
                stats[check] = {
                    "accepted": sum(flags),
                    "false_accepts": sum(
                        t and not y for t, y in zip(flags, good, strict=True)
                    ),
                    "false_rejects": sum(
                        y and not t for t, y in zip(flags, good, strict=True)
                    ),
                }
            summary[name][policy] = stats
    return summary


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(130, 170)]
    summary = summarize(rows)
    for k, p in summary.items():
        print(
            k,
            *[
                (
                    v["missing"],
                    v["both"],
                    list(v["single"].values()),
                    list(v["eight"].values()),
                )
                for v in p.values()
            ],
        )
    (ROOT / "results" / "robustness.json").write_text(
        json.dumps({"summary": summary, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
