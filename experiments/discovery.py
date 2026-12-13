"""016: identify a compatible set of operations before learning the bridge."""

import json
from itertools import combinations

import numpy as np
from nonlinear import ROOT, anchor, apply, bridges, error, fit, rotation
from orbit import RULES, Bridge, P, coordinates, derivative
from robustness import finite, passed


def angles(rng):
    while True:
        t = np.sort(rng.uniform(0.4, 1.3, 3))
        if min(np.diff(t)) >= 0.12:
            return t * rng.choice([-1, 1], 3)


def menu(pair, theta, rng, noise, mode="positive"):
    """Only the evaluator retains the labels and rate."""
    enc, dec = pair
    rate = rng.uniform(0.4, 0.56)

    def wrap(fn, scale=1.0):
        jitter = noise * scale * np.linalg.qr(rng.normal(size=(3, 3)))[0]
        return lambda z: enc(fn(dec(z))) + jitter @ z

    oblique = rotation(1, 0.72) @ rotation(2, 0.61)
    extra = [
        rotation(0, theta[0]),
        rotation(1, theta[1]),
        oblique @ rotation(2, theta[2]) @ oblique.T,
    ]
    matrices = [rotation(2, t) for t in theta] + extra
    ops = {i: wrap(lambda x, w=w: w @ x) for i, w in enumerate(matrices)}
    if mode != "missing":
        ops[6] = wrap(lambda x: rate * x, rate)

    def warped(x):
        a, b, c = x
        return rate * x + np.stack([0.3 * b * b, np.zeros_like(c), np.zeros_like(a)])

    ops[7] = (
        wrap(warped, rate) if mode != "ambiguous" else wrap(lambda x: 0.49 * x, 0.49)
    )
    labels = rng.permutation(list(ops)).tolist()
    return [ops[i] for i in labels], labels, float(rate)


def commute(a, b, x):
    left, right = a(b(x)), b(a(x))
    return np.linalg.norm(left - right) / max(
        np.linalg.norm(left), np.linalg.norm(right), 1e-12
    )


def identify(ops, points, local=False):
    jac = [derivative(op) for op in ops]
    traces = np.array([np.trace(w) for w in jac])
    scales = [
        i
        for i, w in enumerate(jac)
        if 0 < traces[i] / 3 < 1
        and np.linalg.norm(w - traces[i] / 3 * np.eye(3)) < 0.03
    ]
    rotations = [i for i, w in enumerate(jac) if abs(np.linalg.det(w) - 1) < 0.05]
    if not scales or len(rotations) < 3:
        return None
    if local:
        group = []
        for i in rotations:
            if all(abs(traces[i] - traces[j]) > 0.06 for j in group):
                group.append(i)
        if len(group) != 3:
            return None
        scales = scales[:1]
    else:
        costs = {
            (i, j): commute(ops[i], ops[j], points)
            for i, j in combinations(rotations, 2)
        }
        good = [
            g
            for g in combinations(rotations, 3)
            if max(costs[p] for p in combinations(g, 2)) < 0.03
        ]
        if len(good) != 1:
            return None
        group = good[0]
        scales = [
            i
            for i in scales
            if max(commute(ops[i], ops[j], points) for j in group) < 0.03
        ]
        if len(scales) != 1:
            return None
    order = sorted(group, key=lambda i: -traces[i])
    return order + [scales[0]], float(traces[scales[0]] / 3), traces[order]


def discover(left, right, x, y, local=False):
    a = identify(left, x[:, :32], local)
    b = identify(right, y[:, :32], local)
    if a is None or b is None or max(abs(a[2] - b[2])) >= 0.06:
        return None
    return a[:2], b[:2]


def tangent(contract, rate, z):
    drift = derivative(contract) - rate * np.eye(3)
    for i in range(6):
        prev = z
        z = contract(z) - drift @ z
    return (z / rate**6 - rate * prev / rate**5) / (1 - rate)


def calibrate(ops, choice, x, point):
    indices, rate = choice
    selected = [ops[i] for i in indices]
    y = tangent(selected[-1], rate, x)
    position = tangent(selected[-1], rate, point)[:, 0]
    return (
        [derivative(op) for op in selected[:3]],
        (fit(x, y, 5), fit(y, x, 5)),
        position,
    )


def make_bridge(ops, choice, states, points):
    (a, ac, p), (b, bc, q) = [
        calibrate(*args) for args in zip(ops, choice, states, points, strict=True)
    ]
    family, _ = bridges(a, b, np.inf)
    u = anchor(family[-3:], p, q)
    return None if u is None else Bridge(ac, bc, u)


def evaluation(rng, e, d, f):
    x = rng[6].uniform(-1, 1, (3, 2048))
    weights = fit(e(x), np.vstack([e(rule(x)) for rule in RULES.values()]), 6).reshape(
        2, 3, -1
    )
    test = rng[7].uniform(-1, 1, (3, 256))
    z = f(test)
    donor = {
        k: finite(error(d(apply(w, e(test), 6)), rule(test)))
        for (k, rule), w in zip(RULES.items(), weights, strict=True)
    }
    return weights, test, z, donor


def trial(seed):
    streams = np.random.SeedSequence(seed).spawn(9)
    rng = [np.random.default_rng(s) for s in streams]
    src, dst = ("tanh", "sine") if seed < 360 else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    states = [r.uniform(-1.6, 1.6, (3, 1024)) for r in rng[2:4]]
    theta = angles(rng[8])
    record = {
        "seed": seed,
        "donor_family": src,
        "angles": theta.tolist(),
        "negative": {},
    }
    fitted = {}
    for name, noise in [("clean", 0.0), ("distorted", 0.003)]:
        menus = [
            menu(pair, theta, np.random.default_rng(streams[i]), noise)
            for i, pair in enumerate([(e, d), (f, g)], 4)
        ]
        ops, labels, rates = zip(*menus, strict=True)
        if not noise:
            record.update({"labels": labels, "rates": rates})
            for mode in ("missing", "ambiguous"):
                other = menu((f, g), theta, np.random.default_rng(streams[5]), 0, mode)[
                    0
                ]
                record["negative"][mode] = discover(ops[0], other, *states) is None
        oracle = [
            ([lab.index(j) for j in (0, 1, 2, 6)], rate)
            for lab, rate in zip(labels, rates, strict=True)
        ]
        record[name] = {}
        for method, choice in [
            ("blind", discover(*ops, *states)),
            ("local", discover(*ops, *states, local=True)),
            ("known", oracle),
        ]:
            if choice is None:
                record[name][method] = None
                continue
            exact = all(p[0] == q[0] for p, q in zip(choice, oracle, strict=True))
            bridge = make_bridge(ops, choice, states, (e(P), f(P)))
            record[name][method] = {"choice": choice, "exact": exact, "scores": None}
            if bridge is not None:
                fitted[name, method] = bridge
    # The target operations enter only after every selection and fit.
    weights, test, z, record["donor"] = evaluation(rng, e, d, f)
    for (name, method), bridge in fitted.items():
        with np.errstate(over="ignore", invalid="ignore"):
            record[name][method]["scores"] = {
                k: finite(error(g(bridge.execute(z, w)), rule(test)))
                for (k, rule), w in zip(RULES.items(), weights, strict=True)
            }
    return record


def summarize(rows):
    summary = {
        "negative_rejections": {
            k: sum(r["negative"][k] for r in rows) for k in ("missing", "ambiguous")
        }
    }
    for name in ("clean", "distorted"):
        summary[name] = {}
        for method in ("known", "blind", "local"):
            arms = [r[name][method] for r in rows]
            ok = [
                a is not None
                and a["scores"] is not None
                and all(passed(v) for v in a["scores"].values())
                for a in arms
            ]
            summary[name][method] = {
                "exact": sum(a is not None and a["exact"] for a in arms),
                "abstentions": arms.count(None),
                "both": sum(ok),
                "by_donor": {
                    family: sum(
                        success
                        for r, success in zip(rows, ok, strict=True)
                        if r["donor_family"] == family
                    )
                    for family in ["tanh", "sine"]
                },
            }
    return summary


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(340, 380)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "discovery.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
