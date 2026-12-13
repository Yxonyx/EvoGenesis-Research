"""013: align curved hidden coordinates near a common fixed point."""

import json
from functools import lru_cache

import numpy as np
from ambiguity import bridges
from learned_transfer import ROOT, error, rotation
from one_point import anchor


@lru_cache(None)
def terms(degree):
    # No constant term: all networks preserve the known origin.
    return np.array(
        [
            (i, j, n - i - j)
            for n in range(1, degree + 1)
            for i in range(n, -1, -1)
            for j in range(n - i, -1, -1)
        ]
    ).T


def features(x, degree):
    powers = [np.ones_like(x)]
    for _ in range(degree):
        powers.append(powers[-1] * x)
    p = np.stack(powers)
    i, j, k = terms(degree)
    return p[i, 0] * p[j, 1] * p[k, 2]


def fit(x, y, degree):
    return np.linalg.lstsq(features(x, degree).T, y.T, rcond=None)[0].T


def apply(w, x, degree):
    return w @ features(x, degree)


def train(rng):
    # Independently learn a quadratic predictor in a private random frame.
    frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    sample = rng.uniform(-1, 1, (3, 512))
    sample[2] += sample[0] ** 2 - sample[1] ** 2
    a, b, c = frame @ sample
    design = np.stack([a * a, a * b, b * b], axis=1)
    beta = np.linalg.lstsq(design, c, rcond=None)[0]

    def encode(x):
        u, v, w = frame @ x
        return np.stack([u, v, w - beta @ np.stack([u * u, u * v, v * v])])

    x = rng.uniform(-1, 1, (3, 512))
    z = encode(x)
    decoder = fit(z, x, 2)
    matrices = [rotation(2, t) for t in (0.51, 1.12, -0.83)] + [
        0.5 * np.eye(3),
        2 * np.eye(3),
    ]
    y = np.vstack([encode(mat @ x) for mat in matrices])
    weights = fit(z, y, 4).reshape(5, 3, -1)
    return encode, decoder, weights


def move(x, shrink, u, grow, depth):
    for _ in range(depth):
        x = apply(shrink, x, 4)
    x = u @ x
    for _ in range(depth):
        x = apply(grow, x, 4)
    return x


def transfer(hidden, donor_scales, host_scales, u, target, depth):
    # Uses only the recipient state and copied operation weights.
    z = move(hidden, host_scales[0], np.linalg.inv(u), donor_scales[1], depth)
    return move(apply(target, z, 8), donor_scales[0], u, host_scales[1], depth)


def shear(x):
    a, b, c = x
    return np.stack([a, b + 0.5 * a * c, c])


def trial(seed):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    e, d, a = train(streams[0])
    f, g, b = train(streams[1])
    q, _ = bridges(a[:3, :, :3], b[:3, :, :3], 1e-4)
    p = np.array([[0.25], [0.5], [0.75]])
    bad = np.array([[-0.5], [0.25], [0.75]])
    axis = np.array([[0.0], [0.0], [0.75]])
    probe = np.array([[0.75], [-0.25], [0.5]])

    def compressed(z, w, n):
        for _ in range(n):
            z = apply(w, z, 4)
        return z[:, 0]

    maps = {}
    for key, n, source, dest in [
        ("linear", 0, p, p),
        ("depth4", 4, p, p),
        ("depth10", 10, p, p),
        ("mismatch", 10, p, bad),
        ("axis", 10, axis, axis),
    ]:
        u = anchor(q, compressed(e(source), a[3], n), compressed(f(dest), b[3], n))
        maps[key] = (n, u)
    diag = {
        k: None if u is None else error(move(e(probe), a[3], u, b[4], n), f(probe))
        for k, (n, u) in maps.items()
    }
    rules = {"rotation": lambda x: rotation(0, 1.31) @ x, "shear": shear}
    x = streams[2].uniform(-1, 1, (3, 1024))
    weights = fit(e(x), np.vstack([e(rule(x)) for rule in rules.values()]), 8).reshape(
        2, 3, -1
    )
    test = streams[3].uniform(-1, 1, (3, 256))
    z = f(test)
    scores = {}
    for (name, rule), w in zip(rules.items(), weights, strict=True):
        truth = rule(test)
        scores[name] = {
            "donor": error(apply(d, apply(w, e(test), 8), 2), truth),
            "skip": error(apply(g, z, 2), truth),
            "direct": error(apply(g, apply(w, z, 8), 2), truth),
        }
        for key, (n, u) in maps.items():
            if u is None:
                scores[name][key] = None
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                value = error(apply(g, transfer(z, a[3:], b[3:], u, w, n), 2), truth)
            scores[name][key] = value if np.isfinite(value) else "nonfinite"
    return {"seed": seed, "dimension": len(q), "probe": diag, "scores": scores}


def summarize(rows):
    out = {}
    for rule in rows[0]["scores"]:
        out[rule] = {}
        for k in rows[0]["scores"][rule]:
            values = [
                r["scores"][rule][k] for r in rows if r["scores"][rule][k] is not None
            ]
            finite = [v for v in values if v != "nonfinite"]
            out[rule][k] = {
                "nonfinite": len(values) - len(finite),
                "attempted": len(values),
                "passed": sum(v < 0.01 for v in finite),
                "median_finite": float(np.median(finite)) if finite else None,
            }
    return out


if __name__ == "__main__":
    rows = [trial(i) for i in range(80, 120)]
    report = {"summary": summarize(rows), "runs": rows}
    print(report["summary"])
    (ROOT / "results" / "nonlinear.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
