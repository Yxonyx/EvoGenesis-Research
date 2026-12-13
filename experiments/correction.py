"""014b: extract a quadratic change of coordinates from the doubling operator."""

import json

import numpy as np
from nonlinear import ROOT, anchor, apply, error, features, terms
from robustness import CORNERS, PROBE, P, finite, summarize, trial


def extract(doubling, restricted=False):
    powers = terms(4)
    cols = powers.sum(axis=0) == 2
    q = doubling[:, cols] / 2
    if restricted:
        q[:2] = 0
        q[:, powers[2, cols] != 0] = 0
    return q


def correct(x, q, sign):
    return x + sign * (q @ features(x, 2)[3:])


def convert(x, src, u, dst):
    return correct(u @ correct(x, src, -1), dst, 1)


def compare(e, f, g, a, b, basis, test, rules, weights):
    result = {}
    for key in ("quadratic", "restricted"):
        src, dst = [extract(w[4], key == "restricted") for w in (a, b)]
        u = anchor(basis, correct(e(P), src, -1)[:, 0], correct(f(P), dst, -1)[:, 0])
        if u is None:
            result[key] = None
            continue
        inv = np.linalg.inv(u)

        def worst(y, yref):
            return np.max(
                np.linalg.norm(y - yref, axis=0) / np.linalg.norm(yref, axis=0)
            )

        forward = convert(e(CORNERS), src, u, dst)
        reverse = convert(f(CORNERS), dst, inv, src)
        item = {
            "single": finite(error(convert(e(PROBE), src, u, dst), f(PROBE))),
            "eight": finite(
                np.maximum(worst(forward, f(CORNERS)), worst(reverse, e(CORNERS)))
            ),
        }
        z = convert(f(test), dst, inv, src)
        for (name, rule), w in zip(rules.items(), weights, strict=True):
            y = convert(apply(w, z, 8), src, u, dst)
            item[name] = finite(error(apply(g, y, 2), rule(test)))
        result[key] = item
    return result


if __name__ == "__main__":
    rows = [trial(seed, compare) for seed in range(170, 210)]
    stats = summarize(rows, ("rank3", "quadratic", "restricted"))
    for k, v in stats.items():
        print(k, [(s["both"], list(s["eight"].values())) for s in v.values()])
    (ROOT / "results" / "correction.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
