"""016c: choose orientation before any target readouts are available."""

import json
from itertools import product

import numpy as np
from discovery import (
    ROOT,
    RULES,
    Bridge,
    P,
    anchor,
    angles,
    bridges,
    calibrate,
    coordinates,
    discover,
    error,
    evaluation,
    finite,
    menu,
    passed,
    tangent,
)
from orientation import PROBE

SIGNS = list(product((1, -1), repeat=3))


def choose(ops, choice, states, points, probes):
    if choice is None:
        return None, None, None, None
    (a, ac, p), (b, bc, q) = [
        calibrate(*args) for args in zip(ops, choice, states, points, strict=True)
    ]
    src, dst = [
        tangent(side[indices[3]], rate, z)
        for side, (indices, rate), z in zip(ops, choice, probes, strict=True)
    ]
    baseline = None
    best = (np.inf, None, None)
    for sign in SIGNS:
        candidate = [
            w if v == 1 else np.linalg.inv(w) for w, v in zip(b, sign, strict=True)
        ]
        basis, s = bridges(a, candidate, np.inf)
        u = anchor(basis[-3:], p, q)
        if u is None:
            continue
        model = Bridge(ac, bc, u)
        if sign == SIGNS[0]:
            baseline = model
        if s[-3] > 0.03:
            continue
        loss = error(u @ src, dst)
        if loss < best[0]:
            best = (loss, sign, model)
    loss, sign, model = best
    if loss >= 0.01:
        sign = model = None
    return baseline, model, sign, finite(loss)


def trial(seed):
    streams = np.random.SeedSequence(seed).spawn(9)
    rng = [np.random.default_rng(s) for s in streams]
    src, dst = ("tanh", "sine") if seed < 440 else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    states = [r.uniform(-1.6, 1.6, (3, 1024)) for r in rng[2:4]]
    theta = angles(rng[8])
    record = {"seed": seed, "donor_family": src}
    fits = []
    for condition, noise in [("clean", 0.0), ("distorted", 0.003)]:
        left = menu((e, d), theta, np.random.default_rng(streams[4]), noise)[0]
        record[condition] = []
        for sign in SIGNS:
            right = menu(
                (f, g), theta * sign, np.random.default_rng(streams[5]), noise
            )[0]
            match = discover(left, right, *states)
            baseline, corrected, selected, loss = choose(
                (left, right), match, states, (e(P), f(P)), (e(PROBE), f(PROBE))
            )
            item = {
                "pattern": list(sign),
                "selected": None if selected is None else list(selected),
                "probe_error": loss,
            }
            record[condition].append(item)
            fits.append((item, baseline, corrected))
    weights, test, z, record["donor"] = evaluation(rng, e, d, f)
    for item, baseline, corrected in fits:
        for label, model in [("baseline", baseline), ("corrected", corrected)]:
            with np.errstate(over="ignore", invalid="ignore"):
                item[label] = (
                    None
                    if model is None
                    else {
                        k: finite(error(g(model.execute(z, w)), rule(test)))
                        for (k, rule), w in zip(RULES.items(), weights, strict=True)
                    }
                )
    return record


def success(scores):
    return scores is not None and all(passed(v) for v in scores.values())


def summarize(rows):
    out = {}
    for cond in ("clean", "distorted"):
        items = [i for r in rows for i in r[cond]]
        out[cond] = {
            "exact": sum(i["pattern"] == i["selected"] for i in items),
            "wrong": sum(
                i["selected"] is not None and i["pattern"] != i["selected"]
                for i in items
            ),
            "abstain": sum(i["selected"] is None for i in items),
            "pairs_exact": sum(
                all(i["pattern"] == i["selected"] for i in r[cond]) for r in rows
            ),
        }
        for label in ("baseline", "corrected"):
            out[cond][label] = {
                "both": sum(success(i[label]) for i in items),
                "pairs_all": sum(all(success(i[label]) for i in r[cond]) for r in rows),
            }
    return out


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(420, 460)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "reorient.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
