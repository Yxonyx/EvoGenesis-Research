"""016b: detect sign ambiguity without using target answers."""

import json

import numpy as np
from discovery import (
    ROOT,
    RULES,
    P,
    angles,
    bridges,
    coordinates,
    derivative,
    discover,
    error,
    evaluation,
    finite,
    make_bridge,
    menu,
    passed,
    tangent,
)

PROBE = np.array([[0.75], [-0.25], [0.5]])


def trial(seed):
    streams = np.random.SeedSequence(seed).spawn(9)
    rng = [np.random.default_rng(s) for s in streams]
    src, dst = ("tanh", "sine") if seed < 400 else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    states = [r.uniform(-1.6, 1.6, (3, 1024)) for r in rng[2:4]]
    theta = angles(rng[8])
    left = menu((e, d), theta, rng[4], 0)[0]
    record = {"seed": seed, "donor_family": src}
    fits = {}
    for name, sign in [("same", [1, 1, 1]), ("one", [-1, 1, 1]), ("all", [-1, -1, -1])]:
        right = menu((f, g), theta * sign, np.random.default_rng(streams[5]), 0)[0]
        ops = (left, right)
        choice = discover(*ops, *states)
        item = {
            "selected": choice is not None,
            "spectrum_warning": True,
            "point_warning": True,
            "scores": None,
        }
        record[name] = item
        if choice is None:
            continue
        model = make_bridge(ops, choice, states, (e(P), f(P)))
        if model is None:
            continue
        fits[name] = model
        jac = []
        probe = []
        for side, (indices, rate), state in zip(
            ops, choice, (e(PROBE), f(PROBE)), strict=True
        ):
            jac.append([derivative(side[j]) for j in indices[:3]])
            probe.append(tangent(side[indices[3]], rate, state))
        singular = bridges(*jac, np.inf)[1][-3]
        delta = error(model.matrix @ probe[0], probe[1])
        item.update(
            {
                "singular": float(singular),
                "probe_error": delta,
                "spectrum_warning": bool(singular > 0.03),
                "point_warning": delta >= 0.01,
            }
        )
    weights, test, z, record["donor"] = evaluation(rng, e, d, f)
    for name, model in fits.items():
        with np.errstate(over="ignore", invalid="ignore"):
            record[name]["scores"] = {
                key: finite(error(g(model.execute(z, w)), rule(test)))
                for (key, rule), w in zip(RULES.items(), weights, strict=True)
            }
    return record


def summarize(rows):
    out = {}
    for name in ("same", "one", "all"):
        a = [r[name] for r in rows]
        out[name] = {
            "selected": sum(t["selected"] for t in a),
            "missing": sum(t["scores"] is None for t in a),
            "spectrum_warning": sum(t["spectrum_warning"] for t in a),
            "point_warning": sum(t["point_warning"] for t in a),
            "either": sum(t["point_warning"] or t["spectrum_warning"] for t in a),
            "both_pass": sum(
                t["scores"] is not None and all(passed(v) for v in t["scores"].values())
                for t in a
            ),
        }
    return out


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(380, 420)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "orientation.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
