"""015: learn coordinate changes from unpaired reference queries."""

import json
from dataclasses import dataclass

import numpy as np
from nonlinear import ROOT, anchor, apply, bridges, error, fit, rotation, shear
from robustness import P, finite, passed

BAD = np.array([[-0.5], [0.25], [0.75]])
RULES = {"rotation": lambda x: rotation(0, 1.31) @ x, "shear": shear}
BASES = {"tanh": np.tanh, "sine": np.sin}


def coordinates(rng, family):
    frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    h = BASES[family]
    a, b = rng.uniform(0.25, 0.55, 2) * rng.choice([-1, 1], 2)
    u, v = rng.normal(size=(2, 2))
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)

    def encode(x):
        i, j, k = frame @ x
        k = k + a * h(u[0] * i + u[1] * j)
        i = i + b * h(v[0] * j + v[1] * k)
        return np.stack([i, j, k])

    def decode(z):
        i, j, k = z
        i = i - b * h(v[0] * j + v[1] * k)
        k = k - a * h(u[0] * i + u[1] * j)
        return frame.T @ np.stack([i, j, k])

    return encode, decode


def references(pair, rng, noise, nonlinear=False):
    encode, decode = pair

    def make(w, scale):
        distortion = noise * scale * np.linalg.qr(rng.normal(size=(3, 3)))[0]
        return lambda z: (
            encode(w @ decode(z)) + distortion @ (np.tanh(z) - z if nonlinear else z)
        )

    return [make(rotation(2, t), 1.0) for t in (0.51, 1.12, -0.83)] + [
        make(0.5 * np.eye(3), 0.5)
    ]


def derivative(fn):
    x = 1e-5 * np.eye(3)
    return (fn(x) - fn(-x)) / (2e-5)


def detrend(refs):
    contract = refs[3]
    excess = derivative(contract) - 0.5 * np.eye(3)
    return [*refs[:3], lambda x: contract(x) - excess @ x]


def trajectory(contract, x):
    states = [x]
    z = x
    for step in range(1, 7):
        z = contract(z)
        states.append(2**step * z)
    return 2 * states[-1] - states[-2], states[1]


def charts(contract, x):
    tangent, short = trajectory(contract, x)
    return {
        key: (fit(x, y, 5), fit(y, x, 5))
        for key, y in [("orbit", tangent), ("short", short)]
    }


def chart(w, z):
    return z if w is None else apply(w, z, 5)


@dataclass(frozen=True)
class Bridge:
    source: tuple
    destination: tuple
    matrix: np.ndarray

    def execute(self, z, weights):
        local = chart(
            self.source[1], np.linalg.solve(self.matrix, chart(self.destination[0], z))
        )
        return chart(
            self.destination[1],
            self.matrix @ chart(self.source[0], apply(weights, local, 6)),
        )


def align(left, right, x, y, start, end, bad, compare_point=False):
    # This function gets reference callbacks and point states, never the tasks.
    basis, _ = bridges(
        [derivative(r) for r in left[:3]], [derivative(r) for r in right[:3]], np.inf
    )
    a, b = charts(left[3], x), charts(right[3], y)
    a["linear"] = b["linear"] = (None, None)
    out = {}
    for name in ["linear", "short", "orbit", "mismatch"]:
        kind = "orbit" if name == "mismatch" else name
        dest = bad if name == "mismatch" else end
        u = anchor(
            basis[-3:], chart(a[kind][0], start)[:, 0], chart(b[kind][0], dest)[:, 0]
        )
        out[name] = None if u is None else Bridge(a[kind], b[kind], u)
    if compare_point:
        positions = {
            "fitted": (chart(a["orbit"][0], start), chart(b["orbit"][0], end)),
            "trajectory": (trajectory(left[3], start)[0], trajectory(right[3], end)[0]),
        }
        result = {"fitted": out["orbit"]}
        for key, dest in [
            ("trajectory", positions["trajectory"][1]),
            ("mismatch", trajectory(right[3], bad)[0]),
        ]:
            u = anchor(basis[-3:], positions["trajectory"][0][:, 0], dest[:, 0])
            result[key] = None if u is None else Bridge(a["orbit"], b["orbit"], u)
        return result, positions
    return out


def trial(seed, followup=False, compare_point=False):
    if compare_point:
        followup = True
    positions = {}
    streams = np.random.SeedSequence(seed).spawn(8)
    r = [np.random.default_rng(s) for s in streams]
    src, dst = (
        ("tanh", "sine")
        if seed < (320 if compare_point else 280 if followup else 240)
        else ("sine", "tanh")
    )
    e, d = coordinates(r[0], src)
    f, g = coordinates(r[1], dst)
    x, y = [stream.uniform(-1.6, 1.6, (3, 1024)) for stream in r[2:4]]
    fitted = {}
    conditions = {"clean": 0.0, "distorted": 0.003}
    if followup:
        conditions["nonlinear"] = 0.003
    for condition, noise in conditions.items():
        left = references(
            (e, d), np.random.default_rng(streams[4]), noise, condition == "nonlinear"
        )
        right = references(
            (f, g), np.random.default_rng(streams[5]), noise, condition == "nonlinear"
        )
        if compare_point:
            fitted[condition], positions[condition] = align(
                detrend(left), detrend(right), x, y, e(P), f(P), f(BAD), True
            )
            continue
        fitted[condition] = align(left, right, x, y, e(P), f(P), f(BAD))
        if followup:
            fitted[condition] = {
                "orbit": fitted[condition]["orbit"],
                "corrected": align(
                    detrend(left), detrend(right), x, y, e(P), f(P), f(BAD)
                )["orbit"],
            }
    # Fit target weights only after all alignment policies are frozen.
    train = r[6].uniform(-1, 1, (3, 2048))
    weights = fit(
        e(train), np.vstack([e(rule(train)) for rule in RULES.values()]), 6
    ).reshape(2, 3, -1)
    test = r[7].uniform(-1, 1, (3, 256))
    z = f(test)
    out = {
        "seed": seed,
        "donor_family": src,
        "donor": {},
        "direct": {},
        **{k: {} for k in conditions},
    }
    for (name, rule), w in zip(RULES.items(), weights, strict=True):
        truth = rule(test)
        donor = d(apply(w, e(test), 6))
        out["donor"][name] = finite(error(donor, truth))
        out["direct"][name] = finite(error(g(apply(w, z, 6)), truth))
        for cond, methods in fitted.items():
            for kind, bridge in methods.items():
                scores = out[cond].setdefault(kind, {})
                if bridge is None:
                    scores[name] = None
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    pred = g(bridge.execute(z, w))
                    scores[name] = {
                        "truth": finite(error(pred, truth)),
                        "donor": finite(error(pred, donor)),
                    }
    if compare_point:
        jac_e, jac_f = derivative(e), derivative(f)
        exact = jac_f @ np.linalg.inv(jac_e)
        out["diagnostics"] = {}
        for condition, points in positions.items():
            out["diagnostics"][condition] = {}
            for name, (a, b) in points.items():
                bridge = fitted[condition][name]
                out["diagnostics"][condition][name] = {
                    "source": error(a, jac_e @ P),
                    "destination": error(b, jac_f @ P),
                    "map": None if bridge is None else error(bridge.matrix, exact),
                }
    return out


def summarize(rows):
    out = {}
    for family in BASES:
        group = [r for r in rows if r["donor_family"] == family]
        stats = {"n": len(group)}
        for key in ["donor", "direct"]:
            stats[key] = sum(all(passed(r[key][name]) for name in RULES) for r in group)
        for cond in (
            k
            for k in group[0]
            if k not in ("seed", "donor_family", "donor", "direct", "diagnostics")
        ):
            stats[cond] = {}
            for method in group[0][cond]:
                arms = [r[cond][method] for r in group]

                def ok(arm, k):
                    return all(
                        arm[name] is not None and passed(arm[name][k]) for name in RULES
                    )

                stats[cond][method] = {
                    "both": sum(ok(a, "truth") for a in arms),
                    "match_donor": sum(ok(a, "donor") for a in arms),
                    "missing": sum(a["rotation"] is None for a in arms),
                }
                for name in RULES:
                    stats[cond][method][name] = sum(
                        a[name] is not None and passed(a[name]["truth"]) for a in arms
                    )
        out[family] = stats
    return out


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(220, 260)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "orbit.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
