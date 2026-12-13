"""012: identify the remaining free coordinates using one paired encoder state."""

import json

import numpy as np
from ambiguity import bridges, transport
from learned_transfer import ROOT, I, error, fit_parent, rotation


def anchor(q, source, destination):
    if not len(q):
        return None
    design = (q @ source).T
    weights, _, rank, _ = np.linalg.lstsq(design, destination, rcond=1e-5)
    if rank < len(q) or error(design @ weights, destination) > 0.0001:
        return None
    u = np.einsum("i,ijk->jk", weights, q)
    return u if np.linalg.cond(u) < 1e5 else None


def fallback(fit, refs, rng):
    e = fit[0]
    x = rng.normal(size=(3, 96))
    z = e @ x
    pinv = np.linalg.pinv(z)
    d = x @ pinv
    a = np.stack([e @ (r @ x) @ pinv for r in refs])
    pred = d @ np.array([I, *a]) @ z
    return e, d, a, error(pred, np.array([I, *refs]) @ x), 0


def trial(seed, axes=(2, 2, 2)):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    refs = [rotation(i, t) for i, t in zip(axes, [0.51, 1.12, -0.83], strict=True)]
    fits = [fit_parent(streams[j], refs, 5)[0] for j in range(2)]
    before = [p[3] for p in fits]
    original_maps = len(bridges(fits[0][2], fits[1][2], 1e-4)[0])
    (e, d, a, ea, _), (f, g, b, eb, _) = [
        fallback(p, refs, streams[4 + j]) if p[3] >= 1e-6 else p
        for j, p in enumerate(fits)
    ]
    q, _ = bridges(a, b, 1e-4)
    point = np.array([1.0, 2.0, 3.0])
    # No decoder, target operator or test answer enters these fits.
    maps = {
        "anchor": anchor(q, e @ point, f @ point),
        "axis": anchor(q, e[:, 2], f[:, 2]),
        "mismatch": anchor(q, e @ point, f @ np.array([-2.0, 1.0, 3.0])),
        "no_references": anchor(np.eye(9).reshape(9, 3, 3), e @ point, f @ point),
    }
    record = {
        "seed": seed,
        "axes": list(axes),
        "loss_before": before,
        "original_maps": original_maps,
        "fallback": max(before) >= 1e-6,
        "loss_after": [ea, eb],
        "maps": len(q),
        "targets": {},
    }
    # Independent check only. Never used to fit, select or refine the map.
    probe = np.array([3.0, -1.0, 2.0])
    record["check_error"] = {
        name: None if u is None else error(u @ (e @ probe), f @ probe)
        for name, u in maps.items()
    }
    x = streams[2].normal(size=(3, 96))
    for label, axis in [("z", 2), ("x", 0)]:
        r = rotation(axis, 1.31)
        t = np.linalg.lstsq(d, r @ x, rcond=None)[0] @ np.linalg.pinv(e @ x)
        candidate, residual = transport(q, t)
        ops = {
            name: None if u is None else u @ t @ np.linalg.inv(u)
            for name, u in maps.items()
        }
        ops["unanchored"] = candidate
        test = streams[3].normal(size=(3, 256))
        gold = r @ test
        scores = {
            k: None if op is None else error(g @ op @ f @ test, gold)
            for k, op in ops.items()
        }
        record["targets"][label] = {"scores": scores, "unanchored_residual": residual}
    return record


if __name__ == "__main__":
    runs = {
        "replay": [trial(i) for i in range(20, 40)],
        "fresh": [trial(i) for i in range(40, 80)],
        "mixed_axis_repair": [trial(i, (2, 1, 0)) for i in range(20, 40)],
    }
    for name, rows in runs.items():
        print(name, len(rows), "fallback", sum(r["fallback"] for r in rows))
        for label in ("z", "x"):
            for key in rows[0]["targets"][label]["scores"]:
                values = [r["targets"][label]["scores"][key] for r in rows]
                valid = [v for v in values if v is not None]
                print(
                    label,
                    key,
                    len(valid),
                    sum(v < 0.01 for v in valid),
                    max(valid, default=None),
                )
    (ROOT / "results" / "one_point.json").write_text(json.dumps(runs, indent=2) + "\n")
