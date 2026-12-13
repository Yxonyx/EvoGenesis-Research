"""011: independent deep linear networks with learned rotation operators."""

import json
from pathlib import Path

import numpy as np
from ambiguity import bridges, transport

I = np.eye(3)
ROOT = Path(__file__).resolve().parents[1]


def rotation(axis, theta):
    i, j = (axis + 1) % 3, (axis + 2) % 3
    r = I.copy()
    r[i, i] = r[j, j] = np.cos(theta)
    r[j, i] = np.sin(theta)
    r[i, j] = -np.sin(theta)
    return r


def train(rng, refs):
    # Four paths: identity reconstruction and three learned operators.
    x = rng.normal(size=(3, 96))
    y = np.array([I, *refs]) @ x
    params = rng.normal(size=(5, 3, 3)) * 0.4
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    for step in range(1, 3001):
        enc, dec = params[:2]
        ops = np.concatenate([I[None], params[2:]])
        z = enc @ x
        h = ops @ z
        err = dec @ h - y
        rel = np.linalg.norm(err) / np.linalg.norm(y)
        if rel < 1e-9 or step == 3000:
            break
        dh = dec.T @ err
        grad = np.empty_like(params)
        grad[0] = (ops.transpose(0, 2, 1) @ dh).sum(axis=0) @ x.T
        grad[1] = (err @ h.transpose(0, 2, 1)).sum(axis=0)
        grad[2:] = dh[1:] @ z.T
        grad /= x.shape[1]
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        lr = 0.02 if step < 1500 else 0.002
        params -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return enc, dec, params[2:], float(rel), step


def one_map(q):
    if not len(q):
        return None
    coeff = np.random.default_rng(1011).normal(size=(64, len(q)))
    maps = np.einsum("ij,jkl->ikl", coeff, q)
    return min(maps, key=np.linalg.cond)


def error(pred, target):
    return float(np.linalg.norm(pred - target) / np.linalg.norm(target))


def fit_parent(stream, refs, attempts):
    losses = []
    for _ in range(attempts):
        fit = train(stream, refs)
        losses.append(fit[3])
        if fit[3] < 1e-6:
            break
    return fit, losses


def trial(seed, axes, attempts=1):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    refs = [rotation(i, t) for i, t in zip(axes, [0.51, 1.12, -0.83], strict=True)]
    (e, d, a, ea, sa), donor_history = fit_parent(streams[0], refs, attempts)
    (f, g, b, eb, sb), host_history = fit_parent(streams[1], refs, attempts)
    q, s = bridges(a, b, 1e-4)
    bad, _ = bridges(a, np.roll(b, 1, axis=0), 1e-4)
    u = one_map(q)
    out = {
        "seed": seed,
        "axes": axes,
        "loss": [ea, eb],
        "steps": [sa, sb],
        "maps": len(q),
        "wrong_maps": len(bad),
        "spectrum": s.tolist(),
        "targets": {},
    }
    if attempts > 1:
        out["training_history"] = [donor_history, host_history]
    x = streams[2].normal(size=(3, 96))
    for label, axis in [("z", 2), ("x", 0)]:
        r = rotation(axis, 1.31)
        # Only the donor gets examples of the new operation.
        t = np.linalg.lstsq(d, r @ x, rcond=None)[0] @ np.linalg.pinv(e @ x)
        candidate, residual = transport(q, t)
        wrong, _ = transport(bad, t)
        single = None if u is None else u @ t @ np.linalg.pinv(u)
        single_res = None if u is None else error(single @ u, u @ t)
        methods = {
            "all": candidate,
            "single": single,
            "direct": t,
            "skip": I,
            "wrong": wrong,
        }
        test = streams[3].normal(size=(3, 256))
        gold = r @ test
        scores = {
            k: None if op is None else error(g @ op @ f @ test, gold)
            for k, op in methods.items()
        }
        out["targets"][label] = {
            "donor": error(d @ t @ e @ test, gold),
            "residual": residual,
            "single_residual": single_res,
            "scores": scores,
        }
    return out


def summarize(rows):
    summary = {}
    for axes in ["222", "210"]:
        for label in ["z", "x"]:
            trials = [r for r in rows if "".join(map(str, r["axes"])) == axes]
            cases = [r["targets"][label] for r in trials]
            stats = {"n": len(cases), "maps": [r["maps"] for r in trials]}
            for method in ("all", "single", "direct", "skip", "wrong"):
                values = [
                    c["scores"][method]
                    for c in cases
                    if c["scores"][method] is not None
                ]
                stats[method] = {
                    "attempted": len(values),
                    "success": sum(v < 0.01 for v in values),
                    "median": float(np.median(values)) if values else None,
                }
            for method, key in [("all", "residual"), ("single", "single_residual")]:
                pairs = [
                    (c[key] < 0.01, c["scores"][method] < 0.01)
                    for c in cases
                    if c[key] is not None
                ]
                stats[method]["accept"] = sum(int(p) for p, _ in pairs)
                stats[method]["correct_decisions"] = sum(int(p == y) for p, y in pairs)
            summary[axes + label] = stats
    return summary


if __name__ == "__main__":
    rows = [trial(seed, axes) for axes in ([2, 2, 2], [2, 1, 0]) for seed in range(20)]
    summary = summarize(rows)
    print(json.dumps(summary))
    (ROOT / "results" / "learned_transfer.json").write_text(
        json.dumps({"summary": summary, "runs": rows}, indent=2) + "\n"
    )
