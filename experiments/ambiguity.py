"""Synthetic check of operator transport across an ambiguous family of maps.
Only NumPy required. No LLM inference or fitting on target-rule examples.
"""

import json
from pathlib import Path

import numpy as np


def bridges(a, b, tol):
    # Row-major vectorization of Q A_i - B_i Q.
    m, n = len(b[0]), len(a[0])
    system = np.vstack(
        [
            np.kron(np.eye(m), x.T) - np.kron(y, np.eye(n))
            for x, y in zip(a, b, strict=True)
        ]
    )
    _, s, v = np.linalg.svd(system, full_matrices=False)
    return v[s < tol].reshape(-1, m, n), s


def transport(q, t):
    # Recover one receiver operation compatible with every admitted bridge.
    if not len(q):
        return None, None
    x = np.hstack(list(q))
    if np.linalg.matrix_rank(x) < len(x):
        return None, None
    y = np.hstack(list(q @ t))
    b = np.linalg.lstsq(x.T, y.T, rcond=None)[0].T
    return b, float(np.linalg.norm(b @ x - y) / np.linalg.norm(y))


def trial(seed, noise):
    rng = np.random.default_rng(seed)

    def orth(n):
        return np.linalg.qr(rng.normal(size=(n, n)))[0]

    def lift(u, t):
        return u @ np.kron(np.eye(len(u) // 4), t) @ u.T

    donor, host = orth(8), orth(12)
    refs = [orth(4) for _ in range(3)]

    def anchors(u):
        return [lift(u, r) + noise * orth(len(u)) for r in refs]

    a, b = anchors(donor), anchors(host)
    q, s = bridges(a, b, max(1e-9, 4 * noise))
    bad, _ = bridges(a, b[1:] + b[:1], max(1e-9, 4 * noise))
    r = orth(4)
    good = lift(donor, r)
    # A sign flip in only one indistinguishable copy leaves the norm unchanged.
    conflict = donor @ np.kron(np.diag([1.0, -1.0]), r) @ donor.T
    target = lift(host, r)
    out, err = transport(q, good)
    _, amb = transport(q, conflict)
    item = {
        "seed": seed,
        "noise": noise,
        "maps": len(q),
        "wrong_pair_maps": len(bad),
        "singular_values": s.tolist(),
        "residual": err,
        "conflict_residual": amb,
    }
    if out is not None:
        item["relative_error"] = float(
            np.linalg.norm(out - target) / np.linalg.norm(target)
        )
        item["direct_copy_error"] = float(
            np.linalg.norm(np.pad(good, ((0, 4), (0, 4))) - target)
            / np.linalg.norm(target)
        )
        # One arbitrary bridge can fit a conflicting rule perfectly in isolation.
        one = q[0]
        fit = one @ conflict @ np.linalg.pinv(one)
        item["single_residual"] = float(
            np.linalg.norm(fit @ one - one @ conflict) / np.linalg.norm(one @ conflict)
        )
    return item


if __name__ == "__main__":
    data = []
    for noise in [0.0, 0.001, 0.01, 0.05, 0.15]:
        rows = [trial(i, noise) for i in range(20)]
        data.extend(rows)
        print(
            noise,
            [
                (
                    k,
                    round(
                        float(np.median([r[k] for r in rows if r.get(k) is not None])),
                        6,
                    ),
                )
                for k in [
                    "maps",
                    "wrong_pair_maps",
                    "residual",
                    "conflict_residual",
                    "relative_error",
                    "direct_copy_error",
                    "single_residual",
                ]
                if any(r.get(k) is not None for r in rows)
            ],
        )
        if noise == 0:
            assert all(
                r["maps"] == 6
                and r["relative_error"] < 1e-10
                and r["conflict_residual"] > 0.99
                and r["wrong_pair_maps"] == 0
                for r in rows
            )
    (Path(__file__).resolve().parents[1] / "results" / "ambiguity.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
