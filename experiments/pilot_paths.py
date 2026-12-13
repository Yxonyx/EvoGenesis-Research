"""018. Estimate a useful path center from a pilot within the query budget."""

import json

import numpy as np
from paths import ROOT, coordinates, endpoints, fit_pair, score, summarize

ARMS = ("uniform", "zero", "estimated")


def counts(pool):
    return (pool == 3).sum(1) - (pool == 4).sum(1)


def center(k, states):
    slope, offset = np.linalg.lstsq(
        np.column_stack((k, np.ones(len(k)))), states.T, rcond=None
    )[0]
    return float(-slope @ offset / max(slope @ slope, 1e-12))


def choose(k, targets):
    groups = {v: list(np.flatnonzero(k == v)[::-1]) for v in np.unique(k)}
    selected = []
    for t in targets:
        level = min(groups, key=lambda v: abs(v - t))
        selected.append(groups[level].pop())
        if not groups[level]:
            del groups[level]
    return selected


def trial(seed):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    src, dst = ("tanh", "sine") if seed < 660 else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    pools = rng[2].integers(0, 5, (2, 65536, 12), dtype=np.int8)
    pilot = np.vstack(pools[:, :128])
    pairs = [(e, d), (f, g)]
    observed = [endpoints(pair, pilot, 1) for pair in pairs]
    estimates = []
    paths = {arm: [] for arm in ARMS}
    for i, pool in enumerate(pools):
        k = counts(pool)
        c = float(
            np.mean([center(k[:128], z[:, 128 * i : 128 * (i + 1)]) for z in observed])
        )
        estimates.append(c)
        targets = rng[3].permutation(np.linspace(-5, 5, 896))
        paths["uniform"].append(pool[128:1024])
        for arm, shift in [("zero", 0), ("estimated", c)]:
            paths[arm].append(pool[128:][choose(k[128:], targets + shift)])
    fits = {}
    for arm, parts in paths.items():
        words = np.vstack(parts)
        fits[arm] = fit_pair(
            *(
                np.hstack([z, endpoints(pair, words, 1)])
                for z, pair in zip(observed, pairs, strict=True)
            )
        )
    return {**score(seed, src, rng, e, d, f, g, fits), "centers": estimates}


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(620, 700)]
    stats = summarize(rows, ("donor", "direct", *ARMS))
    print(stats)
    (ROOT / "results" / "pilot_paths.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
