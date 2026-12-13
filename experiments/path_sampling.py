"""017b. Select paths by predicted height before querying either model."""

import json

import numpy as np
from paths import (
    PROBE,
    ROOT,
    RULES,
    STEPS,
    P,
    coordinates,
    endpoints,
    fit_pair,
    passed,
    score,
    summarize,
)

SETS = {
    "one": STEPS[:1],
    "two": STEPS,
    "rational": (STEPS[0], np.array([[-0.08], [0.33], [3 / 8]])),
}


def select(pool, start, steps, rng):
    heights = np.full(len(pool), float(start))
    for j, step in enumerate(steps):
        net = (pool == 3 + 2 * j).sum(1) - (pool == 4 + 2 * j).sum(1)
        heights += net * step[2, 0]
    levels, group, counts = np.unique(heights, return_inverse=True, return_counts=True)
    order = np.argsort(group, kind="stable")
    end = counts.cumsum()
    cursor = end - counts
    chosen = []
    for h in rng.permutation(np.linspace(-1.35, 1.35, 1024)):
        i = np.argmin(abs(levels - h))
        chosen.append(order[cursor[i]])
        cursor[i] += 1
        if cursor[i] == end[i]:
            levels[i] = np.inf
    return chosen


def plan(steps, rng):
    uniform, balanced = [], []
    for anchor in (P, PROBE):
        pool = rng.integers(0, 3 + 2 * len(steps), (65536, 12), dtype=np.int8)
        uniform.append(pool[:1024])
        balanced.append(pool[select(pool, anchor[2, 0], steps, rng)])
    return {"uniform": np.vstack(uniform), "balanced": np.vstack(balanced)}


def trial(seed, split=520, sets=SETS):
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    src, dst = ("tanh", "sine") if seed < split else ("sine", "tanh")
    e, d = coordinates(rng[0], src)
    f, g = coordinates(rng[1], dst)
    fits = {}
    for i, (name, steps) in enumerate(sets.items()):
        for arm, words in plan(steps, rng[2 + i]).items():
            left = endpoints((e, d), words, len(steps), steps)
            right = endpoints((f, g), words, len(steps), steps)
            fits[name + "_" + arm] = fit_pair(left, right)
    return score(seed, src, rng, e, d, f, g, fits)


def report(rows, sets=SETS):
    keys = ["donor", "direct"]
    changes = {}
    for name in sets:
        a, b = name + "_uniform", name + "_balanced"
        keys.extend([a, b])
        diff = [
            int(all(passed(r[b][t]) for t in RULES))
            - int(all(passed(r[a][t]) for t in RULES))
            for r in rows
        ]
        changes[name] = {"gained": diff.count(1), "lost": diff.count(-1)}
    return {"summary": summarize(rows, keys), "changes": changes}


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(500, 540)]
    stats = report(rows)
    print(stats["changes"])
    (ROOT / "results" / "path_sampling.json").write_text(
        json.dumps({**stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
