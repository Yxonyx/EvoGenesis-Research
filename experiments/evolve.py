"""Small fixed-budget search over eight blocks of two frozen activation offsets."""

import json

import numpy as np
from activation_probe import Tap, capture, decode
from channel_scan import donor
from generalization import offsets
from pilot import PARENTS, ROOT, mx


def dataset(stage):
    n = [8, 12, 24][stage]
    start = [41, 51, 71][stage]
    rng = np.random.default_rng(900 + stage)
    pool = [(a, b) for a in range(start, start + 10) for b in range(21, 31)]
    pairs = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
    templates = [
        "Compute {}. Respond with one integer only.",
        "What is {}? Return only the numerical answer.",
        "Calculate {}. Reply with the result as a single integer.",
    ]
    data = {}
    for op, fn in [("+", int.__add__), ("-", int.__sub__), ("*", int.__mul__)]:
        data[op] = [
            (templates[stage].format(f"{a} {op} {b}"), str(fn(a, b))) for a, b in pairs
        ]
        if stage == 2:
            data["repeat" + op] = [
                (templates[0].format(f"{a} {op} {b}"), str(fn(a, b))) for a, b in pairs
            ]
    mixed = [(a, b) if i % 2 else (b, a) for i, (a, b) in enumerate(pairs)]
    data["max"] = [
        (f"Return only the greater of {a} and {b}.", str(max(a, b))) for a, b in mixed
    ]
    p = [10, 20, 60][stage]
    data["parity"] = [
        (
            f"Is {i} even or odd? Reply only with even or odd.",
            "even" if i % 2 == 0 else "odd",
        )
        for i in range(p, p + n)
    ]
    data["copy"] = [
        (f"Copy this code exactly: H{a}r{b}", f"H{a}r{b}") for a, b in mixed
    ]
    data["extract"] = [
        (
            f"Box A holds {a} items. Box B holds {b} items. How many items are in box B? Reply with digits only.",
            str(b),
        )
        for a, b in mixed
    ]
    return {k: [{"prompt": q, "gold": g} for q, g in rows] for k, rows in data.items()}


class Bench:
    def __init__(self, model, tok, tap, stage):
        self.model, self.tok, self.tap = model, tok, tap
        self.data = dataset(stage)
        self.cache = {}
        for k, rows in self.data.items():
            ids = [
                list(
                    tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
                for r in rows
            ]
            assert len({len(x) for x in ids}) == 1, k
            self.cache[k] = (ids, capture(model, {10: tap}, ids)[10])

    def test(self, v, limit=8):
        arms = {}
        for k, rows in self.data.items():
            ids, base = self.cache[k]
            try:
                if v is not None:
                    self.tap.position = len(ids[0]) - 1
                    self.tap.value = base + v
                arms[k] = decode(self.model, self.tok, ids, rows, limit=limit)
            finally:
                self.tap.position = None
                self.tap.value = None
        counts = {k: v["correct"] for k, v in arms.items()}
        for i, k in enumerate(["even", "odd"]):
            counts[k] = sum(
                j not in arms["parity"]["unfinished"] and s.strip() == k
                for j, s in enumerate(arms["parity"]["answers"])
                if j % 2 == i
            )
        return {"counts": counts, "raw": arms}


def vector(genes, parents):
    if genes is None:
        return None
    w = mx.array(np.array(genes, dtype=np.float32))
    return sum(
        mx.repeat(w[:, i], 128) * parents[k] for i, k in enumerate(["true", "text"])
    )


def fitness(record, base):
    c = record["counts"]
    losses = sum(
        max(0, base[k] - c[k]) for k in ["max", "even", "odd", "copy", "extract"]
    )
    return (
        -losses,
        sum(c[k] for k in "+-*"),
        sum(c[k] for k in ["max", "parity", "copy", "extract"]),
    )


def search(bench, parents, method):
    rng = np.random.default_rng(909)
    base = bench["base"]["counts"]
    log = []
    for generation in range(4):
        elite = sorted(
            range(len(log)), key=lambda i: fitness(log[i], base), reverse=True
        )[:4]
        for j in range(4):
            ancestors = []
            if not generation or method == "random":
                genes = rng.uniform(-0.2, 0.95, (8, 2))
            else:
                ancestors = [int(elite[j])]
                genes = np.array(log[elite[j]]["genes"])
                if method == "cross":
                    other = elite[(j + 1) % 4]
                    ancestors.append(int(other))
                    genes = np.where(
                        rng.random((8, 1)) < 0.5, genes, log[other]["genes"]
                    )
                genes = np.clip(genes + rng.normal(0, 0.18, (8, 2)), -0.2, 0.95)
            result = bench["engine"].test(vector(genes, parents))
            log.append(dict(result, genes=genes.tolist(), ancestors=ancestors))
        print(method, generation, max(fitness(x, base) for x in log), flush=True)
    return log


def run(model, tok, tap):
    parents = offsets(model, tok, {10: tap})
    dev = Bench(model, tok, tap, 0)
    base = dev.test(None)
    print("dev", base["counts"], flush=True)
    logs = {
        m: search({"base": base, "engine": dev}, parents, m)
        for m in ["cross", "mutation", "random"]
    }
    val = Bench(model, tok, tap, 1)
    vb = val.test(None)
    checks = {}
    winners = {}
    for m, log in logs.items():
        ids = sorted(
            range(len(log)), key=lambda i: fitness(log[i], base["counts"]), reverse=True
        )[:2]
        checks[m] = {i: val.test(vector(log[i]["genes"], parents)) for i in ids}
        winners[m] = max(ids, key=lambda i: fitness(checks[m][i], vb["counts"]))
    print("frozen", winners, flush=True)
    final = Bench(model, tok, tap, 2)
    vectors = {"base": None, "equation": parents["true"], "text": parents["text"]}
    vectors.update(
        {m: vector(logs[m][i]["genes"], parents) for m, i in winners.items()}
    )
    results = {}
    for k, v in vectors.items():
        results[k] = final.test(v)
        print(k, results[k]["counts"], flush=True)
    return {
        "parent": PARENTS[1],
        "dev": dev.data,
        "dev_base": base,
        "logs": logs,
        "validation": val.data,
        "val_base": vb,
        "checks": checks,
        "winners": winners,
        "test": final.data,
        "results": results,
    }


if __name__ == "__main__":
    model, tok = donor()
    tap = Tap(model.layers[10])
    try:
        model.layers[10] = tap
        report = run(model, tok, tap)
    finally:
        model.layers[10] = tap.block
    (ROOT / "evolve.json").write_text(json.dumps(report, indent=2) + "\n")
