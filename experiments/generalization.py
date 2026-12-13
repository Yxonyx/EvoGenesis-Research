"""Frozen 007 steering at layer 10, with matched Gaussian direction controls."""

import json
import random

import numpy as np
from activation_probe import Tap, capture, decode
from channel_scan import donor
from pilot import PARENTS, ROOT, mx
from prefix_probe import build
from transfer_check import pooled_states


def tasks():
    pairs = random.Random(808).sample(
        [(a, b) for a in range(52, 70) for b in range(31, 40)], 20
    )
    templates = {
        "original": "Compute {}. Respond with one integer only.",
        "answer": "What is {}? Return only the numerical answer.",
        "digits": "Evaluate {}. Output digits only.",
        "concise": "{} = ? Give only the result.",
    }
    groups = {}
    for name, t in templates.items():
        for op, fn in [("+", int.__add__), ("-", int.__sub__), ("*", int.__mul__)]:
            groups[name + "/" + op] = [
                {
                    "prompt": t.format(f"{a} {op} {b}"),
                    "gold": str(fn(a, b)),
                    "expr": f"{a}{op}{b}",
                }
                for a, b in pairs
            ]
    mixed = [(a, b) if i % 2 else (b, a) for i, (a, b) in enumerate(pairs)]
    groups["max"] = [
        {"prompt": f"Return only the greater of {a} and {b}.", "gold": str(max(a, b))}
        for a, b in mixed
    ]
    groups["parity"] = [
        {
            "prompt": f"Is {a} even or odd? Reply only with even or odd.",
            "gold": "even" if a % 2 == 0 else "odd",
        }
        for a in range(40, 60)
    ]
    groups["copy"] = [
        {"prompt": f"Copy this code exactly: Z{a}q{b}", "gold": f"Z{a}q{b}"}
        for a, b in mixed
    ]
    groups["extract"] = [
        {
            "prompt": f"Box A holds {a} items. Box B holds {b} items. How many items are in box B? Reply with digits only.",
            "gold": str(b),
        }
        for a, b in mixed
    ]
    return groups


def offsets(model, tok, taps):
    states = pooled_states(
        model, taps, build(tok), list(tok.encode(" ", add_special_tokens=False))
    )
    out = {}
    for key in ["true", "text"]:
        v = states[key] - states["empty"]
        out[key] = v
        for seed in range(5):
            r = mx.array(
                np.random.default_rng(8080 + seed)
                .normal(size=v.shape)
                .astype(np.float32)
            )
            out[f"{key}_{seed}"] = r * mx.sqrt(mx.sum(v * v) / mx.sum(r * r))
    return out


def run(model, tok, taps):
    vectors = offsets(model, tok, taps)
    norms = {k: mx.sqrt(mx.sum(v * v)).item() for k, v in vectors.items()}
    for k, n in norms.items():
        assert abs(n - norms[k.split("_")[0]]) < 1e-4 * n
    results = {}
    for name, rows in tasks().items():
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
        assert len({len(x) for x in ids}) == 1, name
        base = capture(model, taps, ids)[10]
        arms = {"base": decode(model, tok, ids, rows)}
        tap = taps[10]
        try:
            tap.position = len(ids[0]) - 1
            for key, vector in vectors.items():
                tap.value = base + vector
                arms[key] = decode(model, tok, ids, rows)
        finally:
            tap.position = None
            tap.value = None
        results[name] = {"rows": rows, "arms": arms}
        print(name, *[v["correct"] for v in arms.values()], flush=True)
    return {"parent": PARENTS[1], "norms": norms, "results": results}


if __name__ == "__main__":
    model, tok = donor()
    tap = Tap(model.layers[10])
    try:
        model.layers[10] = tap
        report = run(model, tok, {10: tap})
    finally:
        model.layers[10] = tap.block
    (ROOT / "generalization.json").write_text(json.dumps(report, indent=2) + "\n")
