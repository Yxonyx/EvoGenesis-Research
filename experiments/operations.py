"""Paired order test of a frozen channel choice. No further channel search."""

import json
import random

from channel_scan import Gate, donor
from localize import evaluate
from pilot import PARENTS, ROOT, mx


def groups():
    # Keep both operands two digits; the difference must not equal either one.
    pairs = random.Random(505).sample(
        [(a, b) for a in range(11, 20) for b in range(23, 31) if b != 2 * a], 16
    )
    for op, fn in [
        ("+", int.__add__),
        ("-", int.__sub__),
        ("*", int.__mul__),
        ("max", max),
        ("min", min),
    ]:
        for style in (
            ["integer"] if op in ("max", "min") else ["integer", "short", "reference"]
        ):
            # The old digits-only instruction excludes negative answers.
            for order in ["small", "large"]:
                if op == "-" and style == "reference" and order == "small":
                    continue
                rows = []
                for lo, hi in pairs:
                    a, b = (lo, hi) if order == "small" else (hi, lo)
                    expr = f"{a} {op} {b}"
                    if op in ("max", "min"):
                        prompt = f"Which number is {'larger' if op == 'max' else 'smaller'}, {a} or {b}? Reply with one integer only."
                    else:
                        prompt = {
                            "integer": f"Compute {expr}. Respond with one integer only.",
                            "short": f"What is {expr}? Give just the answer.",
                            "reference": f"Compute {expr}. Respond with digits only.",
                        }[style]
                    rows.append((a, b, prompt, fn(a, b)))
                yield f"{op}/{style}/{order}", rows


def measure(model, tok, data):
    results = {}
    for key, rows in data.items():
        answers = evaluate(model, tok, [(key, p, str(g)) for _, _, p, g in rows])
        labels = []
        for (a, b, _, g), (s, eos) in zip(rows, answers, strict=True):
            labels.append([int(eos and s.strip() == str(v)) for v in (a, b, g)])
        results[key] = {
            "answers": answers,
            "counts": list(map(sum, zip(*labels, strict=True))),
            "first": [x[0] for x in labels],
        }
    return results


def main():
    data = dict(groups())
    model, tok = donor()
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)
    arms = {}
    try:
        for ch in [None, 175, 448]:
            if ch is not None:
                gate.keep = mx.arange(gate.width) != ch
                conv.out_proj = gate
            name = "baseline" if ch is None else str(ch)
            arms[name] = measure(model, tok, data)
            print(name, flush=True)
    finally:
        conv.out_proj = orig
    assert measure(model, tok, data) == arms["baseline"]
    for k in data:
        print(k, *[a[k]["counts"] for a in arms.values()])
    (ROOT / "operations.json").write_text(
        json.dumps({"model": PARENTS[1], "data": data, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
