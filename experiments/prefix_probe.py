"""Fixed question, controlled assistant prefixes. Score the generated suffix only."""

import json
import random

from channel_scan import Gate, donor
from localize import evaluate_ids
from pilot import PARENTS, ROOT, mx


def build(tok):
    pairs = random.Random(606).sample(
        [(a, b) for a in range(32, 40) for b in range(20, 29)], 24
    )
    cases = {}
    for op, fn in [("+", int.__add__), ("-", int.__sub__), ("*", int.__mul__)]:
        rows = []
        for a, b in pairs:
            prompt = f"Compute {a} {op} {b}. Respond with one integer only."
            ids = list(
                tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            prefixes = {
                "empty": "",
                "equals": " =",
                "text": "The final answer is =",
                "true": f"{a} {op} {b} =",
                "false": f"{a} {op} {b + 1} =",
            }
            encoded = {
                k: list(tok.encode(s, add_special_tokens=False))
                for k, s in prefixes.items()
            }
            assert [len(x) for x in encoded.values()] == [0, 1, 5, 5, 5]
            assert len({v[-1] for v in encoded.values() if v}) == 1
            rows.append(
                {
                    "prompt": prompt,
                    "gold": str(fn(a, b)),
                    "alternative": str(fn(a, b + 1)),
                    "prefixes": prefixes,
                    "inputs": {k: ids + v for k, v in encoded.items()},
                }
            )
        cases[op] = rows
    return cases


def measure(model, tok, cases):
    out = {}
    for op, rows in cases.items():
        out[op] = {}
        for key in rows[0]["inputs"]:
            answers = evaluate_ids(model, tok, [r["inputs"][key] for r in rows])
            counts = {
                field: sum(
                    eos and s.strip() == r[field]
                    for (s, eos), r in zip(answers, rows, strict=True)
                )
                for field in ("gold", "alternative")
            }
            out[op][key] = {"answers": answers, **counts}
        print(op, [(v["gold"], v["alternative"]) for v in out[op].values()], flush=True)
    return out


def main():
    model, tok = donor()
    cases = build(tok)
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)
    arms = {"baseline": measure(model, tok, cases)}
    try:
        conv.out_proj = gate
        for channel in [175, 448]:
            gate.keep = mx.arange(gate.width) != channel
            arms[str(channel)] = measure(model, tok, cases)
    finally:
        conv.out_proj = orig
    assert measure(model, tok, cases) == arms["baseline"]
    (ROOT / "prefix_probe.json").write_text(
        json.dumps({"model": PARENTS[1], "cases": cases, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
