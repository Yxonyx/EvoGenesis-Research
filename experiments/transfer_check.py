"""Fresh inputs, layer 10, one pooled offset for all three operations."""

import json
import random

from activation_probe import Tap, capture, decode
from channel_scan import Gate, donor
from pilot import ROOT, mx
from prefix_probe import build


def pooled_states(model, taps, cal, space):
    vectors = {}
    for key in ["empty", "true", "text", "space"]:
        states = []
        for rows in cal.values():
            ids = [
                r["inputs"]["empty" if key == "space" else key]
                + ([] if key == "empty" else space)
                for r in rows
            ]
            states.append(capture(model, taps, ids)[10].astype(mx.float32))
        vectors[key] = mx.concatenate(states, axis=0).mean(axis=0, keepdims=True)
    return vectors


def check(model, tok, taps):
    cal = build(tok)
    space = list(tok.encode(" ", add_special_tokens=False))
    used = {r["gold"] for rows in cal.values() for r in rows}
    pairs = random.Random(708).sample(
        [
            (a, b)
            for a in range(91, 100)
            for b in range(22, 28)
            if str(a - b) not in used
        ],
        24,
    )
    vectors = pooled_states(model, taps, cal, space)
    results = {}
    for op, fn in [("+", int.__add__), ("-", int.__sub__), ("*", int.__mul__)]:
        rows = [
            {
                "prompt": f"Compute {a} {op} {b}. Respond with one integer only.",
                "gold": str(fn(a, b)),
            }
            for a, b in pairs
        ]
        assert all(r["gold"] not in used for r in rows)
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
        base = capture(model, taps, ids)[10]
        arms = {"baseline": decode(model, tok, ids, rows)}
        tap = taps[10]
        try:
            for k, value in vectors.items():
                tap.position = len(ids[0]) - 1
                tap.value = base + (value - vectors["empty"])
                arms[k] = decode(model, tok, ids, rows)
        finally:
            tap.position = None
            tap.value = None
        assert arms["empty"] == arms["baseline"]
        results[op] = {"rows": rows, "arms": arms}
        print(op, {k: v["correct"] for k, v in arms.items()}, flush=True)
    return results


if __name__ == "__main__":
    model, tok = donor()
    taps = {10: Tap(model.layers[10])}
    conv = model.layers[7].conv
    orig = conv.out_proj
    try:
        model.layers[10] = taps[10]
        results = {"intact": check(model, tok, taps)}
        gate = Gate(orig)
        gate.keep = mx.arange(gate.width) != 175
        conv.out_proj = gate
        results["ablated"] = check(model, tok, taps)
    finally:
        model.layers[10] = taps[10].block
        conv.out_proj = orig
    (ROOT / "transfer_check.json").write_text(json.dumps(results, indent=2) + "\n")
