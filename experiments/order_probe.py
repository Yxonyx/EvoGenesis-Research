"""Exploratory post-hoc check: does the answer follow operand position?"""

import json

from channel_scan import Gate, donor
from channel_test import measure, tasks
from pilot import ROOT, mx


def main():
    rows = []
    for family, prompt, gold, eq in tasks():
        if family != "reference":
            continue
        a, b = eq.split("=")[0].split("+")
        rows.extend(
            [
                (family, prompt, gold, eq),
                (
                    "swapped",
                    prompt.replace(f"{a} + {b}", f"{b} + {a}"),
                    gold,
                    f"{b}+{a}={gold}",
                ),
            ]
        )
    model, tok = donor()
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)
    arms = {}
    try:
        for i in [None, 175, 448]:
            if i is not None:
                gate.keep = mx.arange(gate.width) != i
                conv.out_proj = gate
            parts = [measure(model, tok, rows[j::2]) for j in (0, 1)]
            arm = {
                "answers": [
                    v
                    for pair in zip(
                        parts[0]["answers"], parts[1]["answers"], strict=True
                    )
                    for v in pair
                ],
                "summary": {**parts[0]["summary"], **parts[1]["summary"]},
            }
            hits = [
                eos and s.strip() == r[3].split("+")[0]
                for (s, eos), r in zip(arm["answers"], rows, strict=True)
            ]
            arm["first_by_order"] = [sum(hits[::2]), sum(hits[1::2])]
            arm["first_both"] = sum(
                x and y for x, y in zip(hits[::2], hits[1::2], strict=True)
            )
            arms[str(i)] = arm
            print(i, arm["first_by_order"], arm["first_both"], arm["summary"])
    finally:
        conv.out_proj = orig
    (ROOT / "order_probe.json").write_text(
        json.dumps({"rows": rows, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
