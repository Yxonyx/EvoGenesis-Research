"""Exploratory follow-up aligned to the position after the leading space."""

import json

from activation_probe import ROOT, Gate, Tap, build, cases, donor, mx, run


def main():
    model, tok = donor()
    space = list(tok.encode(" ", add_special_tokens=False))
    assert len(space) == 1
    cal = build(tok)
    data = cases(tok, cal)
    for rows in cal.values():
        for r in rows:
            for k in ("true", "text"):
                r["inputs"][k] += space
    for rows in data.values():
        for r in rows:
            r["true"] += space
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)
    gate.keep = mx.arange(gate.width) != 175
    taps = {i: Tap(model.layers[i]) for i in [7, 10, 13, 15]}
    arms = {}
    try:
        conv.out_proj = gate
        for i, t in taps.items():
            model.layers[i] = t
        for mode in ("empty", "space"):
            arms[mode] = {}
            for op, rows in data.items():
                target = [
                    dict(r, empty=r["empty"] + (space if mode == "space" else []))
                    for r in rows
                ]
                if mode == "space":
                    for r in cal[op]:
                        r["inputs"]["empty"] += space
                arms[mode][op] = run(model, tok, target, cal[op], taps)
                print(
                    mode,
                    op,
                    [
                        (k, v["correct"], v["shifted_gold"])
                        for k, v in arms[mode][op].items()
                    ],
                    flush=True,
                )
    finally:
        for i, t in taps.items():
            model.layers[i] = t.block
        conv.out_proj = orig
    (ROOT / "space_probe.json").write_text(
        json.dumps({"space": space, "data": data, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
