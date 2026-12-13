"""Fresh arithmetic pairs, with removal, retention and random control arms."""

import json
import random
import re

from channel_scan import Gate, donor
from localize import evaluate
from pilot import ROOT, mx


def tasks():
    pairs = random.Random(404).sample(
        [(a, b) for a in range(20, 40) for b in range(51, 60)], 12
    )
    templates = {
        "reference": "Compute {a} + {b}. Respond with digits only.",
        "short": "What does {a} plus {b} equal? Write only the result in digits.",
        "strict": "Calculate {a} + {b}. Your entire response must be a single number.",
        "equation": "Compute {a} + {b}. Respond with the full equation only.",
        "extract": "Given {a} + {b} = {c}, copy only the number to the right of the equals sign.",
        "copy": "Copy exactly this string and nothing else: R{a}k{b}",
    }
    return [
        (
            k,
            t.format(a=a, b=b, c=a + b),
            f"R{a}k{b}" if k == "copy" else str(a + b),
            f"{a}+{b}={a + b}",
        )
        for k, t in templates.items()
        for a, b in pairs
    ]


def measure(model, tok, rows):
    answers = evaluate(model, tok, [r[:3] for r in rows])
    summary = {}
    for (family, _, gold, eq), (s, eos) in zip(rows, answers, strict=True):
        counts = summary.setdefault(family, [0, 0, 0, 0])
        counts[0] += int(eos and s.strip() == gold)
        counts[1] += int(eos and re.sub(r"\s+", "", s) == eq)
        counts[2] += int(eos and bool(re.fullmatch("[0-9]+", s.strip())))
        counts[3] += int(not eos)
    return {"answers": answers, "summary": summary}


def main():
    rank = json.loads((ROOT / "channel_scan.json").read_text())["rank"]
    model, tok = donor()
    rows = tasks()
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)
    assert sorted(rank) == list(range(gate.width))
    configs = {
        "drop1": ([rank[0]], 0),
        "drop_second": ([rank[1]], 0),
        "drop4": (rank[:4], 0),
        "retain1": (rank[1:], 0),
        "retain4": (rank[4:], 0),
        "off": (rank, 0),
        "boost1": ([rank[0]], 1.5),
    }
    for i, channel in enumerate(random.Random(405).sample(range(gate.width), 5)):
        configs[f"random{i}"] = ([channel], 0)
    arms = {"baseline": measure(model, tok, rows)}
    try:
        conv.out_proj = gate
        for name, (indices, gain) in configs.items():
            mask = [1.0] * gate.width
            for i in indices:
                mask[i] = gain
            gate.keep = mx.array(mask)
            arms[name] = measure(model, tok, rows)
            print(name, arms[name]["summary"], flush=True)
    finally:
        conv.out_proj = orig
    assert measure(model, tok, rows) == arms["baseline"]
    (ROOT / "channel_test.json").write_text(
        json.dumps({"rows": rows, "configs": configs, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
