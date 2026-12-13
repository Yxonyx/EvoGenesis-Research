"""Last prompt position patching with separated calibration and evaluation arithmetic."""

import json
import random

from channel_scan import Gate, donor
from pilot import PARENTS, ROOT, mx, nn
from prefix_probe import build


class Tap(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.is_attention_layer = block.is_attention_layer
        self.position = None
        self.value = None
        self.capture = False

    def __call__(self, x, mask=None, cache=None):
        assert cache is None
        y = self.block(x, mask=mask, cache=cache)
        if self.capture:
            self.value = y[:, -1:, :]
        if self.position is None:
            return y
        return mx.concatenate(
            [
                y[:, : self.position],
                self.value.astype(y.dtype),
                y[:, self.position + 1 :],
            ],
            axis=1,
        )


def capture(model, taps, ids):
    for tap in taps.values():
        tap.capture = True
    model.model(mx.array(ids))
    states = {i: t.value for i, t in taps.items()}
    mx.eval(*states.values())
    for tap in taps.values():
        tap.capture = False
        tap.value = None
    return states


def decode(model, tok, ids, rows, limit=8):
    x = mx.array(ids)
    out = [[] for _ in rows]
    done = set()
    for _ in range(limit):
        y = model.model.embed_tokens.as_linear(model.model(x)[:, -1, :]).argmax(axis=-1)
        for i, k in enumerate(y.tolist()):
            if k in tok.eos_token_ids:
                done.add(i)
            elif i not in done:
                out[i].append(k)
        if len(done) == len(rows):
            break
        x = mx.concatenate([x, y[:, None]], axis=1)
    answers = [tok.decode(s) for s in out]
    return {
        "correct": sum(
            i in done and s.strip() == rows[i]["gold"] for i, s in enumerate(answers)
        ),
        "shifted_gold": sum(
            i in done and s.strip() == rows[(i + 1) % len(rows)]["gold"]
            for i, s in enumerate(answers)
        ),
        "answers": answers,
        "unfinished": sorted(set(range(len(rows))) - done),
    }


def cases(tok, cal):
    used = {r["gold"] for rows in cal.values() for r in rows}
    pairs = [
        (a, b)
        for a in range(71, 90)
        for b in range(11, 22)
        if all(str(x) not in used for x in (a + b, a - b, a * b))
    ]
    random.Random(707).shuffle(pairs)
    chosen = []
    for a, b in pairs:
        if all(a + b != c + d and a - b != c - d and a * b != c * d for c, d in chosen):
            chosen.append((a, b))
    print(chosen, flush=True)
    data = {}
    for op, fn in [("+", int.__add__), ("-", int.__sub__), ("*", int.__mul__)]:
        rows = []
        for a, b in chosen:
            prompt = f"Compute {a} {op} {b}. Respond with one integer only."
            ids = list(
                tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            assert str(fn(a, b)) not in used
            rows.append(
                {
                    "prompt": prompt,
                    "gold": str(fn(a, b)),
                    "empty": ids,
                    "true": ids
                    + list(tok.encode(f"{a} {op} {b} =", add_special_tokens=False)),
                }
            )
        data[op] = rows
    return data


def run(model, tok, rows, cal, taps):
    empty = [r["empty"] for r in rows]
    true = [r["true"] for r in rows]
    result = {
        "empty": decode(model, tok, empty, rows),
        "true": decode(model, tok, true, rows),
    }
    src = {
        k: capture(model, taps, [r["inputs"][k] for r in cal])
        for k in ("empty", "true", "text")
    }
    base = capture(model, taps, empty)
    eq = capture(model, taps, true)
    for i, tap in taps.items():

        def delta(k, i=i):
            return (
                src[k][i].astype(mx.float32) - src["empty"][i].astype(mx.float32)
            ).mean(axis=0, keepdims=True)

        for label, value in [
            ("self", base[i]),
            ("same", eq[i]),
            ("shift", mx.concatenate([eq[i][1:], eq[i][:1]], axis=0)),
            ("mean", base[i] + delta("true")),
            ("text", base[i] + delta("text")),
        ]:
            tap.position = len(empty[0]) - 1
            tap.value = value
            try:
                arm = decode(model, tok, empty, rows)
            finally:
                tap.position = None
                tap.value = None
            if label == "self":
                assert arm == result["empty"]
            else:
                result[f"{i}/{label}"] = arm
    return result


def main():
    model, tok = donor()
    cal = build(tok)
    data = cases(tok, cal)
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
        for op, rows in data.items():
            arms[op] = run(model, tok, rows, cal[op], taps)
            print(
                op,
                [(k, v["correct"], v["shifted_gold"]) for k, v in arms[op].items()],
                flush=True,
            )
    finally:
        for i, t in taps.items():
            model.layers[i] = t.block
        conv.out_proj = orig
    (ROOT / "activation_probe.json").write_text(
        json.dumps({"model": PARENTS[1], "data": data, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
