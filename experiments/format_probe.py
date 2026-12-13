"""Exploratory paired instruction and forced-prefix EOS probe."""

import json
import random
import re
from collections import defaultdict

from localize import evaluate
from pilot import PARENTS, ROOT, load, mx, nn, snapshot_download


class Scale(nn.Module):
    def __init__(self, op, gain):
        super().__init__()
        self.op = op
        self.gain = gain

    def __call__(self, x, mask=None, cache=None):
        return self.op(x, mask=mask, cache=cache) * self.gain


def tasks():
    pairs = random.Random(301).sample(
        [(a, b) for a in range(41, 61) for b in range(30, 40)], 12
    )
    rows = []
    for a, b in pairs:
        for mode, base in [
            ("compute", f"Compute {a} + {b}."),
            ("given", f"The equation is {a} + {b} = {a + b}."),
        ]:
            for fmt, ins in [
                ("digits", "Respond with digits only."),
                ("equation", "Respond with the full equation only."),
            ]:
                rows.append(
                    [mode + "_" + fmt, base + " " + ins, str(a + b), f"{a}+{b}={a + b}"]
                )
    return rows


def stop(model, tok, rows):
    groups = defaultdict(list)
    for i, (_, prompt, gold, _) in enumerate(rows):
        ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        ids += list(tok.encode(gold, add_special_tokens=False))
        groups[len(ids)].append((i, ids))
    scores = [None] * len(rows)
    for group in groups.values():
        logits = model(mx.array([x for _, x in group]))[:, -1, :].astype(mx.float32)
        probs = mx.softmax(logits, axis=-1)[:, sorted(tok.eos_token_ids)].sum(axis=-1)
        for (i, _), p in zip(group, probs.tolist(), strict=True):
            scores[i] = p
    return scores


def test(model, tok, rows):
    answers = evaluate(model, tok, [r[:3] for r in rows])
    probs = stop(model, tok, rows)
    summary = {}
    for mode in sorted({r[0] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r[0] == mode]
        clean = [
            re.sub(r"\s+", "", answers[i][0]) if answers[i][1] else "" for i in idx
        ]
        summary[mode] = {
            "number": sum(
                bool(re.fullmatch("[0-9]+", answers[i][0].strip())) and answers[i][1]
                for i in idx
            ),
            "correct_number": sum(
                answers[i][1] and answers[i][0].strip() == rows[i][2] for i in idx
            ),
            "correct_equation": sum(
                s == rows[i][3] for i, s in zip(idx, clean, strict=True)
            ),
            "mean_eos_after_gold": sum(probs[i] for i in idx) / len(idx),
            "unfinished": sum(not answers[i][1] for i in idx),
        }
    return {"answers": answers, "eos_after_gold": probs, "summary": summary}


def main():
    repo, rev = PARENTS[1]
    model, tok = load(
        snapshot_download(
            repo,
            revision=rev,
            local_files_only=True,
            allow_patterns=["model.safetensors", "*.json", "*.jinja"],
        )
    )
    rows = tasks()
    arms = {"baseline": test(model, tok, rows)}
    for i in (7, 3, 4, 6):
        block = model.layers[i]
        op = block.conv
        try:
            for gain in (0.75, 0.5, 0.25, 0.0):
                block.conv = Scale(op, gain)
                name = f"{i}@{gain}"
                arms[name] = test(model, tok, rows)
                print(name, flush=True)
        finally:
            block.conv = op
    assert test(model, tok, rows) == arms["baseline"]
    (ROOT / "format_probe.json").write_text(
        json.dumps({"model": [repo, rev], "rows": rows, "arms": arms}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
