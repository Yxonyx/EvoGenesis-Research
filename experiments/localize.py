"""Exploratory mixer ablation. No training, no use of locked test data."""

import json
import random
import re
import time
from collections import defaultdict

from pilot import PARENTS, ROOT, load, mx, nn, snapshot_download

TEMPLATES = [
    "Give only the sum of {a} and {b}.",
    "What is {a} + {b}? Reply with just the number.",
    "Add {a} to {b}. Output a single integer.",
    "Return the result without explanation: {a} plus {b}.",
]


def tasks():
    rng = random.Random(1312)
    pairs = rng.sample([(a, b) for a in range(45, 70) for b in range(11, 30)], 12)
    rows = [
        (str(i), t.format(a=a, b=b), str(a + b))
        for i, t in enumerate(TEMPLATES)
        for a, b in pairs
    ]
    for a, b in pairs:
        rows.append(
            (
                "copy",
                f"Copy exactly this string and nothing else: K{a}m{b}",
                f"K{a}m{b}",
            )
        )
    return rows


class Zero(nn.Module):
    def __call__(self, x, mask=None, cache=None):
        assert cache is None
        return mx.zeros_like(x)


def evaluate(model, tok, rows):
    prompts = []
    for _, prompt, _ in rows:
        ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        prompts.append(ids)
    return evaluate_ids(model, tok, prompts)


def evaluate_ids(model, tok, prompts):
    groups = defaultdict(list)
    for i, ids in enumerate(prompts):
        groups[len(ids)].append((i, ids))
    answers = [None] * len(prompts)
    for group in groups.values():
        outputs = [[] for _ in group]
        done = set()
        x = mx.array([ids for _, ids in group])
        for _ in range(20):
            y = model(x)[:, -1, :].argmax(axis=-1)
            for k, token in enumerate(y.tolist()):
                if token in tok.eos_token_ids:
                    done.add(k)
                elif k not in done:
                    outputs[k].append(token)
            if len(done) == len(group):
                break
            x = mx.concatenate([x, y[:, None]], axis=1)
        for k, (i, _) in enumerate(group):
            answers[i] = [tok.decode(outputs[k]), k in done]
    return answers


def score(rows, answers):
    counts = {"exact": 0, "number_only": 0, "last": 0, "copy": 0, "truncated": 0}
    for (family, _, gold), (answer, eos) in zip(rows, answers, strict=True):
        counts["truncated"] += int(not eos)
        if family == "copy":
            counts["copy"] += int(eos and answer.strip() == gold)
            continue
        nums = re.findall(r"(?<![\w.])-?\d+(?!\w)", answer)
        counts["last"] += int(bool(nums) and nums[-1] == gold)
        counts["exact"] += int(eos and answer.strip() == gold)
        counts["number_only"] += int(
            eos and re.fullmatch(r"[0-9]+", answer.strip()) is not None
        )
    return counts


def run(rows, stem, layers=None):
    start = time.monotonic()
    arms = {}

    def test(name):
        answers = evaluate(model, tok, rows)
        stats = score(rows, answers)
        arms[name] = {"stats": stats, "answers": answers}
        print(name, stats, flush=True)

    for label, (repo, rev) in zip(["host", "donor"], PARENTS, strict=True):
        model, tok = load(
            snapshot_download(
                repo,
                revision=rev,
                local_files_only=True,
                allow_patterns=[
                    "model.safetensors",
                    "*.json",
                    "*.jinja",
                    "merges.txt",
                    "vocab.json",
                ],
            )
        )
        test(label)
    for i, block in enumerate(model.layers):
        if layers is not None and i not in layers:
            continue
        name = "self_attn" if block.is_attention_layer else "conv"
        original = getattr(block, name)
        try:
            setattr(block, name, Zero())
            test(f"{i}-{name}")
        finally:
            setattr(block, name, original)
    test("restored")
    assert arms["restored"] == arms["donor"]
    report = {
        "parents": PARENTS,
        "rows": rows,
        "arms": arms,
        "seconds": time.monotonic() - start,
    }
    (ROOT / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["seconds"])


if __name__ == "__main__":
    run(tasks(), "localize")
