"""Exploratory follow-up on fresh instances. Never uses these items for alignment."""

import json
import random
import re

import numpy as np
import pilot

rng = random.Random(20261126)
families = []
tasks = []


def add(family, prompt, gold):
    families.append(family)
    tasks.append((prompt, gold))


pairs = rng.sample([(i, j) for i in range(11, 45) for j in range(5, 23)], 24)
for a, b in pairs:
    add("sum", f"Give only the sum of {a} and {b}.", str(a + b))
for word in [
    "window",
    "blanket",
    "orbit",
    "candle",
    "sleeve",
    "basket",
    "glass",
    "towel",
    "dust",
    "milk",
    "dawn",
    "crown",
    "sphere",
    "frame",
    "pond",
    "panel",
    "spoke",
    "clasp",
    "coin",
    "wheel",
    "park",
    "bone",
    "scale",
    "bench",
]:
    add(
        "case",
        f"Convert {word} to all capitals. Give only the converted word.",
        word.upper(),
    )
for _ in range(24):
    code = "".join(rng.choices("ABCDEFabcdef2789", k=5))
    add("copy", f"Repeat this code exactly, with no extra text: {code}", code)

pilot.TASKS = tasks
# Reuse identical pilot arms and budgets, with outputs in a separate directory.
pilot.ROOT = pilot.ROOT / "holdout"
pilot.ROOT.mkdir(exist_ok=True)
pilot.main()
path = pilot.ROOT / "pilot.json"
report = json.loads(path.read_text())
scores = {}
for arm, result in report["arms"].items():
    groups = {}
    for family, row in zip(families, result["rows"], strict=True):
        groups.setdefault(family, []).append(int(row["correct"]))
        if family == "sum":
            integers = re.findall(r"(?<![\w.])-?\d+(?!\w)", row["answer"])
            groups.setdefault("sum_last_integer", []).append(
                int(bool(integers) and integers[-1] == row["expected"])
            )
    scores[arm] = groups
rng_np = np.random.default_rng(124)
summary = {}
for arm, groups in scores.items():
    summary[arm] = {}
    for family, values in groups.items():
        diff = np.array(scores["transplant"][family]) - values
        boot = diff[rng_np.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
        summary[arm][family] = {
            "correct": sum(values),
            "n": len(values),
            "child_minus_arm": float(diff.mean()),
            "paired_percentile95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "discordant": int(np.count_nonzero(diff)),
        }
(pilot.ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
