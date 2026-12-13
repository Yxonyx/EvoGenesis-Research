"""Both-order matches require the same pair to pass in both directions."""

import json
import re

from pilot import ROOT


def summarize(report):
    data = report["data"]
    summary = {}
    for key, rows in data.items():
        group, order = key.rsplit("/", 1)
        if order != "small":
            continue
        other = group + "/large"
        assert all(
            (a, b) == (d, c)
            for (a, b, _, _), (c, d, _, _) in zip(rows, data[other], strict=True)
        )
        summary[group] = {}
        for name, arm in report["arms"].items():
            s, l = arm[key], arm[other]
            both = sum(x * y for x, y in zip(s["first"], l["first"], strict=True))
            valid = 0
            equations = 0
            for key2 in (key, other):
                for (a, b, _, g), (answer, eos) in zip(
                    data[key2], arm[key2]["answers"], strict=True
                ):
                    op = group.split("/")[0]
                    equation = (
                        eos
                        and op in ["+", "-", "*"]
                        and re.sub(r"\s+", "", answer) == f"{a}{op}{b}={g}"
                    )
                    equations += int(equation)
                    valid += int(equation or (eos and answer.strip() == str(g)))
            summary[group][name] = {
                "equations": equations,
                "value_or_equation": valid,
                "first_both": both,
                "first_total": s["counts"][0] + l["counts"][0],
                "correct_total": s["counts"][2] + l["counts"][2],
            }
    return summary


if __name__ == "__main__":
    report = json.loads((ROOT / "operations.json").read_text())
    summary = summarize(report)
    for k, v in summary.items():
        print(k, *[list(stats.values()) for stats in v.values()])
    (ROOT / "order_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
