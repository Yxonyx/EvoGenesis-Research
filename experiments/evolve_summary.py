"""Audit the recorded search, using pairs as the unit of comparison."""

import json

from evolve import ROOT, fitness


def verify(data, record):
    for k, rows in data.items():
        raw = record["raw"][k]
        assert len(rows) == len(raw["answers"])
        correct = [
            i not in raw["unfinished"] and s.strip() == rows[i]["gold"]
            for i, s in enumerate(raw["answers"])
        ]
        assert sum(correct) == record["counts"][k] == raw["correct"]
        if k == "parity":
            for label in ("even", "odd"):
                assert (
                    sum(
                        ok
                        for ok, r in zip(correct, rows, strict=True)
                        if r["gold"] == label
                    )
                    == record["counts"][label]
                )


def audit(d):
    verify(d["dev"], d["dev_base"])
    verify(d["validation"], d["val_base"])
    assert (
        d["logs"]["cross"][:4] == d["logs"]["random"][:4] == d["logs"]["mutation"][:4]
    )
    summary = {}
    for m, logs in d["logs"].items():
        assert len(logs) == 16
        for record in logs:
            verify(d["dev"], record)
        ids = sorted(
            range(len(logs)),
            key=lambda i: fitness(logs[i], d["dev_base"]["counts"]),
            reverse=True,
        )[:2]
        assert list(map(int, d["checks"][m])) == ids
        for record in d["checks"][m].values():
            verify(d["validation"], record)
        assert (
            max(
                ids,
                key=lambda i: fitness(d["checks"][m][str(i)], d["val_base"]["counts"]),
            )
            == d["winners"][m]
        )
    for name, r in d["results"].items():
        verify(d["test"], r)
        c = r["counts"]

        def paired(record, i):
            return sum(
                i not in arm["unfinished"]
                and arm["answers"][i].strip() == d["test"][k][i]["gold"]
                for k, arm in record["raw"].items()
                if k[-1] in "+-*"
            )

        diff = [paired(r, i) - paired(d["results"]["base"], i) for i in range(24)]
        summary[name] = {
            "new": sum(c[k] for k in "+-*"),
            "original": sum(c["repeat" + k] for k in "+-*"),
            "controls": [c[k] for k in ["max", "even", "odd", "copy", "extract"]],
            "pairs_better_equal_worse": [
                sum(x > 0 for x in diff),
                diff.count(0),
                sum(x < 0 for x in diff),
            ],
            "unfinished": sum(len(v["unfinished"]) for v in r["raw"].values()),
        }
    return summary


if __name__ == "__main__":
    report = json.loads((ROOT / "evolve.json").read_text())
    summary = audit(report)
    print(summary)
    (ROOT / "evolve_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
