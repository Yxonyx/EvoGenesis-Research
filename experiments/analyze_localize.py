"""Count paired transitions, preserving the four repeated prompt families."""

import json

from localize import ROOT, score


def analyze(report):
    rows = report["rows"]
    arms = report["arms"]
    baseline = arms["donor"]["answers"]
    summary = {}
    for name, arm in arms.items():
        answers = arm["answers"]
        assert score(rows, answers) == arm["stats"]
        families = {}
        for family in sorted({r[0] for r in rows} - {"copy"}):
            indices = [i for i, row in enumerate(rows) if row[0] == family]
            counts = score([rows[i] for i in indices], [answers[i] for i in indices])
            loss = gain = 0
            for i in indices:
                before, after = [
                    score([rows[i]], [item]) for item in (baseline[i], answers[i])
                ]
                if (
                    baseline[i][1]
                    and answers[i][1]
                    and before["last"]
                    and after["last"]
                ):
                    loss += int(before["exact"] > after["exact"])
                    gain += int(before["exact"] < after["exact"])
            families[family] = {**counts, "lost_format": loss, "gained_format": gain}
        summary[name] = families
        print(
            name,
            *(
                f"{k}=" + ",".join(str(v[k]) for v in families.values())
                for k in ("exact", "last", "lost_format", "gained_format")
            ),
        )
    return summary


if __name__ == "__main__":
    for stem in ("localize", "replicate"):
        print(stem)
        result = analyze(json.loads((ROOT / f"{stem}.json").read_text()))
        (ROOT / f"{stem}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
