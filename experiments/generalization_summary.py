"""Recompute exact matches and report equation-completion separately."""

import json

from pilot import ROOT


def summarize(data):
    summary = {}
    for group in [
        "original",
        "answer",
        "digits",
        "concise",
        "new",
        "max",
        "parity",
        "copy",
        "extract",
    ]:
        scores = {}
        for name, run in data.items():
            family = name.split("/")[0]
            if not (
                family == group
                or (group == "new" and family in ["answer", "digits", "concise"])
            ):
                continue
            for key, arm in run["arms"].items():
                stats = scores.setdefault(
                    key, {"exact": 0, "equations": 0, "unfinished": 0, "n": 0}
                )
                hits = 0
                for i, (r, s) in enumerate(
                    zip(run["rows"], arm["answers"], strict=True)
                ):
                    stats["n"] += 1
                    if i in arm["unfinished"]:
                        stats["unfinished"] += 1
                        continue
                    hits += int(s.strip() == r["gold"])
                    if "expr" in r:
                        stats["equations"] += int(
                            "".join(s.split()) == r["expr"] + "=" + r["gold"]
                        )
                assert hits == arm["correct"]
                stats["exact"] += hits
        summary[group] = scores
        print(
            group,
            [
                (scores[k]["exact"], scores[k]["equations"], scores[k]["unfinished"])
                for k in ["base", "true", "text"]
            ],
            *[
                max(scores[f"{k}_{i}"]["exact"] for i in range(5))
                for k in ["true", "text"]
            ],
        )
    return summary


if __name__ == "__main__":
    result = summarize(
        json.loads((ROOT / "generalization.json").read_text())["results"]
    )
    (ROOT / "generalization_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
