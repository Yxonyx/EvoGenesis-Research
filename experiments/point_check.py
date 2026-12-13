"""015c: query the shared point instead of interpolating its coordinates."""

import json

import numpy as np
from orbit import ROOT, RULES, passed, summarize, trial


def paired(rows):
    report = {}
    for condition in rows[0]["diagnostics"]:

        def success(arm):
            return all(arm[k] is not None and passed(arm[k]["truth"]) for k in RULES)

        changes = [
            int(success(r[condition]["trajectory"]))
            - int(success(r[condition]["fitted"]))
            for r in rows
        ]
        metrics = {
            k: {
                field: float(
                    np.median(
                        [
                            r["diagnostics"][condition][k][field]
                            for r in rows
                            if r["diagnostics"][condition][k][field] is not None
                        ]
                    )
                )
                for field in ("source", "destination", "map")
            }
            for k in ("fitted", "trajectory")
        }
        report[condition] = {
            "wins": changes.count(1),
            "losses": changes.count(-1),
            "ties": changes.count(0),
            "median_relative_error": metrics,
        }
    return report


if __name__ == "__main__":
    rows = [trial(seed, compare_point=True) for seed in range(300, 340)]
    report = {"summary": summarize(rows), "paired": paired(rows), "runs": rows}
    (ROOT / "results" / "point_check.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["summary"], report["paired"])
