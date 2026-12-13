"""Follow-up to 011 using new seeds and a reference-only restart rule."""

import json

from learned_transfer import ROOT, summarize, trial

if __name__ == "__main__":
    rows = [
        trial(seed, axes, attempts=5)
        for axes in ([2, 2, 2], [2, 1, 0])
        for seed in range(20, 40)
    ]
    summary = summarize(rows)
    print(summary)
    (ROOT / "results" / "restarts.json").write_text(
        json.dumps({"summary": summary, "runs": rows}, indent=2) + "\n"
    )
