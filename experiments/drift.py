"""015b: subtract the measured excess Jacobian of the contraction."""

import json

from orbit import ROOT, summarize, trial

if __name__ == "__main__":
    rows = [trial(seed, followup=True) for seed in range(260, 300)]
    stats = summarize(rows)
    print(stats)
    (ROOT / "results" / "drift.json").write_text(
        json.dumps({"summary": stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
