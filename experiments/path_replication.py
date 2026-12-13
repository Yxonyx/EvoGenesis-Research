"""017c. Repeat the one-step comparison on fresh pairs."""

import json

from path_sampling import ROOT, SETS, report, trial

ONE = {"one": SETS["one"]}

if __name__ == "__main__":
    rows = [trial(seed, split=580, sets=ONE) for seed in range(540, 620)]
    stats = report(rows, ONE)
    print(stats)
    (ROOT / "results" / "path_replication.json").write_text(
        json.dumps({**stats, "runs": rows}, indent=2, allow_nan=False) + "\n"
    )
