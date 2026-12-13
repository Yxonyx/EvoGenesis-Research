"""Post-hoc control for 020. Decode pixels before applying the donor encoder."""

import json

import numpy as np
from digit_transfer import ROOT, hidden, logits, ridge_map
from future_heads import prepare


def check(seed, x, y):
    parts, models, maps, _ = prepare(seed, x, y)
    test = parts[2][2]
    rows = []
    for i, bridge in enumerate(maps):
        cal = parts[1 - i][1]
        recipient = models[1 - i][0]
        decoder = ridge_map(hidden(x[cal], recipient), x[cal])
        z = hidden(x[test], recipient)
        reconstructed = logits(z, decoder)
        alternative = logits(reconstructed, models[i][0])
        direct = logits(z, bridge["pre"])
        rows.append(
            {
                "seed": seed,
                "donor_group": i,
                "max_abs_error": float(np.max(abs(alternative - direct))),
            }
        )
    return rows


if __name__ == "__main__":
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x = x / 16
    rows = [row for seed in range(740, 780) for row in check(seed, x, y)]
    print(max(r["max_abs_error"] for r in rows))
    (ROOT / "results" / "pixel_audit.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
