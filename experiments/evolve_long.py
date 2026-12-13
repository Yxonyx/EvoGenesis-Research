"""Post-hoc sensitivity check. Reuse all frozen finalists, never reselect."""

import json

from evolve import ROOT, Bench, Tap, donor, offsets, vector


def check(model, tok, tap, d):
    parents = offsets(model, tok, {10: tap})
    final = Bench(model, tok, tap, 2)
    assert final.data == d["test"]
    vectors = {"base": None, "equation": parents["true"], "text": parents["text"]}
    vectors.update(
        {m: vector(d["logs"][m][i]["genes"], parents) for m, i in d["winners"].items()}
    )
    results = {}
    for name, v in vectors.items():
        trial = final.test(v, limit=20)
        counts = {}
        for prefix in ["", "repeat"]:
            exact = equations = unfinished = 0
            for op in "+-*":
                k = prefix + op
                raw = trial["raw"][k]
                prev = d["results"][name]["raw"][k]
                exact += raw["correct"]
                unfinished += len(raw["unfinished"])
                for i, (r, s) in enumerate(
                    zip(d["test"][k], raw["answers"], strict=True)
                ):
                    if i not in prev["unfinished"]:
                        assert prev["answers"][i] == s
                    expr = "".join(r["prompt"].split(".")[0].split()[1:])
                    equations += int(
                        i not in raw["unfinished"]
                        and "".join(s.split()) == expr + "=" + r["gold"]
                    )
            counts[prefix or "new"] = [exact, equations, unfinished]
        print(name, counts, flush=True)
        results[name] = {"scores": counts, "trial": trial}
    return results


if __name__ == "__main__":
    model, tok = donor()
    tap = Tap(model.layers[10])
    try:
        model.layers[10] = tap
        results = check(model, tok, tap, json.loads((ROOT / "evolve.json").read_text()))
    finally:
        model.layers[10] = tap.block
    (ROOT / "evolve_long.json").write_text(json.dumps(results, indent=2) + "\n")
