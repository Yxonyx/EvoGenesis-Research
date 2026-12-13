"""Rank channel deletions by first-token preference on development prompts."""

import json

from format_probe import tasks
from pilot import PARENTS, ROOT, load, mx, nn, snapshot_download


class Gate(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op
        self.width = op.weight.shape[1]
        self.keep = mx.ones(self.width)

    def __call__(self, x):
        return self.op(x * self.keep.astype(x.dtype))


def donor():
    repo, rev = PARENTS[1]
    return load(
        snapshot_download(
            repo,
            revision=rev,
            local_files_only=True,
            allow_patterns=["model.safetensors", "*.json", "*.jinja"],
        )
    )


def scan(model, tok):
    rows = tasks()[::4][:4]

    def single(s):
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1
        return ids[0]

    x = mx.array(
        [
            list(
                tok.apply_chat_template(
                    [{"role": "user", "content": r[1]}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            for r in rows
        ]
    )
    a = mx.array([single(r[3].split("+")[0]) for r in rows])
    total = mx.array([single(r[2]) for r in rows])
    conv = model.layers[7].conv
    orig = conv.out_proj
    gate = Gate(orig)

    def margins(n):
        h = model.model(mx.tile(x, (n, 1)))[:, -1:, :]
        logits = model.model.embed_tokens.as_linear(h)[:, 0, :].astype(mx.float32)
        idx = mx.arange(logits.shape[0])
        return (
            logits[idx, mx.tile(a, (n,))] - logits[idx, mx.tile(total, (n,))]
        ).reshape(n, -1)

    baseline = margins(1)
    mx.eval(baseline)
    shifts = []
    try:
        conv.out_proj = gate
        assert margins(1).tolist() == baseline.tolist()
        for start in range(0, gate.width, 16):
            indices = mx.arange(start, start + 16)
            masks = mx.arange(gate.width)[None, :] != indices[:, None]
            gate.keep = mx.repeat(masks, len(rows), axis=0)[:, None, :]
            shifts.extend((margins(16) - baseline).tolist())
    finally:
        conv.out_proj = orig
    rank = sorted(range(gate.width), key=lambda i: -sum(shifts[i]))
    print([(i, sum(shifts[i]) / len(rows)) for i in rank[:10]])
    return {
        "parent": PARENTS[1],
        "rows": rows,
        "baseline": baseline.tolist()[0],
        "shifts": shifts,
        "rank": rank,
    }


if __name__ == "__main__":
    (ROOT / "channel_scan.json").write_text(json.dumps(scan(*donor())) + "\n")
