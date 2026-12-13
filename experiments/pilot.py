"""Offline, bounded, full-prefix MLX pilot. Run with the two pinned snapshots cached."""

import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.lfm2.layers import ShortConv

ROOT = Path(__file__).resolve().parents[1] / "results"
PARENTS = [
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
    ("LiquidAI/LFM2.5-350M", "9921cd4d82c0e3986887aa4b376f9446729ef8a3"),
]
CAL = [
    "The librarian ordered a new shelf for the reading room.",
    "A storm delayed the ferry until the following morning.",
    "When the bell rings, place the empty cups on the tray.",
    "Several hikers followed the narrow trail into the valley.",
    "A gardener carried water from the well to the orchard.",
    "Fold the paper twice and mark the center with a pencil.",
    "A copper wire links the battery to the small lamp.",
    "In the afternoon the wind changed direction over the lake.",
]
PROSE = [
    "An empty train rolled slowly past the station before dawn.",
    "The cook sliced the onions and added them to the soup.",
    "After the concert, the musicians packed their instruments.",
    "The photographer waited for the clouds to clear.",
]
TASKS = [
    ("What is 14 plus 9? Reply with just the number.", "23"),
    ("What is 6 times 7? Reply with just the number.", "42"),
    ("Write the word river in uppercase. Output only the word.", "RIVER"),
    ("Copy exactly this string and nothing else: K7mQ", "K7mQ"),
    (
        "Mira put a pear in a blue box. What color was the box? Answer with one lowercase word.",
        "blue",
    ),
    (
        "A ticket says the train leaves at noon. When does it leave? Answer with one lowercase word.",
        "noon",
    ),
]


class Mixer(nn.Module):
    def __init__(self, conv=None):
        super().__init__()
        self.conv = conv
        self.gain = mx.ones(960)

    def features(self, x):
        padded = mx.pad(x, [(0, 0), (0, 0), (0, 64)])
        return self.conv(padded)[..., :960]

    def __call__(self, x, mask=None, cache=None):
        assert cache is None  # all arms use identical full-prefix decoding
        if self.conv is None:
            return mx.zeros_like(x)
        return (self.features(x) * self.gain).astype(x.dtype)


def calibrate(host, tokenizer, mixer, target):
    from mlx_lm.layers.attention import create_attention_mask

    cross = mx.zeros(960)
    square = mx.zeros(960)
    tokens = 0
    for line in CAL:
        ids = tokenizer.encode(line, add_special_tokens=False)
        tokens += len(ids)
        x = host.model.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(x, None)
        for block in host.layers[:16]:
            x = block(x, mask)
        x = host.layers[16].input_layernorm(x)
        f = mixer.features(x).astype(mx.float32)
        y = target(x, mask, None).astype(mx.float32)
        cross += (f * y).sum(axis=(0, 1))
        square += (f * f).sum(axis=(0, 1))
    mixer.gain = cross / (square + 0.01 * square.mean() + 1e-12)
    mx.eval(mixer.gain)
    return tokens


def evaluate(model, tok):
    start = time.perf_counter()
    nll = 0
    nbytes = 0
    rows = []
    for sentence in PROSE:
        ids = tok.encode(sentence, add_special_tokens=False)
        # Conditional on each model's BOS, score every text byte.
        inp = mx.array([[tok.bos_token_id] + ids[:-1]])
        loss = nn.losses.cross_entropy(model(inp).astype(mx.float32), mx.array([ids]))
        nll += loss.sum().item()
        nbytes += len(sentence.encode())
    for prompt, gold in TASKS:
        ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        outputs = []
        times = []
        for _ in range(20):
            step = time.perf_counter()
            token = model(mx.array([ids + outputs]))[0, -1].argmax().item()
            times.append(time.perf_counter() - step)
            if token in tok.eos_token_ids:
                break
            outputs.append(token)
        answer = tok.decode(outputs)
        rows.append(
            {
                "prompt": prompt,
                "expected": gold,
                "answer": answer,
                "correct": answer.strip() == gold,
                "steps": len(times),
                "first_s": times[0],
                "subsequent_s": sum(times[1:]),
            }
        )
    return {
        "bpb": nll / (math.log(2) * nbytes),
        "bytes": nbytes,
        "rows": rows,
        "correct": sum(r["correct"] for r in rows),
        "elapsed_s": time.perf_counter() - start,
        "params": sum(a.size for _, a in tree_flatten(model.parameters())),
    }


def main():
    start = time.perf_counter()
    mx.random.seed(41)
    loaded = [
        load(
            snapshot_download(
                repo,
                revision=rev,
                local_files_only=True,
                allow_patterns=[
                    "*.safetensors",
                    "*.json",
                    "*.jinja",
                    "README.md",
                    "LICENSE*",
                ],
            )
        )
        for repo, rev in PARENTS
    ]
    (host, ht), (donor, dt) = loaded
    block = host.layers[16]
    target = block.self_attn
    conv = donor.layers[7].conv
    report = {
        "parents": PARENTS,
        "macos": platform.mac_ver()[0],
        "versions": {
            pkg: version(pkg)
            for pkg in ["numpy", "mlx", "mlx-lm", "huggingface-hub", "transformers"]
        },
        "arms": {},
        "fit": {},
    }
    for name, model, tok in [
        ("host", host, ht),
        ("donor", donor, dt),
        ("skip", host, ht),
        ("transplant", host, ht),
        ("shuffled-41", host, ht),
        ("shuffled-42", host, ht),
        ("shuffled-43", host, ht),
    ]:
        if name == "skip":
            block.self_attn = Mixer()
        elif name == "transplant" or name.startswith("shuffled"):
            clock = time.perf_counter()
            op = conv
            if name.startswith("shuffled"):
                rng = np.random.default_rng(int(name.split("-")[1]))
                op = ShortConv(donor.args, 7)
                weights = [
                    (
                        k,
                        w.flatten()[
                            mx.array(rng.permutation(w.size).astype("int32"))
                        ].reshape(w.shape),
                    )
                    for k, w in tree_flatten(conv.parameters())
                ]
                op.load_weights(weights)
            mixer = Mixer(op)
            tokens = calibrate(host, ht, mixer, target)
            report["fit"][name] = {
                "tokens": tokens,
                "seconds": time.perf_counter() - clock,
            }
            block.self_attn = mixer
        result = evaluate(model, tok)
        report["arms"][name] = result
        print(name, result["bpb"], result["correct"], flush=True)
    report.update(
        total_s=time.perf_counter() - start, mlx_peak_bytes=mx.get_peak_memory()
    )
    (ROOT / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
