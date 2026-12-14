# Reproduction guide

Run commands from the repository root in an activated Python 3.12 environment. Each script writes to results/ and can overwrite the corresponding recorded output. Use a fresh clone for comparisons.

## Transfer studies · CPU

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments/ambiguity.py
python experiments/learned_transfer.py
python experiments/restarts.py
python experiments/one_point.py
python experiments/nonlinear.py
python experiments/robustness.py
python experiments/correction.py
python experiments/orbit.py
python experiments/drift.py
python experiments/point_check.py
python experiments/discovery.py
python experiments/orientation.py
python experiments/reorient.py
python experiments/paths.py
python experiments/path_sampling.py
python experiments/path_replication.py
python experiments/pilot_paths.py
```

The first study uses constructed matrices. Later experiments fit linear or polynomial layers locally. Experiment 015 uses generated nonlinear encoders. The scripts use deterministic seeds. BLAS and hardware can affect near-threshold behavior.

## Digit experiments

The extra package supplies the dataset. The classifiers and fitting code use NumPy.

```sh
python -m pip install scikit-learn==1.10.0
python experiments/digit_transfer.py
python experiments/digit_audit.py --export recipient.npz
```

To run the exported model with NumPy alone, supply a batch X of flattened 8×8 images scaled to [0,1]. Select low for digits 0–4 or high for 5–9.

```python
import numpy as np

def predict(X, task):
    with np.load("recipient.npz", allow_pickle=False) as m:
        h = np.maximum(X @ m["encoder"] + m["bias"], 0)
        scores = h @ m[task] + m[task + "_bias"]
        return scores.argmax(1) + {"low": 0, "high": 5}[task]
```

## Language-model studies · Apple Silicon

The original runs used an Apple M2 Max with 64 GiB and MLX. No third-party model weights are distributed. Review the [parent model terms](references.md) before downloading. The first step needs network access.

```sh
python -m pip install -r experiments/mlx/requirements.txt
PYTHONPATH=experiments python - <<'PY'
from pilot import PARENTS, snapshot_download
for name, revision in PARENTS:
    snapshot_download(name, revision=revision, allow_patterns=[
        '*.safetensors', '*.json', '*.jinja', 'merges.txt', 'vocab.json', 'README.md', 'LICENSE*'
    ])
PY
export HF_HUB_OFFLINE=1
python experiments/pilot.py
python experiments/holdout.py
python experiments/localize.py
python experiments/replicate.py
python experiments/analyze_localize.py
python experiments/format_probe.py
python experiments/channel_scan.py
python experiments/channel_test.py
python experiments/order_probe.py
python experiments/operations.py
python experiments/order_summary.py
python experiments/prefix_probe.py
python experiments/activation_probe.py
python experiments/space_probe.py
python experiments/transfer_check.py
python experiments/generalization.py
python experiments/generalization_summary.py
python experiments/evolve.py
python experiments/evolve_summary.py
python experiments/evolve_long.py
```

The summaries read earlier JSON files. The holdout name reflects the original pilot. After inspection those examples were treated as development evidence. Timing logs record local measurements with both models in one process. Do not interpret them as single-model memory requirements.

## Future heads · 020

Use the digit dependencies above. The second command independently fits a pixel decoder for each direction.

```sh
python experiments/future_heads.py --export future-heads.npz
python experiments/pixel_audit.py
```

The optional export uses seed 740 with a 3–5 recipient. The script reloads the file and checks all three outputs. To use the saved weights from the repository root, run Python with PYTHONPATH=experiments and supply X as a batch of flattened 8×8 grayscale images scaled to [0,1].

```python
import numpy as np
from future_heads import predict

with np.load("future-heads.npz", allow_pickle=False) as model:
    digits = 6 + predict(model, X, "identity").argmax(1)  # inputs 6–9
    parity = predict(model, X, "parity").argmax(1)  # even 0, odd 1
    original = 3 + predict(model, X, "old").argmax(1)  # inputs 3–5
```

## Deeper networks · 021

Using the same digit dependencies, run `python experiments/deep_transfer.py` from the repository root. This trains both encoders and future heads for all 40 splits and writes the paired records and summary to `results/deep_transfer.json`. It does not read earlier experiment results.

## Recipient layers · 022

Run `python experiments/layer_transfer.py` with the digit dependencies above. The script trains both networks on each of 40 splits, then writes per-direction summaries and paired records to `results/layer_transfer.json`.

## Sequential handoffs · 023

Run `python experiments/lineage.py` with the digit dependencies above. The script writes `results/lineage.json` with both-world summary statistics by handoff and by seed. The two score columns in the implementation are independent experimental worlds. Each chain sends only one column.
