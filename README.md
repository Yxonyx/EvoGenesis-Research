# EvoGenesis

**Can one neural network acquire an operation from another and execute it independently?**

This repository contains experiments by [Yxonyx](https://github.com/Yxonyx) on a narrow part of that problem. Two models can agree on familiar operations and still disagree about how to translate a new one. We test when that ambiguity is detectable and what extra information resolves it.

**Current result · 012** — One paired input resolved an orientation ambiguity in independently trained, three-dimensional linear networks. Our earlier language-model graft did not demonstrate skill inheritance. This project makes no claim of general language-model transfer or scientific priority.

## Why one point helped

Imagine two coordinate systems that agree on how to turn around a vertical axis. They can still disagree about which way is forward. Transferring a turn around a horizontal axis exposes that disagreement.

We learned the reference operations independently in two networks. We used one shared input to match their internal coordinates, then transferred a new operation from the donor's weights. At evaluation the recipient ran alone. We scored each transfer on 256 new vectors. Success required relative output error below 1%.

| Transverse rotation | Previous cases | New pairs |
|---|---:|---:|
| Shared rotations alone | 0/20 | 0/40 |
| Shared rotations and one paired input | 20/20 | 40/40 |
| Deliberately mismatched input | 0/20 | 0/40 |

**One of the 40 new pairs needed a separate reference-training repair.** The unchanged parents therefore account for 39 new successes. A point on the rotation axis left the mapping underdetermined in every common-axis case. A second point, used only for a later diagnostic, exposed all deliberately mismatched pairings in these trials.

These are controlled linear systems. The rotational symmetry, shared input space and aligned reference labels are known by design. A rotation is a much simpler object than a language skill.

[Methods, errors and failed runs](docs/linear-transfer.md) · [Raw measurements](results/one_point.json) · [Implementation](experiments/one_point.py)

## Reproduce the current result

Python 3.12 and NumPy are sufficient. No GPU, model weights, API keys or training service are required.

```sh
git clone https://github.com/Yxonyx/EvoGenesis-Research.git
cd EvoGenesis-Research
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments/one_point.py
```

The last command regenerates the JSON file in results/. Small numerical differences can change optimizer convergence across machines.

## Experiment index

| Study | Question | Outcome |
|---|---|---|
| [012](docs/protocol-012.md) | Can one paired state resolve ambiguity? | Yes, in the tested common-axis system. |
| [011](docs/protocol-011.md) | Can the family of maps flag a transfer that a single map accepts? | Yes, with abstentions when training fails. [Restart protocol](docs/restart-protocol.md) |
| [010](docs/earlier-experiments.md#010--constructed-ambiguity) | Does the residual catch a constructed conflict? | Separated the two cases in 20 constructions at five noise levels. |
| [001–009 and pilot](docs/earlier-experiments.md) | Do grafts, activation offsets or evolutionary mixtures transfer skills? | Strong prompt sensitivity. No demonstrated cross-model inheritance. |

[Reproduction guide](docs/reproduce.md) · [Prior work and attribution](docs/references.md)

The next question is whether the same diagnostic predicts transfer in nonlinear networks when the useful coordinates and symmetries are unknown.
