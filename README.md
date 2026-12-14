# EvoGenesis

**Can one neural network acquire an operation from another and execute it independently?**

This repository contains experiments by [Yxonyx](https://github.com/Yxonyx) on a narrow part of that problem. Two models can agree on familiar operations and still disagree about how to translate a new one. We test when that ambiguity is detectable and what extra information resolves it.

## Five handoffs and one reversed rule · Experiment 023

Five learners each received a different binary digit rule. A sixth learned only from a shared vector of 200 scores. The proposed correction method reached **61.64%** overall accuracy. A running mean of independent predictions reached **73.11%**. Reversing the earliest rule also changed 25.42% of the mean method's predictions on unrelated pairs.

[Prior work](docs/lineage-review.md) · [Results and controls](docs/lineage.md) · [Protocol](docs/protocol-023.md) · [Data](results/lineage.json)

## Which recipient layers help? · Experiment 022

On four-way digit recognition, using both layers reached **88.42%**, compared with **89.11%** for the first layer and **80.65%** for the second. The first layer alone also led on parity. Reconstructing pixels from the first layer and running the donor encoder scored higher still. We are closing this line of concatenation tests.

[Paired comparisons and research decision](docs/layer-transfer.md) · [Protocol](docs/protocol-022.md) · [Data](results/layer_transfer.json)

## Deeper networks · Experiment 021

Reconstructing the image and running the donor encoder beat a direct feature bridge in both transfer directions. Across directions the bridge scored **78.60% on digit identity and 84.85% on parity**. Clipped pixel reconstruction scored 80.22% and 86.34%. The bridge missed its prespecified thresholds.

[Paired comparisons and explanation](docs/deep-transfer.md) · [Protocol](docs/protocol-021.md) · [Data](results/deep_transfer.json)

## Transfer after calibration · Experiment 020

We froze the alignment before the donor learned two new tasks on previously unseen digit classes. One bridge served both copied heads, averaging **93.33% digit recognition** and **94.80% parity accuracy**. It missed the required advantage over simpler controls. A pixel reconstruction check reproduced the bridge to numerical precision.

[Results and explanation](docs/future-heads.md) · [Frozen protocol](docs/protocol-020.md) · [Data](results/future_heads.json)

## Transfer between trained digit classifiers · Experiment 019

Two networks trained on disjoint sets of handwritten digits acquired a second five-way output head. Calibrating on the recipient’s own classes gave **93.71% mean accuracy** on the other task. The synthetic probes we set out to test scored 88.54% and missed the primary goal.

An independent check reproduced every prediction using only donor scores and recipient features. The original task stays intact through a separate task switch. This leaves open whether internal alignment can outperform score distillation.

[Methods, controls and algebra](docs/trained.md) · [Measurements](results/digit_transfer.json) · [Independent check](results/digit_audit.json)

## Transfer without contraction · Experiment 017

With one shared translation and three rotations, **78 of 80 fresh synthetic pairs** passed both transfer tasks using planned paths. Uniform random paths passed 39 of 80 at the same query count. Planning used known heights and step sizes. It required extra computation.

The first two primary comparisons missed their thresholds. The single-translation effect emerged in a secondary comparison and then passed a separate replication. A mathematical counterexample shows why even high transfer accuracy can leave the coordinate map ambiguous.

[Results and proof](docs/paths.md) · [Replication data](results/path_replication.json) · [Replication code](experiments/path_replication.py)

## Finding shared operations · Experiment 016

We hid the labels and shuffled eight operations per network. The matcher identified compatible rotations and contractions in all 40 clean pairs. **39/40 pairs** passed both transfer tasks, matching the count with labels supplied. The networks could use different contraction rates.

A harder test exposed an ambiguity. Reversing all rotations fooled the one-point matcher. A second paired state let the solver select among eight possible orientations on 40 fresh pairs.

| Condition | Correct orientation | Both tasks passed in all eight orientations |
|---|---:|---:|
| Clean | 320/320 cases | 39/40 pairs |
| Distorted | 307/320 cases | 28/40 pairs |

The 320 cases reuse 40 pairs. The solver knows the expected operation families and receives callable candidates. This is a controlled synthetic test. Language-model skill inheritance remains unproven.

[Methods and failure cases](docs/discovery.md) · [Sign recovery results](results/reorient.json) · [Matcher](experiments/discovery.py)

## Transfer from reference queries · Experiment 015

Can an alignment method work without seeing the encoder weights or formulas? In two synthetic families, we fitted coordinate maps from reference queries and one paired input. The recipient then ran the transferred operation without access to the donor or the reference functions.

| Reference condition | Interpolated shared point | Directly measured point |
|---|---:|---:|
| Clean | 33/40 | **39/40** |
| Linear distortion | 28/40 | **35/40** |
| Nonlinear distortion | 33/40 | **37/40** |

Each pair had to pass both operations. The 40 pairs use generated, invertible three-dimensional tanh and sine encodings. Measuring the same point directly added six calibration queries per model. The method still needs shared reference operations and a known fixed point. Language-model skill transfer remains unproven.

[Methods and failure analysis](docs/orbit.md) · [Paired results](results/point_check.json) · [Implementation](experiments/orbit.py)

## Reference noise · Experiment 014

On 40 fresh pairs, a correction extracted from the learned doubling operation recovered transfers that failed under repeated scaling. Each pass requires both the rotation and nonlinear shear to stay below 1% relative error on 256 test inputs.

| Noise on reference weights | Repeated scaling | Quadratic correction |
|---|---:|---:|
| None | 40/40 | 40/40 |
| 0.1% | 34/40 | 40/40 |
| 0.3% | 0/40 | **40/40** |
| 1% | 0/40 | 32/40 |

Both methods here assume three alignment directions. The correction also relies on the special shape of the synthetic networks. A single check point missed five failures at 1% noise.

[Methods and failure analysis](docs/robustness.md) · [Raw follow-up data](results/correction.json) · [Code](experiments/correction.py)

## Nonlinear transfer · Experiment 013

A single linear map failed to transfer two operations between networks with curved hidden coordinates. We then used learned halving and doubling operations to apply the map near a common origin, where the curvature is smaller.

| Method | Rotation | Nonlinear shear |
|---|---:|---:|
| Linear map alone | 0/40 | 0/40 |
| Four scaling steps per direction | 8/40 | 35/40 |
| Ten scaling steps per direction | **40/40** | **40/40** |
| Ten steps with a mismatched input | 0/40 | 0/40 |

A pass means less than 1% relative output error across 256 new inputs. Both columns use the same 40 pairs of independently fitted three-dimensional polynomial networks. The method needs a shared origin, one paired input, shared reference operations and extra computation. Our earlier language-model graft did not demonstrate skill inheritance.

[Methods and limitations](docs/nonlinear.md) · [Protocol](docs/protocol-013.md) · [Raw results](results/nonlinear.json) · [Code](experiments/nonlinear.py)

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

Use Python 3.12, NumPy and scikit-learn for the digit dataset. No GPU, model weights, API keys or training service are required.

```sh
git clone https://github.com/Yxonyx/EvoGenesis-Research.git
cd EvoGenesis-Research
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pip install scikit-learn==1.10.0
python experiments/lineage.py
```

The script regenerates results/lineage.json. Numerical details may vary across machines.

## Experiment index

| Study | Question | Outcome |
|---|---|---|
| [023](docs/lineage.md) | Does sending only corrections preserve early rules? | Independent averaging retained the first rule better, with side effects on other pairs. |
| [022](docs/layer-transfer.md) | Does concatenating both layers help? | It beat the second layer alone but trailed the first. |
| [021](docs/deep-transfer.md) | Does deeper alignment beat pixel reconstruction? | Both pixel variants scored higher in all four comparisons. |
| [020](docs/future-heads.md) | Can a frozen bridge carry later heads? | Yes on digits. Pixel reconstruction explains the bridge. |
| [019](docs/trained.md) | Does a learned alignment beat direct score regression? | Both gave identical classifications with ordinary recipient calibration. |
| [018](docs/trained.md#018--what-motivated-the-probe-comparison) | Can pilot states replace known heights? | 80/80 synthetic pairs passed with matched actions. |
| [017](docs/paths.md) | Can rigid motions replace contraction? | Planned paths passed both tasks on 78/80 fresh synthetic pairs. |
| [016](docs/discovery.md) | Can the solver identify unlabeled reference operations? | Yes within the supplied menus. Reversed rotations required another point. |
| [015](docs/orbit.md) | Can reference queries replace encoder inspection? | Yes, for the two synthetic families tested. |
| [014](docs/robustness.md) | Can the bridge tolerate imperfect references? | Replacing repeated scaling helped in the tested quadratic family. |
| [013](docs/nonlinear.md) | Does a local map work in curved coordinates? | Yes, with learned scale operations in these polynomial systems. |
| [012](docs/protocol-012.md) | Can one paired state resolve ambiguity? | Yes, in the tested common-axis system. |
| [011](docs/protocol-011.md) | Can the family of maps flag a transfer that a single map accepts? | Yes, with abstentions when training fails. [Restart protocol](docs/restart-protocol.md) |
| [010](docs/earlier-experiments.md#010--constructed-ambiguity) | Does the residual catch a constructed conflict? | Separated the two cases in 20 constructions at five noise levels. |
| [001–009 and pilot](docs/earlier-experiments.md) | Do grafts, activation offsets or evolutionary mixtures transfer skills? | Strong prompt sensitivity. No demonstrated cross-model inheritance. |

[Reproduction guide](docs/reproduce.md) · [Prior work and attribution](docs/references.md)

An open question is whether a fixed-size message can preserve early rules while limiting changes on unrelated inputs.
