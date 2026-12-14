# Does adding the second layer help?

**The first layer alone gave the best mean feature transfer in both directions on both tasks.** Combining layers improved over the second layer alone by 7.77 percentage points for identity and 4.51 for parity. It fell short of the first layer by 0.70 and 0.90 points respectively.

## Paired results

We averaged 40 new splits in each direction using the same two-layer architecture as [021](deep-transfer.md). Each direction used 90 recipient calibration images and 120 held-out target images. The 80 direction-specific evaluations reuse data. The two tasks share images and related labels.

| Recipient features | Route | Identity | Parity |
|---|---|---:|---:|
| First | Feature alignment | 89.11% | 91.88% |
| Second | Feature alignment | 80.65% | 86.47% |
| Both | Feature alignment | 88.42% | 90.98% |
| First | Raw pixels | 90.52% | 92.44% |
| Second | Raw pixels | 81.70% | 87.07% |
| Both | Raw pixels | 90.15% | 92.20% |
| First | Clipped pixels | 90.63% | 92.68% |
| Second | Clipped pixels | 82.13% | 87.17% |
| Both | Clipped pixels | 89.97% | 92.43% |
| Both, random initialization | Feature alignment | 71.45% | 81.04% |
| Both, shuffled pairs | Feature alignment | 23.41% | 50.31% |
| Original donor | Native encoder | 96.50% | 97.38% |

The joint feature bridge cleared the accuracy and random-feature thresholds. It failed to beat either joint pixel route or the first-layer bridge by the required two points. The existing outputs stayed identical in all 80 evaluations because the old route remained frozen and separately selected.

| Joint feature bridge compared with first alone | Wins | Ties | Losses |
|---|---:|---:|---:|
| Identity, donor trained on 0–2 | 14 | 6 | 20 |
| Identity, donor trained on 3–5 | 12 | 4 | 24 |
| Parity, donor trained on 0–2 | 12 | 7 | 21 |
| Parity, donor trained on 3–5 | 13 | 4 | 23 |

## What the comparison measures

We scaled each layer by its centered root mean square on calibration images. The same ridge rule predicted either donor second-layer preactivations or input pixels. The feature route applies ReLU and the copied heads. The pixel routes run the donor encoder on the estimated image, optionally clipping each value to [0,1]. All maps were fixed before training the two future heads on digits 6–9.

Layer two is a deterministic function of layer one. Adding it can still help a linear readout by supplying nonlinear features. Here the joint fit had 128 columns for only 90 calibration images. The result depends on the sample size, scaling and regularization. It cannot establish irreversible information loss or rule out other ways of combining layers.

## Research decision

Stop expanding this concatenation experiment. Earlier work already studied [layer specialization and transferability](https://arxiv.org/abs/1411.1792) in a different setting. The practical benchmark for any successor here is a first-layer pixel decoder plus the donor encoder. A future study should compare accuracy at a fixed inference budget, since the current pixel route runs extra donor layers. No latency or memory advantage was tested.

[Protocol](protocol-022.md) · [Code](../experiments/layer_transfer.py) · [All paired measurements](../results/layer_transfer.json) · [Reproduction](reproduce.md)
