# Does a deeper bridge beat pixel reconstruction?

**No in this test.** Both pixel decoders achieved higher mean accuracy on both tasks in each direction. The feature bridge and the raw pixel decoder disagreed on 5.31% to 8.88% of predictions across the four comparisons. This separates their behavior, even though the feature bridge did worse on average.

## Frozen comparison

We trained two networks with two 64-unit ReLU layers on digits 0–2 and 3–5 respectively. Each bridge took the recipient's second hidden state as input. We fitted all bridges on the same 90 images per direction from the recipient's classes. The donor then learned new nonlinear heads for digit identity and parity on 6–9. The recipient ran those copied heads using the frozen bridge.

The primary ridge map predicts the donor's second-layer values before ReLU. The pixel map predicts 64 grayscale values and runs the donor encoder on them. We evaluated both raw and clipped reconstructions. Clipping restricts each estimated pixel to [0,1]. Each column averages 40 splits with 120 held-out digits per split. Column labels indicate which digits the donor initially learned. The images recur across splits and the two tasks share examples.

| Method | Identity from 0–2 | Identity from 3–5 | Parity from 0–2 | Parity from 3–5 |
|---|---:|---:|---:|---:|
| Donor | 96.54% | 96.04% | 97.10% | 97.21% |
| Feature bridge | 81.10% | 76.10% | 86.63% | 83.08% |
| Raw pixels | 82.00% | 78.21% | 87.90% | 84.31% |
| Clipped pixels | 82.13% | 78.31% | 87.85% | 84.83% |
| Initial random recipient | 70.60% | 63.08% | 80.50% | 76.77% |
| Direct copy | 25.25% | 24.50% | 49.08% | 48.83% |
| Shuffled pairs | 25.90% | 26.25% | 49.15% | 51.21% |

The feature bridge beat the random recipient by over five percentage points in each comparison. Original logits stayed identical in all 80 evaluations because the old route remained frozen and separately selected. Identity in the second direction missed the 80% floor. The required two-point advantage over both pixel variants failed in every comparison.

Against raw reconstruction, the bridge won 12 splits, tied 4 and lost 24 on identity from 0–2. In the opposite direction it won 11, tied 3 and lost 26. Raw pixel root mean square errors averaged 0.209 and 0.227 respectively. See the paired records for all controls.

## Where the algebra changes

In [020](future-heads.md), the donor target was affine in raw pixels. Here let F be the centered first ReLU features and W the donor's second weight matrix. For the centered ridge operator A, the primary weights are A(FW) = (AF)W. Decoding the first hidden features and applying the second layer therefore reproduces the primary path once the means and bias are restored. The largest observed absolute feature difference after ReLU was below 6.5 × 10⁻¹³.

The first ReLU prevents that same algebra from collapsing the full raw pixel route in general. Accuracy still favored pixel reconstruction. That route uses the donor encoder at inference, while the feature bridge uses one affine layer and ReLU before the new heads. This experiment measured accuracy, with no speed or memory benchmark. It leaves open whether the recipient's second layer discarded useful information. Comparing its first and second layers on identical splits would test that possibility.

[Protocol](protocol-021.md) · [Code](../experiments/deep_transfer.py) · [Results and paired comparisons](../results/deep_transfer.json) · [Reproduction](reproduce.md)
