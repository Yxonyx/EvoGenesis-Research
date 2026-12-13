# Can one bridge carry two heads trained after calibration?

**Yes, on these digits. The proposed method missed its comparative thresholds.** Across both directions it averaged 93.33% for four-way recognition and 94.80% for parity. A separate audit shows how a pixel decoder accounts for this result.

## What was hidden

Two networks trained independently on digits 0–2 and 3–5. We mapped the recipient's hidden features to the donor's values just before ReLU on 90 unlabeled images of the recipient's classes. Both directions were frozen before either new head existed. A test replaces every 6–9 image with missing values and verifies that the fitted maps stay identical.

Only then did the donor learn two nonlinear heads on 6–9, each with a 64-unit hidden layer. We copied the weights of both heads and ran them on the same frozen bridge. The recipient needed no new training images or target scores. The method still needs access to donor internal states at calibration and new head weights at transfer. A caller selects the task. Keeping the original path untouched preserved its logits in all 80 evaluations.

## Results

Columns identify the original donor task. Each cell averages 40 splits, with 120 held-out images per split. Both directions reuse the split. Identity and parity use the same images and related labels. These are repeated measurements on a small dataset.

| Method | Identity from 0–2 | Identity from 3–5 | Parity from 0–2 | Parity from 3–5 |
|---|---:|---:|---:|---:|
| Donor itself | 97.71% | 97.73% | 98.44% | 98.17% |
| Before ReLU, primary | 94.79% | 91.88% | 95.46% | 94.15% |
| After ReLU | 93.31% | 91.17% | 94.27% | 93.23% |
| Random recipient | 86.92% | 83.50% | 91.42% | 89.35% |
| Direct copy | 24.60% | 25.71% | 50.31% | 50.08% |
| Shuffled pairs | 26.06% | 29.25% | 52.52% | 52.50% |
| Later score regression | 91.46% | 89.73% | 91.46% | 88.58% |

All four primary means cleared 80%. Gains over postactivation alignment ranged from 0.71 to 1.48 percentage points, below the required two. Gains over random features on parity were 4.04 and 4.79 points, below five. The diagnostic score regression queried each new head after its primary predictions were recorded. It used a linear predictor and had different access and capacity.

## Post-hoc pixel reconstruction check

Let X be centered recipient activations, P centered input pixels, W the donor's first weight matrix and A = (XᵀX + λI)⁻¹Xᵀ. The preactivation bridge weights are A(PW). By associativity these equal (AP)W. The first factor AP decodes pixels with ridge regression. Restoring the means and donor bias gives the same affine intercept. Applying ReLU and either copied head therefore gives the same function in exact arithmetic.

Across all 80 evaluations, decoding pixels and applying the donor layer differed from the bridge by at most 4.43 × 10⁻¹³ before ReLU. The exported model stores the combined bridge. This rules out a need for a more complex explanation here. A stronger test would use deeper nonlinear donor features and directly compare against reconstruction followed by the frozen donor.

[Protocol](protocol-020.md) · [Code](../experiments/future_heads.py) · [Measurements](../results/future_heads.json) · [Audit](../experiments/pixel_audit.py) · [Audit data](../results/pixel_audit.json)
