# Five handoffs and one reversed rule

**The proposed correction failed.** A running mean of independent predictions beat it on 78 of 80 paired splits. The mean also changed predictions on a quarter of the other pairs when we reversed the first rule. Keeping a useful rule and limiting its effects elsewhere are separate goals.

## Why this test

The [previous experiment](layer-transfer.md) found little reason to combine more layers. We returned to the original question of whether a sequence of learners can keep earlier contributions while adding new ones. The [literature review](lineage-review.md) motivated a controlled intervention with a fixed message size.

Randomly pair the ten digits. Within each pair, assign one digit a positive sign and the other a negative sign. Each of five models sees labels for only its own pair. The sixth receives no labels. It has to predict one sign for each image, without a pair identifier. All models share 200 unlabeled images. A handoff carries 200 scalar scores in that common order. The score vector serves as external memory. We study a communication rule, with no transfer of weights.

Repeat the chain with only the first pair's labels reversed. For a held-out first-pair image, a perfect learner now has to reverse its decision. For all other images the right answer stays fixed. The same images, random encoders, splits and later labels are used in both worlds. A change alone is insufficient evidence of learning, so we count first-pair images classified correctly in **both** worlds.

## What traveled

Each model has its own frozen random ReLU features and learns a linear ridge readout. Let S be the incoming scores on the shared images. Decode S, then fit a correction to the errors on the new local labels. Let P be the decoded model's predictions on the shared images and C the correction on those images.

* **Refresh** passes P + C. Each generation rewrites the full message.
* **Delta** passes S + C. It skips rewriting the inherited part, but its correction still depends on a local decoding.
* **Mean** averages predictions from models trained independently on each pair. The running average needs only the current vector and stage number.
* **Last** keeps just the newest local predictions. It should lose all sensitivity to the first rule.

## Final model

| Message | Overall accuracy | First pair accuracy | First pair correct in both worlds | Other predictions changed |
|---|---:|---:|---:|---:|
| Refresh | 61.68% | 50.46% | 2.54% | 3.10% |
| Delta | 61.64% | 51.00% | 7.15% | 10.55% |
| Mean | 73.11% | 72.55% | 45.42% | 25.42% |
| Last | 59.08% | 50.00% | 0.00% | 0.00% |

### First pair accuracy after each handoff

| Message | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Refresh | 98.04% | 62.52% | 52.96% | 51.05% | 50.46% |
| Delta | 98.04% | 62.94% | 53.49% | 51.80% | 51.00% |
| Mean | 98.04% | 86.69% | 78.92% | 74.42% | 72.55% |
| Last | 98.04% | 50.00% | 50.00% | 50.00% | 50.00% |

Delta scored 95.03% on the final pair while the earliest three pairs each scored close to chance. Its overall gain over refresh was −0.04 percentage points and over mean was −11.47 points. It missed every substantive threshold in the [frozen protocol](protocol-023.md). Last showed zero final flips as expected. We are dropping this unit-step delta rule.

The first-pair accuracy averaged across both worlds equals 0.5 plus the fraction correct in both minus half the fraction of predictions that changed. The tests verify this identity and check that masking test images leaves messages unchanged. Running both worlds as separate vectors reproduces the batched update.

## Limits and decision

Each of 80 seeds reuses the digits dataset with new assignments and models. The two worlds are paired, and their test images overlap exactly. Each chain gets 40 local training images per digit and 30 separate test images per digit. The anchor set contains all digit classes. Models share the same architecture and learn only their output weights. Apparent retention may depend on the shared examples. This study establishes neither autonomous inheritance nor a benefit over storing and averaging independent predictions.

A useful successor would need to retain the first rule **and** reduce changes elsewhere under the same message budget. A comparison should include a tuned running mean and a simpler way to limit interference, such as weighting scores by similarity to local examples. The current data do not establish which mechanism caused the interference.

[Source](../experiments/lineage.py) · [Per-seed results](../results/lineage.json) · [Tests](../tests/test_lineage.py)
