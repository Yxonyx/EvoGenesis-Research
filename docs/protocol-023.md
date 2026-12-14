# 023 · Can an early rule survive five handoffs?

This is a test of a transmission protocol on a small classification task. It does not claim a new distillation algorithm. We will compare sending all fitted scores again with keeping the incoming scores and adding only the output change from local learning.

## Paired worlds

Use scikit-learn digits scaled to [0,1], seeds 860–939. For each digit reserve 30 test images and 20 shared unlabeled anchors. Sample 40 other images for training. Randomly order the ten digits into five pairs. The first member of each pair gets +1 and the other −1. A single binary readout must handle all ten digits without knowing the pair. Each of five successive models receives labels only for its own pair. A sixth model receives no labels. Use an independent 128-unit frozen random ReLU encoder for each model, standard normal weights on anchor-mean-centered pixels, no bias. Train only linear readouts.

Each message is one vector of 200 floating-point scores in common anchor order. No previous weights, local images or labels travel with it. Anchor images are shared infrastructure. For each seed run a second world with the first pair's labels reversed, holding everything else fixed. The sixth model sees the same test images in both worlds. Average accuracies over worlds per seed. Report the first pair's correct response in both worlds on the same image, and prediction changes on later pairs.

## Fixed methods

Use ridge through the origin with penalty 0.01 times the mean diagonal of the feature Gram matrix for each fit. Let S be incoming anchor scores, initially zero. Fit an inherited readout on S, then fit a correction on local labels minus inherited local predictions. Use a unit step.

* Refresh sends the updated model's predictions on anchors.
* Delta sends S plus the correction's predictions on anchors. This keeps previous fitting errors out of the message update.
* Independent mean sends a running average of predictions from local-only ridge fits. This is a strong, equally sized alternative.
* Last sends only the most recent local-only predictions. After the first update its message should be independent of the first rule.

Decode each message with the next encoder for diagnostic accuracy on all pairs seen so far. The sixth model fits once to the last message. No test feedback. Report all seeds and paired differences. Require delta to reach 80% overall, 70% on the first pair, 50% correct in both worlds on that pair and at most 10% flips elsewhere. Require at least two percentage points overall over both refresh and independent mean. Require zero final flips for last. Failure closes this candidate as a proposed improvement. Reused images limit generalization. A fixed score vector is explicit external memory throughout the chain.
