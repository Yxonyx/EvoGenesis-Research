# 020 · Freeze the bridge before the target heads exist

Use scikit-learn digits, seeds 740–779. Within each digit reserve 30 test and 30 calibration images, as in 019. Train two 64-unit ReLU networks from scratch on 0–2 and 3–5 respectively. Use the 019 optimizer and three output classes. Neither encoder trains on digits 6–9. Freeze both. In each direction calibrate on the 90 recipient calibration images only. Freeze all bridges in both directions before training either network's new heads.

The primary bridge maps recipient ReLU features to donor preactivations by the centered ridge rule from 019, then applies ReLU. Compare the same fit to donor postactivation features, shuffled preactivation pairs, direct copying and the primary bridge with the recipient's initial random features. Use the same frozen bridge for both new tasks.

Train separate donor heads with one hidden ReLU layer of width 64 using the same optimizer on frozen donor features from the 6–9 training split. Predict four-way identity and binary parity. Copy both heads without tuning. Evaluate on 120 held-out digits per direction. Verify exact preservation of old logits with an explicit task switch. As a diagnostic after primary evaluation only, fit a linear ridge predictor to donor target logits on the same 90 calibration images. This comparator gets extra access. Never use it to construct or select bridges.

Require mean primary accuracy at least 80% per task and direction, at least five percentage points over the random recipient and two over postactivation alignment on each, with unchanged old logits. Report all runs, including donor failures. The 40 splits reuse data and the two labels are related. This tests future head reuse on a small dataset, without a novelty claim.
