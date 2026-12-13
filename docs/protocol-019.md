# 019 · Transfer between trained digit classifiers

Use scikit-learn digits scaled by 16. For each of seeds 700–739 stratify by digit, reserving 30 test and 30 calibration images per digit. Train separate 64-unit ReLU networks from independent initializations on remaining images. One learns digits 0–4, the other 5–9. Reverse donor and recipient roles on each split. Use Adam, batches of 64, learning rate 0.003, 60 epochs and no model selection.

Freeze both. Fit an affine ridge map from recipient to donor hidden activations on 150 unlabeled recipient calibration images or on 150 synthetic probes. The probes are 75 pairs of opposite random sign displacements of size 0.25 per pixel around the recipient calibration mean, clipped to [0,1]. This adapts the idea of exploring both directions. It does not run the 018 planner. Use centered least squares with penalty 0.001 times average feature sum of squares. Fold the map into the copied head. A supplied task switch selects the original or added head.

Controls include direct copying, shuffled real pairs, the untrained recipient initialization with both probe sets, and a calibration comparator with 15 real images from each of all ten digits. Evaluate donor-task accuracy on 150 held-out donor images and verify unchanged original predictions on 150 recipient test images. No donor-task images enter primary calibration. Count all pairs.

The primary synthetic probe method must average at least 80% in each direction and beat both real recipient probes and the untrained synthetic control by five percentage points each in both directions. Require unchanged original outputs. Report all means and paired differences. These splits reuse images and each pair of networks is tested in both directions.
