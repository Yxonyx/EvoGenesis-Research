# 017 · Replace contraction with paired trajectories

Can matched rotations and a reversible translation calibrate a bridge without a contraction? This study assumes known action correspondences and orientation. It does not include menu discovery. Neither translate nor rotate contracts physical distances.

## Limits first

Use the two points from 016c and z rotations. Construct an alternative coordinate change that fixes the two points and commutes with every reference action. Check its effect on the targets on 4,096 new vectors. A nontrivial alternative implies that the observations do not identify a unique bridge among smooth invertible maps. Test translations with vertical steps 1/4 and sqrt(2)/4 separately against the same example.

## Frozen empirical design

* Seeds 460–499, twenty tanh donors and twenty sine donors. Retain the 015 donor fit and two targets. Require both relative errors below 1% on 256 new uniform inputs per pair. Count all pairs including donor failures. No retry.
* Start with (0.25, 0.5, 0.75) and (0.75, −0.25, 0.5). Run 2,048 paired paths of 12 actions each. Half start at each point. Draw each action uniformly from three matched z rotations (0.51, 1.12, −0.83 radians) and any available signed translations. Keep only the endpoints. Each network receives the same action indices, with no access to the other network's states during the rollout.
* Compare rotations only, rotations plus a reversible translation (0.39, 0.11, 0.25), and both that translation and a second reversible translation (−0.08, 0.33, sqrt(2)/4). Include a mismatch control that permutes recipient endpoints in the two-translation case. The inverse direction counts as an available action. Test direct copying too.
* Fit degree-seven polynomial maps in each direction without a constant term by least squares with relative singular cutoff 1e-8. These maps convert states directly, without access to the generating encoder or decoder. The shared origin is assumed. The recipient uses both maps and the copied donor target weights. Freeze calibration before fitting the targets.
* Report exact success counts, relative errors and the two directions separately. The one-translation condition passes only if each direction reaches 16/20 pairs and improves over rotations alone by at least 10 pairs. Treat the second translation as a separate comparison. Do not equate smooth interpolation in these generated families with unique identification.
