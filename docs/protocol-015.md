# 015 · Can the bridge run without access to the reference operations?

The 014b correction assumes a specific quadratic coordinate change. Replace it with two different families of hidden coordinates. Give the alignment routine callable reference operations only. No encoder or decoder weights, architecture labels, derivatives, paired target examples or query access to the target enter that routine.

## Design fixed before measurement

Use seeds 220–259. For 20 pairs the donor uses tanh and the recipient uses sine, reversing the roles for the other 20. Both use a private random orthogonal frame and two successive additive coupling layers with independent coefficients. These invertible synthetic encodings are generated, not trained end to end. Build exact rotation and contraction reference oracles in each frame. Fit a separate degree-six polynomial readout for each donor target on 2,048 independent examples. Transfer the readouts for the transverse rotation and shear of 013 unchanged. Compute the physical output using only the recipient decoder, fitted bridge and copied target weights.

For each model sample 1,024 independent unpaired hidden states in the cube [−1.6, 1.6]³. Estimate tangent coordinates using six applications of the half-scale oracle, with linear extrapolation from steps five and six. Fit degree-five polynomial maps in both directions. Use finite differences on the three z rotation oracles at the known origin and retain the three smallest singular directions. Align using one shared physical point (0.25, 0.5, 0.75). No additional pairing or target supervision for the bridge.

Compare the fitted bridge to direct copying, a one-point linear bridge, an incorrectly paired point and a bridge using only the first halving step with no extrapolation. Test clean references and a fixed additive linear distortion of 0.3% on each oracle (independent random orthogonal direction scaled by 0.003 times the nominal operation scale). This noise model differs from coefficient noise in 014. Reuse models, queries, test samples and target weights across conditions.

## Decision rule

Score on 256 new uniform inputs in [−1, 1]³ per pair. Require both operations below 1% relative Frobenius error against physical truth. Count donor failures, abstentions and nonfinite errors in the denominator. Report donor accuracy and comparison with donor predictions separately. Each clean direction must pass at least 16/20 pairs and exceed the linear baseline by at least 10 pairs. Report noisy performance separately. A failure is an outcome. Do not select fit degree or settings on the test data.

The known shared origin, local contraction rate, matched reference labels, dimensionality and smooth invertibility remain strong assumptions. This is a test of a finite approximation to a known mathematical idea, not a priority claim.
