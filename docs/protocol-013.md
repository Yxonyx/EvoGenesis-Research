# 013 · Can one point still orient nonlinear representations?

We will test two hypotheses separately. The first is that a single linear bridge from 012 still works when the hidden coordinates are curved. The second is that an additional learned contraction and expansion make the local linear bridge useful away from the origin.

## Fixed design

* Use 40 independent model pairs, seeds 80–119. Each network uses a random orthogonal frame and an independently fitted quadratic residual for its third coordinate. Train the inverse decoder and hidden operation readouts by least squares on polynomial features. No automatic retries or substitutions.
* Both models learn three rotations about z, as in 012. The second method also uses learned half-scale and double-scale operations about a known origin. Compare 0, 4 and 10 repetitions in each direction. Ten is the primary depth. Keep the 0-depth comparison and all failures.
* Fit the map from the linear terms of the learned rotations at zero and the paired states of just one physical input (0.25, 0.5, 0.75). Contract both states before fitting at each depth. Use the same singular cutoff and rank checks as 012. No target examples may enter the alignment.
* Teach only the donor a transverse rotation and a nonlinear shear y → y + 0.5xz. Freeze a copy of each donor operation and the needed scale operators in the recipient. No donor encoder, decoder or donor process at evaluation. This adds computation and parameters.
* Score 256 independent uniform test vectors per pair in the cube [−1, 1]³. Report the relative Frobenius error of the output. Success requires error below 0.01 and a valid map. Count abstentions as unsuccessful. Report donor error separately. The two targets share the same 40 pairs.
* Controls at depth 10 include a mismatched point (−0.5, 0.25, 0.75), a point on the axis, direct weight copying and omitting the target. An independent point (0.75, −0.25, 0.5) tests alignment error without modifying the map. Require at least 32/40 successes on each target at depth 10, and at least 20 additional successes per target over depth zero, before recommending a wider study.

This test assumes smooth invertible synthetic coordinates, polynomial feature layers, matched operations and a shared origin. It cannot establish general transfer or novelty. The 012 map is applied here to the linear part of each rotation. The nonlinear extension has more reference information than 012.
