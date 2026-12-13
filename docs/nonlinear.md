# 013 · Transferring operations through curved coordinates

**Question.** Does the one-point alignment from [012](linear-transfer.md) survive when each network learns its own curved coordinate system?

A fixed linear map failed on both target operations. Moving states close to a shared origin before applying the map brought every tested pair below the 1% relative error threshold at depth 10. This result uses two additional shared scale operations. It does not show that a single point alone identifies a nonlinear map.

[Protocol committed before measurement](protocol-013.md) · [Implementation](../experiments/nonlinear.py) · [All measured errors](../results/nonlinear.json)

## Results

Each row counts successes among the same 40 model pairs. Each model pair saw 256 fresh test vectors per operation. Relative error is the Frobenius norm of the output error divided by that of the correct outputs, across the full test batch. The threshold applies to that aggregate. It does not require each vector to be within 1%.

| Method | Rotation passes | Median error | Nonlinear shear passes | Median error |
|---|---:|---:|---:|---:|
| Directly copy the operator | 0/40 | 111.0% | 0/40 | 21.85% |
| Linear bridge, depth 0 | 0/40 | 26.40% | 0/40 | 7.35% |
| Depth 4 | 8/40 | 1.59% | 35/40 | 0.451% |
| Depth 10 | 40/40 | 0.0249% | 40/40 | 0.00705% |
| Depth 10, mismatched point | 0/40 | 127.48% | 0/40 | 23.27% |

Both targets met the preselected criteria. Omitting the operation failed all trials. Both donor operations passed on all 40 pairs. An anchor on the rotation axis yielded 16 abstentions and 24 attempted maps. All attempts failed, including one nonfinite error per target. The original strict JSON writer rejected NaN. We reran the same seeds with explicit nonfinite labels and included those failures in the denominator. The stored medians use only finite attempts.

An independent check point had relative alignment error below 0.081% in every depth-10 correct pairing. Mismatches exceeded 114%. The probe did not affect map fitting or selection.

## What was trained

Each network starts with an independent orthogonal frame. It fits a quadratic predictor of the third coordinate from the other two on 512 samples, then uses the prediction residual as its third hidden coordinate. This triangular construction is invertible by design. A second independent batch trains a quadratic decoder and degree-four polynomial feature layers for three z rotations, halving and doubling. Only the donor fits degree-eight readouts for the two target operations on 1,024 new examples. The targets rotate about x by 1.31 radians or replace y with y + 0.5xz.

These are polynomial networks with fixed feature expansions and learned least-squares readouts. We chose the degrees to represent the compositions exactly. These experiments do not establish that ordinary deep networks learn such coordinates spontaneously.

## How the bridge works

Near zero, a smooth encoding with a fixed origin approaches its linear term. In this quadratic construction, halving the physical input halves the linear term and quarters the quadratic term. The relative contribution of curvature therefore shrinks by a factor of two per step.

1. Extract the linear coefficients of the three learned rotations. Find compatible linear maps using the same equations as 012.
2. Apply each network's learned halving operator to its hidden state for the same paired input. Fit one map U to those two contracted states in the compatible subspace.
3. At evaluation, halve the recipient state repeatedly, apply the inverse of U and double repeatedly in donor coordinates. Apply the copied donor operation. Return through the opposite path using U, then decode with the recipient.

The recipient executes copied weights without calling the donor encoder or decoder. At depth 10 each evaluation uses 40 scale operations plus two linear maps and the copied target. There is no claim of equal inference cost or equal parameter count. The scale operations encode strong information about the shared geometry. For related background on nonlinear coordinate changes, see [Lusch, Kutz and Brunton](https://www.nature.com/articles/s41467-018-07210-0).

## What could break this result?

Repeated expansion can also amplify small fitting errors. The next test should vary reference noise and numerical precision with the original depth rule frozen. The key question is how often an independent alignment check detects a bad transfer before the recipient runs the target.
