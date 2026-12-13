# 014 · How much reference error can the bridge tolerate?

Freeze experiment 013 at depth 10. Run 40 new network pairs (seeds 130–169), both target operations and 256 fresh test inputs per pair. Keep the 1% relative error threshold. Reuse each pair and its test vectors across perturbations. Count a pair as successful only if both targets pass. Count unavailable maps and nonfinite scores as failures, reported separately.

## Perturbations

For each learned reference matrix add an independent Gaussian matrix normalized to a prescribed fraction of that matrix's Frobenius norm. Reuse the same noise directions at each level. Test fractions 0.00001, 0.0001, 0.001, 0.003 and 0.01. Perturb rotations alone, scale operators alone and all five together. Also test a clean control and reference weights rounded to float32 or float16 and then converted back to float64. Arithmetic stays in float64. Encoders, decoders and transferred targets stay clean.

## Two alignment policies

1. Preserve the 013 singular value cutoff of 0.0001.
2. Use the three smallest singular directions irrespective of cutoff. This comparison assumes the correct solution dimension is known from the construction. Use the same one-point fit, rank checks and anchor in both policies.

## Can we detect failure before transfer?

For each available map, compute both checks before evaluating either target. No check changes the fit.

* Single point: accept if the original 013 forward probe error is below 1%.
* Eight points: evaluate all corners of the cube with coordinates ±0.75. Accept only if the maximum relative alignment error across all points and both directions is below 1%.

Report accepted counts and false accepts (either target fails) as well as successful pairs rejected. Treat a check as useful for a condition only if it accepts at least 20 of 40 pairs with no false accepts. These are sample counts, not reliability guarantees. Distinguish failures of map identification from failures of the execution path. No extrapolation to language models.
