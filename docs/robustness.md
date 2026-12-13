# 014 · Where the nonlinear bridge fails

[Initial protocol](protocol-014.md) · [Initial results](../results/robustness.json) · [Follow-up protocol](protocol-014b.md) · [Follow-up results](../results/correction.json)

**Main finding.** Repeated scaling was sensitive to errors in the scale operations. A correction derived from the learned doubling weights recovered both targets on 40/40 fresh pairs at 0.3% reference noise. It relies on the known geometry of this synthetic encoder family.

## 014 · Two distinct failures

The first study used seeds 130–169. We changed the five learned reference matrices on each side, leaving the encoders, decoders and targets intact. Each perturbation was a Gaussian matrix scaled to a fixed fraction of the original matrix's Frobenius norm. Each network pair reused the same noise directions and 256 evaluation inputs across conditions. Passing required relative output error below 1% on both the rotation and shear, measured separately over the batch.

1. **Finding the map.** With weights rounded to float16, the original singular-value cutoff yielded no usable map for any pair. Keeping the three smallest singular directions restored 40/40 passes. This assumes we know the dimension of the compatible map space. Only the stored references were rounded. Computation remained float64.
2. **Executing the map.** With three directions retained, 0.3% noise in rotations alone gave 40/40 passes. The same noise in the scale operators alone gave 0/40. All 40 pairs had maps, so lifting the singular-value cutoff could not fix this failure.

| Noise on all references | Original cutoff, both targets | Three directions, both targets | One-point accepts (false accepts) | Eight-point accepts (false accepts) |
|---|---:|---:|---:|---:|
| None | 40 | 40 | 40 (0) | 40 (0) |
| 0.001% | 40 | 40 | 40 (0) | 40 (0) |
| 0.01% | 36 | 40 | 40 (0) | 40 (0) |
| 0.1% | 0 | 34 | 36 (4) | 17 (0) |
| 0.3% | 0 | 0 | 6 (6) | 0 (0) |
| 1% | 0 | 0 | 0 (0) | 0 (0) |

The two right columns evaluate the three-direction policy. At 0.1% noise neither check met the predefined criterion of at least 20 accepted pairs and no false accepts. The eight-point check rejected 17 successful pairs. We ran the targets regardless of diagnostic outcome so that rejected successes remained visible.

## 014b · A correction specific to this geometry

We used fresh seeds 170–209 and fixed the same three-direction policy for all methods. Let v be an input in the network's private orthogonal frame. Its hidden state is z = v + Q(v). Only the third coordinate changes, and Q reads only the first two. Consequently Q(z) = Q(v). The ideal doubling operation satisfies

```text
D(z) = 2v + 4Q(v) = 2z + 2Q(z)
```

Half the quadratic coefficients of the learned D therefore estimate Q. Subtract this estimate, apply the linear map and add the destination estimate. We apply the same conversion in reverse around the copied operation. Each transfer uses four quadratic evaluations in place of forty scale operations. We did not benchmark wall-clock speed. The restricted variant also discards coefficients outside the three known monomials in the third output.

| Noise on all references | Repeated scaling | Quadratic correction | Restricted correction |
|---|---:|---:|---:|
| None | 40/40 | 40/40 | 40/40 |
| 0.1% | 34/40 | 40/40 | 40/40 |
| 0.3% | 0/40 | 40/40 | 40/40 |
| 1% | 0/40 | 32/40 | 39/40 |

At 1% noise the one-point check accepted 36 quadratic corrections, including five failures. The eight-point check accepted seven, all successful, and rejected 25 successes. With the stronger structural assumption, the eight-point check accepted 36 restricted corrections without false accepts. This met the sample criterion for that variant. The single check accepted all 40, including one failure.

## Boundaries

The method assumes a known origin, paired reference labels, an informative shared point and a particular invertible quadratic encoding. The two diagnostics use additional paired states for evaluation only. The scale perturbations preserve zero because the networks have no constant term. Neither synthetic perturbations nor rounded reference weights establish robustness in deployed language models. The key unresolved question is whether correction still helps when the encoding is outside this exact quadratic family.

[Reproduction commands](reproduce.md) · [Noise generation](../experiments/robustness.py) · [Correction](../experiments/correction.py)
