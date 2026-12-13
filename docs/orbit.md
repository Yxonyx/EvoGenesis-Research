# 015 · Can we transfer an operation without inspecting the encoder?

The alignment code saw reference functions and one shared point. It learned coordinate maps from separate, unpaired queries in each model. After calibration, the recipient executed a copied operation using only fixed arrays. The reference functions and the donor network were absent from the execution path.

**Scope.** These are synthetic three-dimensional systems. We generated invertible tanh and sine encodings with random frames and two additive coupling layers. We fitted the coordinate converters and donor readouts by least squares. The encoders were not trained end to end. We still assume a shared origin, smooth invertibility, three paired rotation labels, a half-scale operation and a three-dimensional alignment subspace. This does not establish transfer across language models.

## Main comparison · 015c

[Protocol](protocol-015c.md) · [Raw output](../results/point_check.json) · [Paired analysis](../experiments/point_check.py)

Each cell counts pairs that passed **both** a transverse rotation and a nonlinear shear. Each operation had to stay below 1% relative Frobenius error against physical truth over 256 fresh inputs. The same 40 pairs were evaluated in all three conditions. The 40 pairs are separate from the earlier studies.

| Reference condition | Fitted point | Measured point | Tanh → sine | Sine → tanh | Mismatched point |
|---|---:|---:|---:|---:|---:|
| Clean | 33/40 | 39/40 | 20/20 | 19/20 | 0/40 |
| Linear distortion | 28/40 | 35/40 | 18/20 | 17/20 | 0/40 |
| Nonlinear distortion | 33/40 | 37/40 | 19/20 | 18/20 | 0/40 |

The directional columns refer to the measured point. Relative to the fitted point, 6, 7 and 4 pairs respectively changed from failure to success, with zero changes in the opposite direction. All six directional counts met the prespecified 16/20 threshold. All remaining failures involved rotation. The clean median relative error of the alignment matrix fell from 0.335% to 0.00361%. That diagnostic uses simulator information available only after fitting.

## What changed?

The polynomial converter approximates many coordinates at once. One of those points fixes the orientation of the entire transfer. Instead of interpolating its coordinates, we queried its trajectory directly. This costs six additional contraction queries per model at calibration, with no additional paired point. The maps used during target execution remain degree-five polynomial layers.

1. Query three rotations near zero using central differences. Keep the three smallest singular directions of the compatibility equations from [011](linear-transfer.md).
2. Draw 1,024 unpaired states per network. For each state z and contraction C, compute hₖ = 2ᵏ Cᵏ(z). Estimate tangent coordinates as 2h₆ − h₅ and fit forward and reverse polynomial maps.
3. Match the shared point in those coordinates. The mismatch control deliberately uses a different recipient point.
4. Only after freezing the bridges, teach the donor its two degree-six operation readouts on 2,048 independent examples. Convert a recipient state to donor coordinates, apply the copied readout, convert back, and decode with the recipient.

The underlying ideas have precedents in [matching dynamical systems via Koopman eigenfunctions](https://arxiv.org/abs/1712.07144) and [linearizing coordinates near stable fixed points](https://www.sciencedirect.com/science/article/pii/S0167278921001160). This study evaluates one finite approximation and its controls. It makes no claim of mathematical priority.

## How we arrived here

**015 · [Protocol](protocol-015.md) and [results](../results/orbit.json).** The first implementation omitted a coordinate conversion after applying the donor readout. We corrected it before interpreting results and added an identity regression test. The corrected run on seeds 220–259 passed 17/20 clean pairs in each direction. Direct copying, the linear map, one halving step and mismatching the point each passed zero pairs. The six-step method also fell to 0/40 under linear distortion.

**015b · [Protocol](protocol-015b.md) and [results](../results/drift.json).** On fresh seeds 260–299 we estimated the contraction derivative at zero and removed its deviation from half the identity. The corrected bridge recovered 31/40 linearly distorted pairs, up from zero. The tanh donor direction missed its 16/20 goal at 14/20. Clean and nonlinearly distorted trials both scored 32/40 with and without the correction. This motivated the separate point experiment.

Both distortions add a fixed orthogonal transformation of z or tanh(z) − z, multiplied by 0.003 times the nominal reference scale. This is a coefficient, not a measured percentage of output error. Linear correction is tailored to the first disturbance. All 015c conditions use it. Neither distortion matches the coefficient noise used in [014](robustness.md).

## Reproduce

Run the [CPU commands](reproduce.md). In the JSON files, the top-level summary keys name the donor family. The recipient always uses the other family. The field “distorted” indicates linear distortion. “match_donor” measures agreement with the donor prediction separately from the primary comparison with physical truth.
