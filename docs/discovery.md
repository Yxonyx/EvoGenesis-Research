# 016 · Can the bridge find its own references?

**Answer within this test.** With labels hidden, the algorithm found the right operations in every positive menu. The two models used different scale factors. Their shared operation types, the number of rotations, the origin and dimension were still known. These are generated, invertible three-dimensional tanh and sine encodings. We did not discover operations inside a language model.

## 016 · Shuffled menus

[Protocol](protocol-016.md) · [Code](../experiments/discovery.py) · [Data](../results/discovery.json)

Each model exposes eight functions in a random order. Three are rotations around a common axis. Three others have matching angles around different axes. Two functions contract near the origin at the same rate, but one adds a quadratic displacement. The actual scalar rates are sampled independently between 0.40 and 0.56. No exact halving operation is required.

The matcher checks which functions give the same answer when applied in either order to 32 unpaired states. It finds a unique commuting rotation triple, orders it by local Jacobian trace, then looks for a unique contraction that commutes with the triple. The contraction rate comes from its local derivative. One paired point sets the orientation as in [015](orbit.md). The degree-five coordinate converters and copied degree-six donor operation run without reference functions at evaluation.

| Inputs | Exact joint selection /40 | Both tasks passed /40 |
|---|---:|---:|
| Clean, labels supplied | 40 | 39 |
| Clean, labels hidden | 40 | 39 |
| Clean, local signatures only | 0 | 1 |
| Distorted, labels supplied | 40 | 34 |
| Distorted, labels hidden | 40 | 34 |
| Distorted, local signatures only | 0 | 0 |

The blind method passed 20/20 tanh-donor pairs and 19/20 sine-donor pairs on clean menus. With linear distortion these counts were 19 and 15. Equal aggregate counts do not guarantee identical per-input predictions. The local baseline breaks spectral ties by menu order. With the genuine recipient contraction removed the matcher abstained in 40/40 cases. When two contractions were valid it also abstained in 40/40. The latter is a deliberate uniqueness requirement, even though either contraction might work.

A pair passes when **both** a transverse rotation and nonlinear shear have relative Frobenius error below 1% on 256 new inputs per pair. The distorted condition adds an orthogonal linear term scaled by 0.003 times the operation scale. The positive and negative checks shared the same 40 pairs.

## 016b · What the first test missed

[Protocol](protocol-016b.md) · [Code](../experiments/orientation.py) · [Data](../results/orientation.json)

For another 40 pairs we changed only the directions of the recipient rotations. Reversing all rotations preserves their traces and commutation. A single shared point can leave a reflection undetected.

| Recipient rotations | Menus selected | Spectral warnings | Second-point warnings | Both tasks passed |
|---|---:|---:|---:|---:|
| Same directions | 40 | 0 | 0 | 40 |
| Smallest angle reversed | 40 | 40 | 40 | 0 |
| All angles reversed | 40 | 0 | 40 | 0 |

The spectral warning uses the third-smallest singular value of the compatibility equations. The second warning tests the relative mismatch of another paired point in tangent coordinates. Neither warning changed these fits.

## 016c · Correcting orientation

[Protocol](protocol-016c.md) · [Code](../experiments/reorient.py) · [Data](../results/reorient.json)

We changed the second point from a diagnostic into a selection rule. For each of eight possible sign patterns, the method optionally inverts each recipient rotation Jacobian, fits a map using the first point and rejects incompatible spectra. The second point chooses the lowest mismatch below 1%. No target answers enter selection. This now requires two paired states.

| Condition | Signs recovered | Wrong signs | Abstentions | Both tasks passed before → after | Pairs passing all eight after |
|---|---:|---:|---:|---:|---:|
| Clean | 320/320 | 0 | 0 | 39 → 312 | 39/40 |
| Distorted | 307/320 | 0 | 13 | 35 → 278 | 28/40 |

The eight patterns are repeated interventions on each of 40 new pairs. There are **40 independent pairs**, not 320. Clean sign recovery met the protocol threshold, as did clean execution. Under distortion, 35 pairs recovered every sign pattern, but only 28 passed both operations in every pattern. In 29 distorted cases the signs were correct and execution still failed. The sign search is exhaustive and grows exponentially with the number of independently reversible rotations.

## Remaining constraint

The solver still needs access to a compatible contraction in each network. Missing contractions caused reliable abstention here. The next harder test is to remove this assumption and determine what extra information is needed for identification.

[Reproduction commands](reproduce.md)
