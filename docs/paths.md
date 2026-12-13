# Transfer without contraction

Two networks start at corresponding states and execute the same sequence of rigid motions. Can the resulting pairs teach a recipient how to run an unfamiliar donor operation? In a fresh replication, planning which states to visit doubled the number of successful pairs from 39 to 78 out of 80.

## What counted as a pass

Each pair uses two independently generated invertible 3D coordinate systems, one with tanh couplings and one with sine couplings. Both share the origin. We supply two paired starting points and exact, labeled rotations about z and, where specified, reversible translations. For each network and condition we run 2,048 paths of 12 actions each, totaling 24,576 individual action applications. Only endpoints train the two degree-seven polynomial converters.

After calibration, the donor fits degree-six weights on 2,048 random inputs for an x rotation and a nonlinear shear. The recipient applies its inbound converter, copied weights and outbound converter independently. Each task must achieve relative Frobenius error below 1% in physical coordinates across 256 fresh inputs. A pair passes only if both tasks pass. All donors passed. Direct copying never passed both.

## 017 · Uniform random paths

| References | Tanh donor | Sine donor | Both tasks |
|---|---:|---:|---:|
| Rotations | 0/20 | 0/20 | 0/40 |
| Add one translation | 11/20 | 11/20 | 22/40 |
| Add both translations | 15/20 | 17/20 | 32/40 |
| Both with shuffled endpoints | 0/20 | 0/20 | 0/40 |

One translation missed the required 16/20 per direction. Both starting heights were positive, so we tested whether planning vertical coverage would help.

[Protocol](protocol-017.md) · [Data](../results/paths.json) · [Code](../experiments/paths.py)

## 017b · Hold network queries fixed

For each starting point we sampled 65,536 candidate action sequences. Uniform sampling took the first 1,024. The planner used known starting heights and signed step sizes to choose 1,024 paths ending near evenly spaced heights between −1.35 and 1.35. This adds planning work. The sampling change can also affect horizontal coverage.

| Translation heights | Uniform | Planned | Gained | Lost |
|---|---:|---:|---:|---:|
| 1/4 and √2/4, primary | 34/40 | 37/40 | 4 | 1 |
| 1/4 alone | 24/40 | 38/40 | 14 | 0 |
| 1/4 and 3/8 | 35/40 | 40/40 | 5 | 0 |

The primary comparison met the directional requirement with 18 and 19 passes but gained only three net pairs against a requirement of four. We selected the single-translation comparison for replication after seeing these results.

[Protocol](protocol-017b.md) · [Data](../results/path_sampling.json) · [Code](../experiments/path_sampling.py)

## 017c · Fresh single-translation replication

| Donor | Uniform | Planned | Gained | Lost |
|---|---:|---:|---:|---:|
| Tanh | 17/40 | 38/40 | 21 | 0 |
| Sine | 22/40 | 40/40 | 18 | 0 |
| Total | 39/80 | 78/80 | 39 | 0 |

Both directions cleared 32/40 and the net gain exceeded 16. Median rotation error fell from 0.972% to 0.444% and median shear error from 0.573% to 0.245%. Seeds 560 and 574 missed the rotation threshold at 1.056% and 1.041%. Both passed shear.

[Protocol](protocol-017c.md) · [Data](../results/path_replication.json) · [Code](../experiments/path_replication.py)

## Why high success can coexist with ambiguity

Consider H(x,y,z) = (x,y,z + 0.03 sin(8πz)). Its vertical derivative is at least 1 − 0.24π > 0 and its displacement is bounded, so it is smoothly invertible. It fixes both anchors and the origin. It commutes with every z rotation and every translation with vertical component ±1/4. Inserting H between the donor decoder and recipient encoder therefore gives an alternative alignment consistent with those observations.

The order of H and the target operation matters. On 4,096 sample inputs the relative discrepancy was 3.01% for rotation and 0.60% for shear. These numbers measure disagreement between compositions. The rational control admits the same construction with 0.015 sin(16πz), even though all 40 planned pairs passed.

In an idealized global setting, the two original translations eliminate this freedom. Assume a continuous change of coordinates commutes everywhere with the exact reference actions. Repeated rotations by 0.51 radians are dense around z because 0.51/(2π) is irrational. Continuity extends commutation to all z rotations. Conjugating the first translation by these rotations sweeps a circle of horizontal displacements at fixed height. Differences fill a horizontal disk of positive radius, and sums of those differences generate every horizontal translation.

Canceling the horizontal components leaves vertical translations by 1/4 and √2/4. Their integer combinations are dense on the line. By continuity the map commutes with every translation, so H(x) = x + H(0). Fixing one anchor forces H(0) = 0.

This argument assumes exact global identities and unlimited compositions. Twelve-step samples cannot establish them. The replication concerns the same generated families and known geometry. Transfer to trained language models remains open.
