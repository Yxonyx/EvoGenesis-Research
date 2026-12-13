# From ambiguous maps to a testable intervention

## 011 · Independent training

Each network has a 3 × 3 encoder E, decoder D and three 3 × 3 operator matrices. Adam fits an identity path and three reference rotations jointly on 96 Gaussian vectors. The two networks use independent examples and initial weights. A separate least-squares fit teaches the donor an additional rotation using 96 examples after reference training. The recipient never trains on that rotation. It gains a new 3 × 3 operator slot. The encoder, decoder and existing operators remain fixed during transfer.

The reference matrices Aᵢ and Bᵢ are paired by operation. We compute a basis of approximate solutions to Q Aᵢ = Bᵢ Q by singular value decomposition with a fixed cutoff of 0.0001. For donor operation T we seek a single recipient operation S satisfying S Q = Q T for every basis map. Horizontal concatenation gives X = [Q₁ … Qₖ] and Y = [Q₁T … QₖT]. We abstain without full row coverage and otherwise solve S X ≈ Y by least squares. The normalized residual is ‖S X − Y‖F / ‖Y‖F. The threshold for agreement is 0.01.

A separate test computes the relative Frobenius error of the recipient's output against the true rotation on 256 fresh vectors. The donor is absent from that computation. Each pair gets two targets, z and x. The 80 cases in each run therefore share 40 model pairs. The axis configurations reuse seed indices.

| Run | Successful transfer | Predicted conflict, verified failure | No alignment |
|---|---:|---:|---:|
| [First run](../results/learned_transfer.json), seeds 0–19 | 30 | 10 | 40 |
| [Reference-only restarts](../results/restarts.json), seeds 20–39 | 58 | 20 | 2 |

The restart study allowed up to five independent fits per parent and stopped at reference loss below 0.000001. It followed the first run. In the 78 evaluable cases the family residual classified all 78 outcomes correctly. The single-map residual accepted all 78, including the 20 failures. A single invertible map can always satisfy its own conjugacy equation. This comparison checks that algebraic limitation. It is not a comparison with every available alignment method. Raw weight copying and identity replacement never passed. Incorrectly paired references produced no successful transfers. Wrong pairings can be ill-conditioned, so a low residual alone should not be trusted without checking the map.

## 012 · One additional correspondence

For three z-axis references the aligned-map space has dimension three in converged runs. In the physical frame it permits an arbitrary complex scalar on the horizontal plane and an independent vertical scalar. A z rotation commutes with these choices. An x rotation generally does not. This explains why the diagnostic rejects the latter before any additional data.

With a shared input p = (1, 2, 3), form a matrix with columns Qⱼ E_d p and solve for coefficients c that yield E_r p. The map U = Σ cⱼ Qⱼ must be invertible. We reject deficient rank, poor fit or condition number above 100,000. The target becomes U T U⁻¹. Only the reference operations and the two encoder states enter the map fit. The shared input has both horizontal and vertical components. This gives three constraints on three coefficients. One point alone cannot determine a general nine-parameter map.

Across the 20 common-axis replay pairs the new operation passed all transverse tests without changing either parent. Of 40 fresh pairs, 39 passed with the originally fitted parents. Seed 55 lacked an alignment after five attempts. A separate repair refit its failing donor's decoder and reference operators on fresh reference data while retaining the encoder. That repaired pair passed too. The worst anchored transverse relative error over the fresh set was below 7.2 × 10⁻⁸. The earlier mixed-axis seed 35 also required repair. Both of its targets then passed. The mixed-axis repair is reported separately from the common-axis experiment.

### Failure controls

* The on-axis point (0, 0, 1) and the one-point fit without references produced no identifiable map in the 60 common-axis cases.
* Pairing the donor point with (−2, 1, 3) in the recipient admits a consistent but incorrect orientation. Every common-axis transverse transfer failed, while the axial rotation still worked.
* A diagnostic added after those results checked the fitted map on (3, −1, 2). The correct-pair errors were below 0.00000003. The mismatched errors exceeded 0.77. This second point did not select or refit the map. The original measurements remain in commit 6d3846c.

### Limits

The shared reference labels and paired input give the method real information. In this linear setting three independent input pairs could directly recover the coordinate change without reference operations. The experiment asks how much the references constrain that fit. The recipient's operation slot and the donor's target supervision are explicit. This does not establish a fixed-size language-model merge, a general transfer guarantee or a new mathematical theorem.
