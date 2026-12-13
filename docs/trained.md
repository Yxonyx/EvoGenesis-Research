# What transferred between digit classifiers?

We trained one network on handwritten digits 0–4 and another on 5–9. Given the task identity, each could run the other's five-way task with an added linear output layer. The best recipient-only calibration used ordinary images from the recipient's own classes. A simpler explanation accounts for the entire result.

## 019 · Disjoint training classes

Each row reports mean accuracy on held-out donor images. Columns identify the new task. Each direction includes 40 runs of 150 test images. The 40 splits reuse the same dataset, and both directions share a pair of networks. The 12,000 evaluations do not represent 12,000 distinct images.

| Method | New task 0–4 | New task 5–9 |
|---|---:|---:|
| Donor itself | 99.53% | 97.90% |
| Copy donor head directly | 19.12% | 20.00% |
| Shuffle calibration pairs | 22.22% | 21.13% |
| Synthetic probes, initial random recipient | 79.80% | 77.47% |
| Synthetic probes, trained recipient | 89.05% | 88.03% |
| Recipient images, initial random recipient | 88.22% | 89.72% |
| Recipient images, trained recipient | 93.77% | 93.65% |
| Calibration includes both tasks | 98.17% | 95.98% |

**The primary test failed.** The synthetic probes beat the corresponding random encoder by 9.25 and 10.57 percentage points but fell below ordinary recipient images by 4.72 and 5.62 points. The protocol required a five-point advantage over both controls in both directions. Strong performance with random features limits what can be attributed to prior recipient training.

The networks use one 64-unit ReLU layer each. Their training classes are disjoint, but both see the same kind of 8×8 grayscale input. For ordinary calibration we ran both networks on 150 unlabeled recipient images. For synthetic calibration we used opposite perturbations around the mean of those images. Only the mixed comparator includes examples from donor classes in calibration.

We fitted an affine map and folded it into a new head of 325 parameters. The recipient encoder and old head stayed frozen. Old logits were identical in all 80 evaluations by construction. A caller must choose the task. This test leaves automatic ten-way classification and integration into shared weights open.

[Protocol](protocol-019.md) · [Code](../experiments/digit_transfer.py) · [Results](../results/digit_transfer.json)

## Follow-up audit · Is the hidden alignment necessary?

Let X and Y be centered recipient and donor calibration features. With positive ridge penalty λ, define A = (XᵀX + λI)⁻¹Xᵀ. The fitted map is AY. Applying donor weights W gives (AY)W = A(YW). The right side fits the centered donor scores directly. Restoring the means gives the same intercept since the donor bias is constant.

We independently solved the direct score regression with augmented least squares for ordinary recipient calibration. The largest absolute logit difference was below 1.7 × 10⁻¹². All 12,000 classifications agreed. Hidden features add no predictive benefit under these assumptions. The result is consistent with ordinary score distillation. It does not show that either network recovered the other's internal algorithm.

The exported seed 700 recipient contains only its original encoder, original 5–9 head and added 0–4 head. The audit reloads it and compares both sets of logits with the in-memory outputs.

[Audit code](../experiments/digit_audit.py) · [Paired checks](../results/digit_audit.json) · [Reproduction](reproduce.md)

## 018 · What motivated the probe comparison?

In the earlier generated 3D systems, 128 pilot paths per anchor estimated how signed action counts changed the observed states. The planner fitted a line in each network, estimated the count closest to the shared origin, and sampled around the average estimate. Pilot paths counted toward the 2,048-path budget.

| Method | Tanh donor | Sine donor | Both tasks passed |
|---|---:|---:|---:|
| Uniform | 12/40 | 22/40 | 34/80 |
| Center at zero | 37/40 | 33/40 | 70/80 |
| Estimate center | 40/40 | 40/40 | 80/80 |

The estimated center cleared all thresholds without physical heights or displacement sizes. It still used two anchors, matched actions, a known inverse pair, a common origin and a fixed count span. The digit experiment borrowed the idea of exploring both directions. It had no equivalent matched action system and did not test this exact planner.

[Protocol](protocol-018.md) · [Code](../experiments/pilot_paths.py) · [Results](../results/pilot_paths.json)
