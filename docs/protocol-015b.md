# 015b · Measure and remove local drift

The original 015 run missed the source chart on the return path. We corrected that implementation error and repeated the same settings. The corrected clean trial passed 34/40 pairs and the distorted trial passed 0/40. This follow-up is separate from those results.

Use 40 new seeds (260–279 tanh donors, 280–299 sine donors), with the original protocol otherwise unchanged. Compare the original bridge with a corrected contraction. A half-scale reference conjugated by any smooth invertible coordinate map fixing the origin should have derivative 0.5 I there. Estimate its derivative by central differences and subtract the excess linear term on each query. Do not modify the rotations. Compare both methods on clean references, the original linear distortion and a new nonlinear distortion proportional to tanh(z) − z. Use the same orthogonal noise direction and 0.003 nominal multiplier. The nonlinear distortion has zero derivative at the origin.

Use the same one-percent error threshold on both tasks. For each distortion require at least 16/20 corrected passes per direction and report when that bar is missed. Report the two distortion types separately. The local correction is tailored to the original linear error class.
