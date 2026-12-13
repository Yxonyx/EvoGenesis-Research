# 011 · Protocol before the first measurement

Can agreement across all admissible linear maps predict whether an operation learned in one coordinate system can run inside another?

* Fit separate three-dimensional linear encoder, operator bank and decoder networks on independent Gaussian examples. Learn identity reconstruction and three shared rotations. Each network uses its own initialization and examples. No repeated hidden blocks.
* Compare references around a common axis with references around multiple axes. Rotations around one axis leave the orientation in the perpendicular plane ambiguous.
* Freeze both networks. Fit the donor's additional rotation by least squares on new donor examples, once around the common axis and once around a transverse axis. The recipient sees neither target. Only paired reference weights and the fitted donor operation enter the transfer algorithm.
* Use all singular directions below 0.0001 in the intertwining equations. Reject missing or rank-deficient coverage. Accept normalized disagreement below 0.01. Evaluate accepted and rejected candidates wherever a candidate exists.
* Compare the all-map solution with direct copying, a single well-conditioned map, a missing operation (identity), and incorrect reference pairing. Keep the receiver's other operations frozen. Generate 256 new test vectors after computing transfers.
* Report relative output error, using 0.01 as the success threshold, across 20 seed pairs. Report how often the diagnostic agrees with observed success. Compare with the fit residual of one map. Count failures and abstentions. The design is a controlled positive and negative test. It cannot establish transfer in nonlinear networks or language models.
