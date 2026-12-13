# 016 · Recover reference operations from shuffled menus

Freeze the study before running it. Use seeds 340–379, twenty tanh donors and twenty sine donors. Retain the encoders, donor fitting, targets, shared point, 1,024 unpaired states per side and test metric from 015c. Both targets must pass the 1% relative error limit over 256 fresh test inputs. Count abstentions as unsuccessful on positive trials.

## What is hidden

For each pair draw three distinct rotation magnitudes in [0.4, 1.3] radians at least 0.12 apart, with independent signs. Both sides share that triple around one axis. Each menu also contains three distractors with the same individual angles around three other, mutually nonparallel axes. Shuffle each menu independently. Add one isotropic contraction per side with independently drawn rates in [0.40, 0.56]. They need not be equal. Include a second contraction with exactly the same derivative at zero but an extra transverse quadratic displacement. The discovery routine receives only callable functions and unpaired probes.

The solver knows the expected family: three commuting rotations with distinct absolute angles, one compatible scalar contraction, dimension three and a shared origin. It does not get the axes, angles, rates, menu indices, encoders or target examples. Estimate Jacobians numerically. Identify the triple by commutation, order by trace, and choose the contraction by its commutation with that triple on 32 unpaired states. Require a unique triple and contraction with normalized commutation errors below 0.03 and ordered trace differences below 0.06. Where unequal rates are present use the estimated derivative trace divided by three, isotropize the local derivative, and extrapolate with the estimated rate. Fit the shared point from its own trajectory.

## Controls and thresholds

Run clean and linearly distorted menus (015 coefficient 0.003) on the same pairs. Compare with correct labels and known rates, and a local-only method matching the same signatures without commutation (first compatible candidate in menu order for a tie). Measure exact correspondence separately from successful execution. Keep the 015c target-free calibration boundary.

On clean negative trials remove the genuine contraction from the recipient, then separately replace its distractor with a second valid isotropic contraction. Report abstentions separately. A pass requires at least 36/40 exact clean discoveries, at least 16/20 successful clean transfers in each direction and at least 36/40 abstentions in each negative condition. Distortion is a stress test. This is constrained discovery within supplied menus, not discovery of arbitrary hidden computations.
