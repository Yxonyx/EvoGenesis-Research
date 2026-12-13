# 018 · Choose paths from observed states

Freeze seeds 620–699, changing donor family at 660. Retain the single-step setting, errors and budget of 017c. The planner knows which two labels are inverse translations. It sees neither physical heights nor displacement sizes. It assumes the shared origin and uses Euclidean norms in each network's own coordinates.

For each anchor use the first 128 uniform paths as a pilot. Regress each endpoint coordinate on the signed translation count with an intercept. Average the two counts minimizing the respective fitted vector norms. Select 896 unused paths nearest to evenly spaced counts spanning that center ±5 in random order. Retain pilot endpoints in the fit. Compare the first 1,024 uniform paths and a control using zero as the center. All arms use the same pilot and pool. Each arm uses 2,048 paths total.

Require 32/40 dual passes per direction and a net gain of 16/80 over uniform and 4/80 over zero centering. Report all results. This tests a specific heuristic with fixed count span, not full discovery of the actions.
