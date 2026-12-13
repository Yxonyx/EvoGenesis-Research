# 017c · Replicate the single-translation effect

The secondary arm of 017b improved from 24 to 38 dual passes. Freeze that comparison on seeds 540–619, with tanh donors on 540–579 and sine donors on 580–619. Reuse the one-step arm of 017b unchanged, including the same random stream assignment, path budget, pool size, height interval, converter, targets and strict 1% threshold. Count every pair once.

Require at least 32/40 balanced dual passes in each direction and a net improvement of at least 16 pairs overall over uniform sampling. Report gains and losses. This tests repeatability within the same generated families. It cannot establish uniqueness of the coordinate map.
