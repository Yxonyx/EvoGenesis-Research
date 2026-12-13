# Earlier experiments · 001–010

These exploratory studies motivated the alignment problem. Scores refer to fixed prompts, small samples and greedy decoding. Each pair of operands appears under several instructions. Prompt counts therefore overstate the number of independent examples. All layer and channel indices are zero-based.

## Pilot · Cross-architecture graft

The recipient was [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951). Its layer 16 attention was replaced by the layer 7 short convolution from [LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3). After normalization, the code pads 960 channels to 1024, applies the donor and keeps the first 960 outputs. A diagonal gain was fitted by regularized least squares to the removed attention on eight sentences. Tokenization and output decoding remained with the recipient.

The hybrid generated text. Exact sum-only replies scored 0/24 for the recipient, 23/24 for the donor and 0/24 for the hybrid. The last-integer heuristic gave 24, 23 and 13 respectively. Skipping the mixer scored 20 and shuffled weights scored 8–23 on this heuristic. Learned donor weights did not demonstrate skill inheritance. The hybrid also had slightly more parameters than either parent. [Pilot](../experiments/pilot.py) · [Raw follow-up](../results/holdout/pilot.json) · [Paired comparisons](../results/holdout/summary.json)

## 001–002 · Localizing a formatting effect

Zeroing each LFM mixer in turn identified several candidates. Removing mixer 7 reduced exact sums from 21/48 to 0/48 while the correct last integer rose from 33 to 42. On four fresh templates, 12 of 14 previously exact answers retained the correct last number but lost their format. All 12 came from one template. Restoring the mixer restored the original outputs. [Scan](../results/localize_summary.json) · [Replication](../results/replicate_summary.json)

## 003 · Response selection

Scaling mixer 7 from full strength to zero in quarter steps produced 12, 12, 8, 2 and 0 number-only replies on 12 requests. With the correct number supplied as a prefix, the probability of immediate termination exceeded 99.9999% in both endpoint conditions. This weakens a simple stopping explanation. [Data](../results/format_probe.json)

## 004–005 · Channel and operand order

A 1024-channel screen ranked deletions by how strongly they favored the first operand over the sum on four examples. Removing channel 175 caused the model to return the first operand in both orders for 8/12 pairs. On 16 fresh pairs, the old addition template produced 31/32 first-operand responses. Another template produced 96/96 correct equations across addition, subtraction and multiplication with that channel disabled. The effect depends on wording and operation. [Channel screen](../results/channel_scan.json) · [Order control](../results/order_probe.json) · [Operations](../results/order_summary.json)

## 006 · Prefix dependence

With channel 175 disabled, exact numeric suffixes rose from 6/72 without an assistant prefix to 68/72 after a correct equation prefix. A conflicting prefix changed the second operand by one. The model followed the new equation 68/72 times and returned the original result 0/72 times. Only the generated suffix was scored. [Data](../results/prefix_probe.json)

## 007 · Activation transfer

With a donor state taken after the space following an equals sign, swapping tasks at block 10 yielded 37/48 correct answers for the recipient's own question. At block 13 the same swap yielded 0/48 own answers and 33/48 donor answers. A late state can transmit the computed answer.

On 24 new pairs across three operations the intact model produced 15/72 exact answers. Adding the pooled equation offset at block 10 yielded 47/72. A text offset yielded 48/72. The gain cannot be attributed uniquely to equations. [Space control](../results/space_probe.json) · [Pooled offsets](../results/transfer_check.json)

## 008 · Generalization

Three new templates gave 59/180 exact answers at baseline, 85 with the equation offset and 77 with the text offset. Five norm-matched random directions per offset peaked at 33 and 44 respectively. Both learned offsets returned “odd” for all 20 parity questions. The offsets were never written into the original weights. [Summary](../results/generalization_summary.json)

## 009 · Search

Each method evaluated 16 candidate mixtures of the two offsets in four rounds, then validated two candidates. The three methods shared their initial population. Search penalized losses on other tasks before ranking arithmetic performance.

| Method | Exact numbers /144 | Numbers or full correct equations /144 |
|---|---:|---:|
| Unmodified | 40 | 63 |
| Equation offset | 56 | 114 |
| Text offset | 76 | 101 |
| Crossover and mutation | 28 | 68 |
| Mutation alone | 69 | 98 |
| Random mixture search | 80 | 98 |

The expanded scoring rule came after the primary test. A 20-token rerun preserved exact counts. No finalist retained every validation control, and one search seed cannot establish a general ranking. [Audit](../results/evolve_summary.json) · [Longer decoding](../results/evolve_long.json)

## 010 · Constructed ambiguity

Two and three rotated copies of a four-dimensional system produced an 8D donor and 12D recipient. Twenty constructions at five noise levels compared an operation shared across copies with one that flips sign on a single copy. A single map fit the conflicting rule to numerical precision. Across all compatible maps, residuals stayed below 0.111 for the consistent case and above 0.997 for the conflicting case. The ambiguity was built into the matrices and the threshold used known noise levels. [Code](../experiments/ambiguity.py) · [Results](../results/ambiguity.json)
