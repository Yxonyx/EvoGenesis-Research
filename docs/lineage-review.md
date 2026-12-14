# Prior work on accumulating and transmitting skills

This targeted review informed [experiment 023](lineage.md). It covers primary papers and preprints found through arXiv and web searches for generational learning, sequential distillation, representation translation, continual merging, functional boosting and federated score sharing. We compared problem settings and communication channels. We did not reproduce the cited experiments or conduct an exhaustive priority search.

## Which ideas already have close precedents?

| Research direction | Closest sources examined | Consequence for EvoGenesis |
|---|---|---|
| Accumulating useful behavior across generations | [Learning to solve complex tasks by growing knowledge culturally](https://arxiv.org/abs/2107.13377) and [Artificial Generational Intelligence](https://arxiv.org/abs/2406.00392) study accumulation through transmission and individual learning. | Multiple learning generations alone would be a weak novelty claim. Measure the contribution of a particular ancestor. |
| Repeated teacher-to-student learning | [Born Again Neural Networks](https://arxiv.org/abs/1805.04770) investigates successive students. [Mobahi et al.](https://arxiv.org/abs/2002.05715) analyze how repeated fitting can amplify regularization in a Hilbert-space setting. | Include a baseline that avoids rewriting earlier scores. The theoretical setting differs from our changing random features. |
| Tracking an inherited trait | [Slow Decay and Silenced Expression](https://arxiv.org/abs/2609.25721) studies persistence of traits through repeated language-model training. | Distinguish observable ancestor influence from correct behavior. Our channel explicitly transmits scores. |
| Fixed shared references | [Relative representations](https://arxiv.org/abs/2209.15430) and [semantic alignment](https://arxiv.org/abs/2311.00664) address reuse across latent spaces. | Shared references are an established resource. Count them separately from the message. |
| Sequential parameter combination | [Merging Models on the Fly](https://arxiv.org/abs/2501.09522) addresses continual model merging. [Theseus](https://proceedings.mlr.press/v306/rinaldi26a.html) studies transporting task updates across widths. | Our score protocol does not demonstrate parameter-level inheritance. |
| Shared scores and residual updates | [FedMD](https://arxiv.org/pdf/1910.03581) shares model outputs on public data. [Federated Functional Gradient Boosting](https://arxiv.org/abs/2103.06972) studies functional optimization across clients. [Rethinking Client Drift](https://arxiv.org/abs/2308.10162) examines how predictions shift during local learning. | Treat shared scores, averaging and residual fitting as prior ideas. Our mean is a simple sequential baseline, not a reproduction of FedMD. |

## Narrow question left open by this comparison

Can a fixed-size score message preserve a deliberately arbitrary early rule after several disjoint updates while confining the effect of reversing that rule to its own inputs? We did not identify this exact paired benchmark in the papers examined. That is a reason to run a low-cost diagnostic, not evidence that the benchmark or algorithm is a first.

The intervention changes one two-digit assignment while keeping later training data and model randomness fixed. It measures the total effect of that assignment through the chain. It cannot tell whether the recipient acquired a reusable abstract procedure. The [results](lineage.md) favor independent averaging for accuracy and expose substantial changes on unrelated examples.
