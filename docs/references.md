# Prior work and attribution

The public release includes experiment code, measurements and summaries. The pilot uses [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm/tree/0c4c99192230f1943dd468d297f0b8a64ae7b7c2), with [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) and [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-350M). Model terms are available from the maintainers, including the [LFM license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/main/LICENSE).

* [Functional Maps](https://www.lix.polytechnique.fr/Labo/Ovsjanikov.Maks/papers/obsbg_fmaps.pdf) and [Latent Functional Maps](https://arxiv.org/abs/2406.14183) provide background on operator constraints and representation alignment. The linear algebra here builds on established ideas.
* [Theseus](https://proceedings.mlr.press/v306/rinaldi26a.html) studies task update transport across widths. [Cross-Architecture Steering Transfer](https://arxiv.org/abs/2608.05164) examines interventions across language models.
* [Stitching for Neuroevolution](https://arxiv.org/abs/2403.14224), [StitchLLM](https://aclanthology.org/2025.acl-long.1305/), [Model Assembly Learning](https://arxiv.org/abs/2503.21657), [LEGO-LLM](https://aclanthology.org/2026.acl-long.2081/), [ARM](https://aclanthology.org/2026.emnlp-main.2115/) and [Sakana AI](https://arxiv.org/abs/2403.13187) motivate the architecture and search controls.
* [AI-0001](https://git.spboucher.ai/wpai0001_uqo) reports a synthetic task where grafting transferred a computed value. We have not independently reproduced that project's results. It motivates separating answer transmission from independent execution.
* [Slow Decay and Silenced Expression](https://arxiv.org/abs/2609.25721) studies repeated training across model lineages. This repository does not establish multigenerational skill inheritance.

## Trained digit classifiers

Experiment 019 uses [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), derived from the [UCI Optical Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). See also [Functional Alignment Can Mislead](https://openreview.net/pdf?id=glLqTK9En3) and [Revisiting Model Stitching in the Foundation Model Era](https://arxiv.org/abs/2603.12433) for related work on interpreting and evaluating stitching.
