# Review 2026-12-19

**20 November–19 December 2026.** This first review covers 30 days of new work on circuit discovery, causal interventions and explanation fidelity. Three papers suggest different ways to test what happens when an explanation appears to work. The results below come from the authors’ studies. [Phase 9](phase-9.md) uses separate synthetic experiments.

## Does the choice of prompts change the conclusion?

[Liu, Lu and Heng · CircuitPERTURB](https://arxiv.org/abs/2612.20402) · 13 December 2026 · arXiv preprint

A head that matters most on one mix of prompts can lose that position on another. The authors check whether claims about component importance hold across prompt mixes allowed by aggregate logs. Their method can withhold an answer when the evidence is insufficient. A guarantee depends on the allowed mixes and on the comparison being made.

**Project implication.** Keep the head edits separate. As an exploratory check at cap 64, Phase 9 certified 372 of 408 all-head edits and 395 of 408 edits involving heads 1, 2 and 3. Giving those groups different weights would change the pooled rate. This comparison concerns model decisions, a different target from component importance.

## Can we rank units without a single corrupted example?

[Zhang, Zhao, Min and Chen · Beyond Patching](https://arxiv.org/abs/2611.30939) · 23 November 2026 · arXiv preprint

The authors use gradients across paraphrases to identify shared directions and rank units. They compare the method with patching approaches on twelve circuit-discovery tasks in two language models. Recovering familiar components on those tasks leaves open whether the same ranking predicts unfamiliar interventions.

**Project implication.** Compare a ranking learned from repeated formulations with the current bound-based ranking. Freeze both rankings before checking unseen edits and use the same correction budgets. This is a proposed control.

## What does a good reconstruction leave out?

[Ngo and Nguyen · Matryoshka Transcoders and Hierarchy Misalignment](https://arxiv.org/abs/2612.21282) · 14 December 2026 · arXiv manuscript reporting acceptance at NeurIPS 2026

A transcoder predicts a feed-forward layer’s outputs from its inputs. In experiments on Gemma-2-2B, a nested feature hierarchy did not consistently preserve the expected advantage in separating broad features from narrower ones. The loss function influenced which features the hierarchy favored. Transfer to other architectures remains an open question.

**Project implication.** A convincing reconstruction on one measure can hide failures on another. Phase 10 should test both the winning label and the whole score vector. Even a perfect score reconstruction would leave the meaning of individual features open.

## What to test next

[Phase 9](phase-9.md) shows that the winner can be secure long before all scores are reconstructed. The next experiment will test whether a tolerance on every score can be guaranteed while still saving corrections. Report the result by model and edit type, including failed cases. The [reading list](../docs/papers.html) includes related work on formal verification and circuit stability.
