# Phase 10 supplement

**19 December 2026 · Search window 20 November–19 December 2026.** The previous review already covered today. A second search of arXiv and scholarly web results found two additional papers within the same 30 days. Neither is known to have appeared since the first search. We checked titles, authors, versions and arXiv identifiers against the reading list and earlier review. We found no verified new independent replication of the Phase 10 test.

We looked for work on mechanistic interpretability, circuit discovery, XAI, causal interventions, faithful explanations and verification. The results below come from the authors’ studies. The project tests a different model and task.

## Does the replay itself work?

[Soroosh Tayebi Arasteh, Andreas Maier and Daniel Truhn · CRISP](https://arxiv.org/abs/2612.29399) · 17 December 2026 · arXiv v1. The authors report acceptance at ICLR 2027. We reviewed the manuscript.

At a short answer budget of 128 tokens, replaying an unmodified reasoning trace failed the authors’ validity check for 30 of 135 model and benchmark pairs. Another 26 failed the test of whether the intervention changed the recoverable answer. All 22 replay failures retested at 4,096 tokens passed the replay check. The setup itself can change what an experiment appears to show.

**What changes here?** Check that the unedited replay reproduces the model before interpreting a head substitution. Then report whether the winner actually changed. In [Phase 10](phase-10.md) all original replays passed. The joint rule certified 586 of 1,768 edits that changed the winner and 201 of 272 that preserved it. This exploratory comparison of hidden activations does not replicate the reasoning-trace study or establish semantic validity.

## What survives when we show only a few features?

[Bill Kay, Bhaskarjit Sarmah and Stefano Pasquali · A Two-Axis Evaluation Metric for Trustworthiness in Sparse Autoencoders for Mechanistic Interpretability](https://arxiv.org/abs/2612.18644) · 11 December 2026 · arXiv v1 preprint

A sparse autoencoder encodes a model activation using a small number of active features. The authors compared how well the full code reconstructed the activation with how well the features shown to a reader preserved a particular concept. In one example, reconstruction looked ordinary while the four displayed features carried about as much decodable information about that concept as four random features. The loss varied by concept.

**What changes here?** Evaluate the short explanation on its own. Forecasting a winner, recovering all scores and showing a meaningful concept are three separate claims. Phase 10 tested the first two. A seeded random ranking is a proposed Phase 11 control. Even perfect score recovery leaves the concept question open.

## Decision for the next experiment

At the primary setting, 1,198 of 1,253 deferrals missed the empirical target. Better bounds alone have limited room to help at the current forecasts. [The Phase 10 report proposes Phase 11](phase-10.md). It will test which units we choose to correct. The earlier review below records the starting point for Phase 10.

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
