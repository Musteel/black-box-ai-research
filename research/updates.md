# Review 2026-12-21

**20–21 December 2026 · 13–19 December overlap for indexing delays.** Four new submissions and one revision appeared in the 21 December arXiv listings. The manuscripts were submitted earlier. Their listing dates explain why they enter this review after the 19 December supplement. The strongest lesson for [Phase 11](phase-11.md) is to ask what a control actually rules out. Correctly forecasting a change, identifying its cause and checking the answer against ground truth are three separate tests.

## When another wrong digit helps

[Liuyuan Wen, Haotian Zhang, Wenya Wang, Wenbin Li and Yang Gao · A Wrong Turn in Addition](https://arxiv.org/abs/2612.30827) · v1 submitted 18 December · authors report ICLR 2027 acceptance

In 800 selected addition problems, Qwen3-4B-Instruct-2507 made an early error. The next digit was correct 41.5% of the time when the model read its own mistake. Supplying the right digit raised that figure to 98.38%. Even supplying a different wrong digit gave 89.63% ([Table 1](https://arxiv.org/html/2612.30827v1)). Changing the model's continuation can yield a large improvement without fixing the first error. This measures the next digit on a selected subset.

**Implication.** A random intervention can be informative in its own right. Keep all three rankings and count what each certifies. Our single-output modular addition model cannot test the paper's proposed mechanism for generating a sequence of digits.

## What does an edit-specific choice buy?

[Rifat Rafiuddin and Faria Zarin Subah · SAE-Locked LoRA](https://arxiv.org/abs/2612.31107) · v1 submitted 18 December · authors report ICLR 2027 acceptance

The authors restrict a knowledge edit to sparse features selected for that edit. On CounterFact they report a locality score of 89.5 against 63.7 for ordinary LoRA, with edit success of 99.6 against 99.8. A separate comparison holding the objective fixed gave a smaller gain of 7.5 locality points over principal components (paired 95% interval 6.7–8.3). AlphaEdit had higher locality in the [main comparison](https://arxiv.org/pdf/2612.31107).

**Implication.** The choice of control changes the claim. Phase 11 changes both which units come first and how their weights are summarized. Phase 12 would compare rankings within the same set of units that can affect the particular edit. We reconstruct model outputs here. We do not change the stored knowledge of the model.

## Can one model verify another?

[Mingyu Jin and colleagues · Glassbox for a Black Box](https://arxiv.org/abs/2612.29452) · v1 submitted 16 December · preprint

A probe read the internal activations of an open model as it processed a closed model's reasoning. Across five benchmarks the best attention-head probe achieved mean AUROC 0.824 for detecting incorrect answers, versus 0.789 for prompting the same reader as a judge. Transfer from mathematics was weaker on law and medicine. The [authors](https://arxiv.org/html/2612.29452v1) also flag optimistic single-neuron selection on held-out scores.

**Implication.** This is evidence that a reader can rank errors. The generator's internal mechanism remains unknown. In Phase 11, the analysis has access to the actual model's weights. We report its arithmetic accuracy alongside the fidelity of our reconstruction and retain even the weakest fit.

## What makes a causal explanation composable?

[Shunxing Fan and Jiji Zhang · Characterizing Constructive Causal Abstraction via Intervention Composition](https://arxiv.org/abs/2612.29649) · v1 submitted 17 December · authors report ICLR 2027 acceptance

A mathematical counterexample shows that even a low-level model without causal edges can admit high-level descriptions with very different causal graphs under a strong abstraction criterion. The authors establish conditions under which preserving the composition of interventions constrains the mapping. The [theorem](https://arxiv.org/html/2612.29649v1) depends on the allowed intervention domain.

**Implication.** Even perfect recovery of 17 outputs for five edits would leave open how two proposed high-level causes interact. Future claims should name the interventions they cover and test combinations explicitly. We have no proof of a unique causal abstraction.

## A revised account of transfer between circuits

[Nura Aljaafari, Danilo S. Carvalho and André Freitas · Towards Coherent Mechanistic Interpretability through Inductive Logic](https://arxiv.org/pdf/2605.21303) · v2 dated 18 December · revised preprint

The [May record](https://arxiv.org/abs/2605.21303) used a different title, *From Circuit Evidence to Mechanistic Theory*. The December manuscript recasts the method as learning logical rules from circuits. It compares transferred rules with random and same-layer removals across ten transformers and eleven behaviors. The authors report larger performance drops for the components their rules selected. In a separate classification test the reported performance was comparable to a graph kernel. The logical proofs concern relations between rules. Equivalent model behavior under all interventions remains unproven.

**Implication.** Keep results by checkpoint. A transferable procedure can select different units on every model. Testing whether the same mechanism recurs requires a separate transfer experiment.

## Coverage and exclusions

We searched arXiv full-text results and the [machine learning](https://arxiv.org/list/cs.LG/2026-12), [language](https://arxiv.org/list/cs.CL/2026-12) and [AI](https://arxiv.org/list/cs.AI/2026-12) listings, including replacements, and checked scholarly web results for XAI, mechanistic interpretability, causal interventions, faithful explanations, circuits and verification. Date-filtered search results included older work. We used the dated announcement lists and primary manuscripts to check inclusion, comparing arXiv identifiers without version suffixes, DOIs where available, titles and authors against the reading list and both previous updates. Cross-listings count once.

We could verify three author statements about acceptance, with no independently verified new proceedings publication or independent replication of this project's test in this search. The other two records are preprints. We could see a replacement listing for arXiv 2608.11197, but could not retrieve its manuscript to check what changed. It remains unscreened. Coverage is incomplete and the findings above are the authors' results.

**Project decision.** [The Phase 11 report](phase-11.md) separates planned results from an exploratory count of units with a possible effect. The next comparison would test whether the size of that effect helps order the units once zero-effect units have been removed.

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
