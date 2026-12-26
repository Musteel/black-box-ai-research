How much of a trained network’s computation can we omit while still predicting its response to a change? The project measures the cost of giving progressively stronger answers, from identifying the winning class to reconstructing every score.

# Research programme

**Attribution and causal tests.** [Phase 1](phase-1.md) reconstructs the scores of a four-neuron XOR network under every binary mask. [Phase 2](phase-2.md) finds a counterexample to inferring neuron behavior from feature importance. [Phase 3](phase-3.md) shows that a signal can be easy to decode and difficult to transfer by intervention.

**Transformer mechanisms.** [Phase 4](phase-4.md) tests whether modular addition depends on periodic components. [Phase 5](phase-5.md) isolates the effect of shifting those components. [Phase 6](phase-6.md) accounts for interactions between attention heads when the next layer squares its inputs.

**Verification.** [Phase 7](phase-7.md) isolates the effect of ReLU gates. [Phase 8](phase-8.md) bounds the influence of omitted units. [Phase 9](phase-9.md) tests early stopping for the winner. [Phase 10](phase-10.md) asks what changes when the guarantee also covers every score. [Phase 11](phase-11.md) tests whether the order of hidden-unit corrections improves that guarantee. [Phase 12](phase-12.md) separates the effect of excluding irrelevant corrections from the effect of sorting the rest. [Phase 13](phase-13.md) measures the contributions left out of each forecast.

# Open questions

| What researchers can test | What remains open |
| --- | --- |
| Trace activations, measure attribution and intervene on chosen components. | Which internal variables give the clearest explanation when several features share neurons? |
| Compare an extracted circuit with the model on defined cases and interventions. | How can we detect important omitted or backup pathways across unfamiliar inputs and different interventions? |
| Check every case in a small finite domain or prove a specified equivalence analytically. | How can people verify a concise explanation of a large model across its full range of behaviors? |

**Phase 11 result.** At a cap of 64, ranking units separately for each edit raised joint coverage from 893 to 1,245 of 2,040 cases. The new ranking certified exactly those edits with at most 64 units whose contribution could be nonzero. All three methods tied on edits to all four heads.

**Phase 12 result.** On fresh splits, dropping zero-effect units added 457 certificates at cap 64 and tolerance 0.0001. Sorting the remaining terms by magnitude changed no certificates. At tolerance 0.1, it added 38 and lost two. Shuffling gave more strict matches at the tight limit, even with larger typical errors on difficult cases.

**Phase 13 result.** At tolerance 0.0001 the first shuffle matched 30 of 498 difficult edits against 14 for magnitude. None of the 30 needed cancellation. At 0.1 magnitude led by 50. Shuffling gave a higher median error.

**Proposed Phase 14.** On fresh splits, test a fixed rule that shuffles only when 65–68 units might contribute. Compare it with always shuffling and always sorting by magnitude. Record lost certificates as well as paired matches, winner changes, median and worst error. The 65–68 boundary came from an exploratory analysis.

# Criteria for genuine transparency

We assess claims individually. These criteria define project tests and have no standing as a universal certification standard.

| Criterion | Evidence to require |
| --- | --- |
| Scope and coverage | Identify the checkpoint, input domain, output quantity, audience and allowed interventions. Count tested cases and list exclusions. |
| Computational fidelity | Compare actual and reconstructed scores. Report maximum absolute error and class agreement separately. A label lookup cannot explain the hidden computation. |
| Causal fidelity | Predict the sign and size of changes before intervention. Include combined removals, controls and alternative replacements. Distinguish a model intervention from a real-world causal claim. |
| Human understanding | Proposed test of whether a reader can use the rule to predict four unfamiliar cases correctly within ten minutes, without running the model. This has yet to be measured. |
| Completeness and simplicity | Account for every component or bound what was omitted. Remove one term at a time and report the worst resulting error. |
| Robustness and reproducibility | Rerun from saved settings, vary seeds and test boundary cases. Distinguish the same procedure working again from the same internal mechanism recurring. |

**Defensible conclusion for Phase 1.** The full rule reproduces this checkpoint’s scores within tolerance on every binary input under all tested on/off masks. The shorter explanation preserves the decisions on that domain. Its fractional counterexample rules out a broader claim. Human understanding remains to be tested. A claim over a continuous domain would need a separate argument, such as checking every feasible ReLU region analytically.

# Mathematical foundations

**Behavior** describes what comes out for a given input. **Attribution** divides a prediction or a change in prediction among features. **Mechanistic interpretability** asks which internal computations produce the behavior and tests that account by changing them. A local explanation covers a case or neighborhood. A global explanation must state the entire domain it claims to cover.

An inherently interpretable model, such as a small decision tree, can serve as a directly inspectable baseline. A post-hoc explanation approximates or analyzes a fitted model. The Boolean rule “the bits differ” is a perfect description of XOR, yet it says nothing about which of this network’s neurons will change the score.

| Concept | Role in these experiments |
| --- | --- |
| Boolean logic | XOR requires an interaction term, expressed as `x₁ + x₂ − 2x₁x₂` on binary inputs. |
| Matrix products | Each row of the first weight matrix defines a hidden gate. Output weights convert activations to score contributions. |
| Differentiation | Away from a ReLU threshold, local sensitivity to the first bit is the sum of `vⱼwⱼ₁` over active neurons. |
| Probability and loss | A zero binary logit corresponds to probability 0.5. Loss can improve after accuracy reaches 100%. |
| Fourier analysis | The discrete transform separates embeddings by frequency. Removing and shifting those components tests dependence. |
| Interval arithmetic | Bounding omitted terms limits the largest possible change to a score or decision margin. |

# Selected references

- [Doshi-Velez and Kim · Towards a Rigorous Science of Interpretable Machine Learning](https://arxiv.org/abs/1702.08608) (2017)

- [Rudin · Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead](https://arxiv.org/abs/1811.10154) (2019)

- [Adebayo et al. · Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) (2018)

- [Geiger et al. · Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997) (2021)

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042) (2024)

- [Elhage et al. · Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (2022)

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) (2023)

- [Sharkey et al. · Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) (2025)
