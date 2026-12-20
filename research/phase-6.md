No fixed pair of heads reproduced every edited decision in any of six transformers. A formula including pairwise interactions reconstructed all 19,992 tested score vectors within 0.0001. The key architectural feature was the squaring layer after attention.

# Results

We compared partial substitutions of attention heads with the complete four-head edit. Pair selection used training cases only. Agreement with the edited model is the outcome, including cases in which its arithmetic is wrong.

[Interactive figure · Attention head replay across six models](../docs/phase-6.html#experiment)

**Why the baseline matters.** On split 1704, seed 0, the selected pair matched 56 of 68 answers. Leaving every head unchanged already matched 50. Of the 18 answers that actually changed, the pair reproduced only 7. The underlying model also solved just 2 of 68 original sums correctly.

## Results on two fresh splits

Each split keeps an input and its reverse together. The 68 test rows represent 34 unordered pairs. Editing the first operand makes their two orders distinct interventions. We used the final checkpoint after 6,000 steps for every model. All six fit every training example.

| Split | Seed | Chosen pair | First alone | Second alone | Both | Both on changed answers |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1704 | 0 | H0 + H3 | 52 | 54 | 56 | 7/18 |
| 1704 | 1 | H0 + H2 | 3 | 3 | 12 | 12/68 |
| 1704 | 2 | H0 + H1 | 2 | 5 | 14 | 14/68 |
| 1705 | 0 | H0 + H2 | 23 | 25 | 47 | 40/61 |
| 1705 | 1 | H0 + H1 | 27 | 28 | 54 | 46/59 |
| 1705 | 2 | H2 + H3 | 15 | 17 | 36 | 36/67 |

The first three count columns use 68 tests each. On the primary split, the chosen pairs matched **82/204** answers (40.2%). A uniformly chosen pair averaged 39.5%. On the second split, the chosen pairs matched **137/204** (67.2%), against a random average of 43.7%. The advantage varied substantially across splits.

**The strict test.** Every choice must match and every centered score must be within 0.0001 of the full edit. The worst score error for a selected pair ranged from 14.32 to 60.26 across models. Even after checking all 16 subsets, no fixed group of fewer than four edited heads matched every choice for any model.

## A change in the leading class

Consider `0 + 2` on split 1704, seed 1. The model starts at **2**. Replaying only H0 gives 6, only H2 gives 2, and both give 6. Adding up the effects of all four heads measured separately predicts **12**. The actual edited answer is **3**.

The scores of candidates 3 and 12 explain the reversal. A logit is a score before conversion to a probability. Subtracting the average of all 17 logits keeps the winner unchanged. Higher scores win.

| Candidate | Original score | Sum of four changes | Before interactions | Interaction correction | Final score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | −22.948 | +38.338 | 15.390 | −1.665 | **13.725** |
| 12 | −9.258 | +26.567 | 17.309 | −16.347 | **0.962** |

Before the correction, 12 leads by 1.92. The interactions reduce its score far more than they reduce the score for 3. After the correction, 3 leads by 12.76. Across all six models, leaving out these terms changed **136 of 408** predictions for the complete edit.

# Methods

We repeated the [Phase 5](phase-5.md) edit, advancing the two strongest Fourier components of the first operand by one step. The second operand and model weights remained fixed. We saved all four head outputs immediately before mixing in both the original and the edited run.

For a subset replay, the selected heads supplied their edited vectors. All remaining heads retained the original vectors. We measured class agreement and error across 17 centered scores. For each model we selected the pair with the smallest mean absolute score error on 221 training examples. The same procedure independently selected a single head and a triple.

## Pairwise interactions

The four heads work in parallel. The next layer mixes their outputs and squares the result. Squaring two contributions together gives a term that disappears when the heads are measured separately.

```math
(x+y)^2=x^2+y^2+2xy
```

For a whole head, let `aᵢ` be its edit strength. Zero keeps its original output, one uses the edited output, and one half takes their midpoint. For each input, the network’s 17 centered scores follow this rule.

```math
z(a)=z(0)+\sum_{i=0}^3(a_iL_i+a_i^2Q_i)+\sum_{i<j}a_i a_j C_{ij}
```

`Lᵢ` and `Qᵢ` capture the linear and squared effects of one change. The six `Cᵢⱼ` terms capture products between changes. Each term contains 17 numbers, one per output. Section 4 of the notebook derives them directly from the learned weights and the original and edited head vectors.

## Binary and fractional replays

The original response, four singles and six pairs provided 11 measurements per input. The interaction of two heads is their paired score vector minus both single vectors plus the original. Four triples and the full edit remained unseen. Binary switches obey `a² = a`, which breaks down at intermediate strengths. Four additional single-head measurements at half strength separate the linear and squared effects.

| Test | Matching decisions | Largest score error |
| --- | ---: | ---: |
| 11 measurements predicting the five unseen binary settings | 2,040/2,040 | Below 0.0001 |
| Same rule with all four heads halfway | 318/408 | 16.38 |
| 15 measurements with all four heads halfway | 408/408 | Below 0.0001 |
| Formula from weights across all 49 settings | 19,992/19,992 | Below 0.0001 |

The 49 settings include all 16 binary choices, one midpoint and 32 reproducible random mixtures. These are repeated measurements on 408 model-input cases. The largest error for the weight-based formula was about 8.53 × 10⁻¹⁴. The measurement-based rules need new measurements for each input.

# Discussion and limitations

**Reconstructed computation.** A separate NumPy calculation started from token vectors and trained weights, computed the attention heads and expanded the score formula. It matched every prediction for all 289 ordered inputs in all six models, both before and after the edit. That covers 3,468 predictions, including training examples.

**Remaining questions.** The formula accounts for how these heads combine in a one-block transformer with a squaring layer and dropout disabled. It still uses the learned weights. We have yet to explain why particular heads learned their roles, why some models barely generalize or whether a person can use the explanation reliably.

**Established methods** include activation patching, held-out evaluation and expanding a quadratic expression. The results here concern these trained models and this edit. Other nonlinearities and deeper networks may require different explanations.

# References

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042)

- [Conmy et al. · Towards Automated Circuit Discovery for Mechanistic Interpretability](https://arxiv.org/abs/2304.14997)

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844)

# Data and reproducibility

The CPU notebook loads six checkpoints from the unopened ZIP in the same directory. The setting `CACHE = None` repeats training. The archive includes the original test plan, both splits, training histories, case-level predictions, coefficients and numerical checks.

**Data guide.** The seed table has one row per model. The replay table has all 16 head subsets for each model. `matches` counts agreement with the complete edit. `changed_matches` restricts the count to decisions the edit changed. `max_error` is the largest absolute centered-logit error.
