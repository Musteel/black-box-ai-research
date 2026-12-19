**Can two attention heads reproduce what all four do together?** No fixed pair reproduced every edited answer in any of the six models. We could, however, reconstruct all 17 output scores to numerical precision by accounting for the individual head changes and the six ways they interact in the model’s squaring layer.

> [!CALLOUT]
>
> **First 15 minutes**
>
> Start with split 1704 and seed 0. Compare the selected pair on all test cases and then on cases where the edit changed the answer. Explain why 56 matches can be misleading. Next, try the calculation for `0 + 2` in section 6 of the notebook.

[Phase_6_Attention_Circuits_Lab.ipynb](../docs/files/phase-6/Phase_6_Attention_Circuits_Lab.ipynb)

# What counts as a match?

Phase 5 changed the model’s internal representation of the first number in an addition problem. We repeat that edit here. On a clock numbered 0 to 16, advance the two strongest repeating patterns in the first number’s learned vector by one step. Leave the other number and all model weights alone.

**Record two runs.** Each attention head returns a vector. Save the four vectors from the original run and the four from the edited run, just before the network combines them. The edited model’s answer is the target, even when it gets the arithmetic wrong.

**Replay a subset.** Copy the edited vectors for the chosen heads into the original run. Keep the remaining heads at their original values. Run the rest of the model normally. Count how often the resulting answer matches the full edit and measure the errors across all 17 scores.

**Choose the pair before testing.** For each model, compare the six possible pairs on 221 training examples. Freeze the pair with the smallest mean absolute score error. Use the same procedure separately for a single head and a triple. The selected groups can differ.

## Which heads reproduce the edited answer?

Choose a model and switch between **All cases** and **Changed answers**. The second view keeps only examples where the complete edit changed the original answer. H0 through H3 are head indices within one model. The same index may serve a different purpose in another model.

[Interactive experiment · Attention head replay across six models](../docs/phase-6.html#experiment)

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

[Phase_6_Seed_Results.csv](../docs/files/phase-6/Phase_6_Seed_Results.csv)

**The strict test.** Every choice must match and every centered score must be within 0.0001 of the full edit. The worst score error for a selected pair ranged from 14.32 to 60.26 across models. Even after checking all 16 subsets, no fixed group of fewer than four edited heads matched every choice for any model.

# Why the winning answer changed

Take `0 + 2` on split 1704, seed 1. The model starts at **2**. Replaying only H0 gives 6, only H2 gives 2, and both give 6. Adding up the effects of all four heads measured separately predicts **12**. The actual edited answer is **3**.

To see why, look at the scores for candidates 3 and 12. A logit is a score before conversion to a probability. Subtracting the average of all 17 logits keeps the winner unchanged. Higher scores win.

| Candidate | Original score | Sum of four changes | Before interactions | Interaction correction | Final score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | −22.948 | +38.338 | 15.390 | −1.665 | **13.725** |
| 12 | −9.258 | +26.567 | 17.309 | −16.347 | **0.962** |

Before the correction, 12 leads by 1.92. The interactions reduce its score far more than they reduce the score for 3. After the correction, 3 leads by 12.76. Across all six models, leaving out these terms changed **136 of 408** predictions for the complete edit.

## Where the interaction comes from

The four heads work in parallel. The next layer mixes their outputs and squares the result. Squaring two contributions together gives a term that disappears if you only measure each one separately.

```math
(x+y)^2=x^2+y^2+2xy
```

For a whole head, let `aᵢ` be its edit strength. Zero keeps its original output, one uses the edited output, and one half takes their midpoint. For each input, the network’s 17 centered scores follow this rule.

```math
z(a)=z(0)+\sum_{i=0}^3(a_iL_i+a_i^2Q_i)+\sum_{i<j}a_i a_j C_{ij}
```

`Lᵢ` and `Qᵢ` capture the linear and squared effects of one change. The six `Cᵢⱼ` terms capture products between changes. Each term contains 17 numbers, one per output. Section 4 of the notebook derives them directly from the learned weights and the original and edited head vectors.

## Can we predict combinations we never measured?

**Start with 11 measurements per input.** Record the original scores, the four single-head replays and all six pair replays. The interaction for heads `i` and `j` is the pair’s score vector minus both single vectors plus the original. This leaves four triples and the full four-head replay for testing.

**Try a harder case.** For binary switches, squaring a switch gives the same value. At half strength, 0.5 squared is 0.25. Measuring each head alone at half strength separates these effects. This adds four measurements, bringing the total to 15 per input.

| Test | Matching decisions | Largest score error |
| --- | ---: | ---: |
| 11 measurements predicting the five unseen binary settings | 2,040/2,040 | Below 0.0001 |
| Same rule with all four heads halfway | 318/408 | 16.38 |
| 15 measurements with all four heads halfway | 408/408 | Below 0.0001 |
| Formula from weights across all 49 settings | 19,992/19,992 | Below 0.0001 |

The 49 settings include all 16 binary choices, one midpoint and 32 reproducible random mixtures. These are repeated measurements on 408 model-input cases. The largest error for the weight-based formula was about 8.53 × 10⁻¹⁴. The measurement-based rules need new measurements for each input.

# What is now transparent?

**Reconstructed computation.** A separate NumPy calculation started from token vectors and trained weights, computed the attention heads and expanded the score formula. It matched every prediction for all 289 ordered inputs in all six models, both before and after the edit. That covers 3,468 predictions, including training examples.

**Remaining questions.** The formula accounts for how these heads combine in a one-block transformer with a squaring layer and dropout disabled. It still uses the learned weights. We have yet to explain why particular heads learned their roles, why some models barely generalize or whether a person can use the explanation reliably.

**Established methods** include activation patching, held-out evaluation and expanding a quadratic expression. The results here concern these trained models and this edit. Other nonlinearities and deeper networks may require different explanations.

## Reproduce the experiment

Run the notebook with the ZIP beside it. Leave the ZIP closed to load the six checkpoints, or set `CACHE = None` to train again on CPU. The archive includes the original test plan, both splits, training histories, case-level predictions, coefficients and numerical checks.

[Phase_6_Experiment.zip](../docs/files/phase-6/Phase_6_Experiment.zip)

**Data guide.** The seed table has one row per model. The replay table has all 16 head subsets for each model. `matches` counts agreement with the complete edit. `changed_matches` restricts the count to decisions the edit changed. `max_error` is the largest absolute centered-logit error.

[Phase_6_Head_Replays.csv](../docs/files/phase-6/Phase_6_Head_Replays.csv)

## Research log

- [ ] Recalculate the score for candidate 3 by hand. Explain why adding four effects gives the wrong winner.

- [ ] Find a case where leaving out interactions preserves the winning class but changes its score. Use `cases.csv` in the archive.

- [ ] Give a peer four examples with the original scores, individual effects and interaction terms. Record whether they can predict all four winners in ten minutes. This human test is still open.

- [ ] For the next experiment, replace the square with ReLU. Fit the 11-measurement rule again and test the unseen triples and full edit. Check whether changes in which hidden units are active explain the largest errors.

## Research papers

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217). Compare their evidence for a modular addition algorithm with the narrower task of reconstructing output scores.

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042). Consider how the intervention and evaluation metric change a conclusion.

- [Conmy et al. · Towards Automated Circuit Discovery for Mechanistic Interpretability](https://arxiv.org/abs/2304.14997). Explore how to search for small circuits when checking every subset becomes impractical.

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844). Ask how different models can learn different procedures for the same arithmetic task.
