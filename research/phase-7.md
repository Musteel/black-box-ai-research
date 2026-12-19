**Can we predict which answer a ReLU network will choose and explain every score behind that choice?** The rule from Phase 6 predicted the winner in 95.2% of tests. It matched the winner and all 17 scores in just 8.7%. We recovered the missing terms by tracking which hidden units switched on or off. That calculation requires access to the model’s internals.

> [!CALLOUT]
>
> **First 15 minutes**
>
> Try `max(0, −2.5 + x + y + z)` with the switches x, y and z set to 0 or 1. Turn on one switch, then two. Predict the result for all three before you calculate it. Run the first example in the notebook to check your answer. Then compare split 1705, seed 1 in the chart below.

[Phase_7_ReLU_Gates_Lab.ipynb](../docs/files/phase-7/Phase_7_ReLU_Gates_Lab.ipynb)

**Run the experiment.** Keep the notebook and the ZIP in the same folder. Leave the ZIP closed and run the cells in order on CPU. The archive contains all 12 sets of weights, the original test plan, training histories, splits and results. To train from scratch, set `CACHE = None` in the notebook. The reference run used Python 3.12 and PyTorch 2.8.

[Phase_7_Experiment.zip](../docs/files/phase-7/Phase_7_Experiment.zip)

# What changed in Phase 7

In the [Phase 6 Attention Circuits Lab](phase-6.md), each hidden unit squared its input. Here we replace that operation with ReLU. A unit passes a positive value unchanged and returns zero otherwise. We call the on or off decision its **gate**.

**Keep the comparison fair.** We paired six original models with six ReLU models. Each used four attention heads, 128 hidden units and 6,000 training steps. We kept both data splits and all three training seeds. Each split contained 221 training inputs and 68 held-out inputs, with reversed pairs kept together.

**Change the first number.** The task is addition on a clock numbered 0 to 16. Advance the two strongest Fourier waves in the first number’s learned representation by one step. Record the four attention heads before and after the edit. To replay a group of heads, substitute their edited outputs and leave the other heads alone.

**Measure 11 settings for each held-out input.** Record the unedited scores, four single-head edits and six pairs. For each pair, subtract both single-head scores and add the baseline back. This gives the extra contribution of that pair. Add those contributions to the baseline and the individual changes for the heads you want to test.

**Predict five unseen settings.** Test each of the four triples and the full four-head edit. Compare each forecast with the model’s actual response to that same edit. A strict pass requires the same winner and an error of at most 0.0001 on every score. We center the 17 scores, or logits, by subtracting their mean before comparing them.

# How much does a correct answer tell us?

Choose a model and a group of edits. Start with **1705, seed 1**. The rule matched all 340 winners, but only 96 predictions passed the score test. Select the four-head edit to see what happens when every head changes at once.

[Interactive experiment · ReLU reconstruction across model and replay settings](../docs/phase-7.html#experiment)

**Why the answer can be misleading.** A winner only has to stay above the other 16 scores. It can stay there even if its score changes substantially. A reconstruction can also repeat the model’s mistakes. On split 1704, seed 1, the model got zero of 68 original sums right, yet the rule matched 314 of its 340 edited decisions.

## Results by method

Each row covers 2,040 tests across six models, 68 held-out inputs per model and five edits per input. The eight-unit method uses each model’s eight largest average contributions to the missing terms, selected on training inputs. The full correction uses all units. The last column shows the largest absolute error across all centered scores.

| Method | Winner matches | Strict passes | Worst error |
| --- | ---: | ---: | ---: |
| Square, 11 measurements | 2,040 | 2,040 | < 10⁻¹² |
| ReLU, 11 measurements | 1,942 | 178 | 15.898 |
| ReLU, eight units corrected | 1,949 | 183 | 15.714 |
| ReLU, all units corrected | **2,040** | **2,040** | **< 10⁻¹²** |

The model results file separates arithmetic accuracy on the original inputs from agreement after editing. Each test split contains 34 unordered pairs and their reversals. Treat the repeated measurements as descriptive comparisons.

[Phase_7_Model_Results.csv](../docs/files/phase-7/Phase_7_Model_Results.csv)

# Why the rule failed

With a square, expanding the combined head signals gives individual and pair terms. With ReLU, three changes together can activate a unit that stayed silent in all 11 measurements. In the opening exercise, every single and pair gives zero. The triple gives **0.5**. A unit that always returns zero would have given exactly the same 11 measurements.

## Trace the largest error

Open notebook section 6 and find `3 + 2` on split 1704, seed 2. The original model picked 1. With all four heads edited, the rule predicted **16** and the model chose **15**. For comparison, actually changing the first operand to 4 would give the correct sum 6. The intervention changes only two waves in its representation.

| Candidate | Forecast | Correction | Measured score |
| ---: | ---: | ---: | ---: |
| 1 | 1.7206 | −15.8981 | −14.1775 |
| 15 | −1.4012 | +13.5667 | **12.1654** |
| 16 | **16.0960** | −11.5490 | 4.5470 |

The largest score error was on candidate 1. Unit 124 contributed −0.80 of the −15.90 correction. In total, 51 units changed state between the original and the final replay. Counting the contributing singles and pairs as well raised that number to 103.

**Check intermediate steps.** In 25 failed tests the final active units were exactly the same as at the start. Some units had switched in the measurements used to make the forecast. All 61 cases with no switch anywhere in the relevant measurements or final replay passed.

**Check your result on `7 + 1`.** On split 1705, seed 1, unit 67 started at −0.1297. Editing heads 1 and 2 brought it to +0.1450. Adding head 3 took it back to −0.1278. The unit was off at both ends, yet the pair measurement included its output. Across all units the forecast still chose 8, while the score for candidate 7 was off by 1.2673.

Find these cases in the replay file. Filter for `final_switches == 0` and `pair_max > 0.0001`, then compare `any_switches` and `signed_correction`. Sort by `pair_max` from largest to smallest to find the biggest misses.

[Phase_7_ReLU_Cases.csv](../docs/files/phase-7/Phase_7_ReLU_Cases.csv)

# Reconstruct the scores from the gates

Let u₀ be one unit’s original input and tᵢ the change from editing head i alone. Set aᵢ to 0 for an original head, 1 for an edited head or a fraction to mix the two. The gate g is 1 for a positive input and 0 otherwise.

```math
u=u_0+\sum_{i=1}^{4}a_i t_i,\qquad g(u)=\mathbf{1}[u>0]
```

```math
\operatorname{ReLU}(u)=g(u_0)u+\mathbf{1}[g(u)\ne g(u_0)]\,|u|
```

First keep the original gate fixed. If the gate switches, add the magnitude of the new input. For example, an active unit that moves to −2 would give −2 with its gate fixed. Adding 2 brings it back to zero. Project the corrected units back into the model, add the signal that bypasses the hidden layer, then apply the output weights and center the 17 scores.

**Control experiment.** Forcing every gate to stay in its original state for both measurements and targets restored 2,040 of 2,040 strict passes for the old rule. This changes the network. The full correction in the table keeps the real gates free to switch.

**Broader check.** We tested 16 on/off combinations and 33 fractional mixtures on each of 408 held-out model inputs. The formula matched the winner and scores in **19,992 of 19,992** tests. The largest score error was below 0.0000000000001. A separate NumPy calculation agreed in all 84,966 checks across the full 289-input domain, including the training inputs and previously tested settings.

## Can we ignore some switches?

**Exploratory result.** Add every negative head change to u₀ to get the lowest possible input. Add every positive change to u₀ to get the highest. If the minimum is positive, the unit always passes its input. If the maximum is zero or lower, it always outputs zero.

Only **54 of 128 units on average** could switch over the full range of mixtures for a given input. The count ranged from 0 to 127. Always-active units still contribute to the linear part, and the set of possible switches depends on the input.

# What we can claim

**Established methods.** ReLU is linear within a fixed activation pattern. Replaying internal states lets us test what a model does under a specified intervention. The formula explains the computation from four known head outputs through the hidden layer to the scores in these networks.

**Open research questions.** Can a person use a short explanation to predict unfamiliar edits? Can we infer the algorithm learned by the attention heads or extend the result to deeper networks? Matching the scores alone leaves these questions open.

## Phase 7 milestone

- [ ] Reproduce 178 strict passes for the original rule on ReLU and 2,040 with all corrections.

- [ ] Explain how the triple in the opening exercise can surprise a rule that has seen every pair.

- [ ] Find a missed score with no final switch and identify which intermediate measurement changed a unit’s state.

- [ ] Ask a peer to predict four new edits in ten minutes. Record the predictions and where the explanation became difficult to follow.

**Proposed Phase 8.** Give the explanation a budget of eight units per input. Choose them using the bounds above before seeing the target scores. Compare them with the fixed eight on a new split. Report score error, incorrect winners and how often the remaining uncertainty is too large to guarantee a winner.

# Reading guide

- [Montúfar et al. · On the Number of Linear Regions of Deep Neural Networks](https://arxiv.org/abs/1402.1869) explains how activation patterns divide inputs into regions.

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) connects Fourier features with modular addition.

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042) examines how the intervention and evaluation metric affect the conclusions.

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844) explores how different algorithms can solve the same task.

[Black-Box AI Research Roadmap](roadmap.md)
