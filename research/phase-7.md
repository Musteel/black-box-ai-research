Replacing the squaring layer with ReLU split two measures of fidelity. The pairwise forecast matched 95.2% of winning decisions but reproduced every score in only 8.7% of tests. Accounting for changes in which hidden units were active closed the gap.

# Results

We compared the same 11-measurement rule on models with squaring and ReLU activations. A strict pass required agreement on the winner and an absolute error of at most 0.0001 on each of 17 centered scores.

Each row covers 2,040 tests across six models, 68 held-out inputs per model and five edits per input. The eight-unit method uses each model’s eight largest average contributions to the missing terms, selected on training inputs. The full correction uses all units. The last column shows the largest absolute error across all centered scores.

| Method | Winner matches | Strict passes | Worst error |
| --- | ---: | ---: | ---: |
| Square, 11 measurements | 2,040 | 2,040 | < 10⁻¹² |
| ReLU, 11 measurements | 1,942 | 178 | 15.898 |
| ReLU, eight units corrected | 1,949 | 183 | 15.714 |
| ReLU, all units corrected | **2,040** | **2,040** | **< 10⁻¹²** |

The model results file separates arithmetic accuracy on the original inputs from agreement after editing. Each test split contains 34 unordered pairs and their reversals. Repeated measurements on the same pairs make these comparisons descriptive.

[Interactive figure · ReLU reconstruction across model and replay settings](../docs/phase-7.html#experiment)

**Why the answer can be misleading.** A winner only has to stay above the other 16 scores. It can stay there even if its score changes substantially. A reconstruction can also repeat the model’s mistakes. On split 1704, seed 1, the model got zero of 68 original sums right, yet the rule matched 314 of its 340 edited decisions.

## Error decomposition

With a square, expanding the combined head signals gives individual and pair terms. With ReLU, three changes together can activate a unit that stayed silent in all 11 measurements. For the unit `max(0, −2.5 + x + y + z)` with binary head switches, the baseline, singles and pairs all give zero. The triple gives **0.5**. A unit that always returns zero would have given exactly the same 11 measurements.

The largest discrepancy occurred for `3 + 2` on split 1704, seed 2. The original model picked 1. With all four heads edited, the rule predicted **16** and the model chose **15**. For comparison, actually changing the first operand to 4 would give the correct sum 6. The intervention changes only two waves in its representation.

| Candidate | Forecast | Correction | Measured score |
| ---: | ---: | ---: | ---: |
| 1 | 1.7206 | −15.8981 | −14.1775 |
| 15 | −1.4012 | +13.5667 | **12.1654** |
| 16 | **16.0960** | −11.5490 | 4.5470 |

The largest score error was on candidate 1. Unit 124 contributed −0.80 of the −15.90 correction. In total, 51 units changed state between the original and the final replay. Counting the contributing singles and pairs as well raised that number to 103.

**Intermediate switches.** In 25 failed tests the final active units were exactly the same as at the start. Some units had switched in the measurements used to make the forecast. All 61 cases with no switch anywhere in the relevant measurements or final replay passed.

**An intermediate reversal on `7 + 1`.** On split 1705, seed 1, unit 67 started at −0.1297. Editing heads 1 and 2 brought it to +0.1450. Adding head 3 took it back to −0.1278. The unit was off at both ends, yet the pair measurement included its output. Across all units the forecast still chose 8, while the score for candidate 7 was off by 1.2673.

# Methods

In [Phase 6](phase-6.md), each hidden unit squared its input. Here we replace that operation with ReLU. A unit passes a positive value unchanged and returns zero otherwise. We call the on or off decision its **gate**.

**Matched architectures.** We paired six original models with six ReLU models. Each used four attention heads, 128 hidden units and 6,000 training steps. We kept both data splits and all three training seeds. Each split contained 221 training inputs and 68 held-out inputs, with reversed pairs kept together.

We advanced the two strongest Fourier components of the first operand by one step in addition modulo 17. Each edit replaced a subset of the four original head outputs with their edited vectors. The baseline, four singles and six pairs gave 11 measurements per held-out input. Subtracting both singles from each paired response and adding back the baseline isolated the pair interaction.

The four triples and the four-head edit remained unseen until evaluation. We subtracted the mean of the 17 scores in each response before measuring the largest discrepancy.

## Gate correction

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

## Potentially active gates

For each unit, adding all negative head changes to its original input gives the minimum possible value. Adding all positive changes gives the maximum. A positive minimum guarantees activation throughout the interval. A nonpositive maximum guarantees inactivity.

Only **54 of 128 units on average** could switch over the full range of mixtures for a given input. The count ranged from 0 to 127. Always-active units still contribute to the linear part, and the set of possible switches depends on the input.

# Discussion and limitations

**Established methods.** ReLU is linear within a fixed activation pattern. Replaying internal states lets us test what a model does under a specified intervention. The formula explains the computation from four known head outputs through the hidden layer to the scores in these networks.

**Open research questions.** Can a person use a short explanation to predict unfamiliar edits? Can we infer the algorithm learned by the attention heads or extend the result to deeper networks? Matching the scores alone leaves these questions open.

# References

- [Montúfar et al. · On the Number of Linear Regions of Deep Neural Networks](https://arxiv.org/abs/1402.1869)

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042)

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844)

# Data and reproducibility

The reference environment used Python 3.12 and PyTorch 2.8 on CPU. The notebook reads the unopened ZIP from its working directory. It contains all 12 sets of weights, the original test plan, training histories, splits and results. The setting `CACHE = None` triggers retraining.
