**Can eight neurons explain a decision?** Choosing up to eight units for each input let us certify the model’s winner in **831 of 2,040 edits**. A fixed list certified 667. When we counted every prediction, even the uncertain ones, the input-specific list made three more mistakes. Its clearest advantage was knowing when the other units could no longer change the winner.

> [!CALLOUT]
>
> **First 15 minutes**
>
> Start with `2 + 14` in notebook section 5. For each edit, subtract the rival’s maximum possible gain from the forecast lead. Predict which winners are safe before running `inspect_replays(reveal=True)`. Then try `compare(16)` in section 6.

[Phase_8_Eight_Unit_Lab.ipynb](../docs/files/phase-8/Phase_8_Eight_Unit_Lab.ipynb)

**Run the lab.** Save the notebook and ZIP together. Keep the ZIP closed and run the cells in order on CPU. The archive includes six trained models, the test plan, a standalone Python script and the complete results. Set `CACHE = None` to repeat training. The notebook generates the data locally.

[Phase_8_Experiment.zip](../docs/files/phase-8/Phase_8_Experiment.zip)

# Three ways to judge an explanation

**A match** means the forecast chose the same answer as the edited model. Compare with the model even when it makes a mistake in arithmetic.

**A certified winner** means that even the largest allowed contribution from omitted units cannot put any of the other 16 answers ahead. When the bound is too loose to decide, the method **defers**. A deferred forecast might still be right.

**A strict pass** means the winner matches and all 17 scores are within 0.0001 of the model’s scores. We subtract the average score from each set of 17 before comparing them. This preserves the winner.

## How the correction budget changes the result

Choose the maximum number of corrections and a selection method. Compare the share of winners that matched with the share we could certify and the share that passed the score test. Start at eight and try 64.

[Interactive experiment · Winner agreement, certification and score accuracy by correction budget](../docs/phase-8.html#experiment)

At a cap of 64, the input-specific method certified **1,921 winners**. Only **965** forecasts matched both the winner and every score. At the maximum cap of 128, it passed all 2,040 strict tests. A cap of eight was too small for a complete reconstruction.

## Results at eight corrections

Each row covers the same 2,040 replays. The first row uses the uncorrected rule. A wrong winner is a mismatch with the model, including cases flagged as uncertain. Mean error is the average absolute difference across all 17 centered scores.

| Selection | Wrong winners | Certified | Strict passes | Mean error |
| --- | ---: | ---: | ---: | ---: |
| No corrections | 120 | 616 | 61 | 0.5185 |
| Fixed | **110** | 667 | 62 | 0.4600 |
| Random eligible | 117 | 702 | 84 | 0.4658 |
| Dynamic | 113 | **831** | **86** | **0.4529** |

**Where the methods disagree.** Compared with the fixed list, the dynamic list corrected 16 mistakes and introduced 19. It certified more winners on all six models. It made seven more winner errors on split 1706 and four fewer on split 1707. These repeated tests share models, inputs and reversed pairs, so the counts describe these runs.

**What deferral caught.** All 831 dynamic certificates agreed with the edited model. Of the 1,209 deferred cases, 1,096 forecasts matched and 113 missed. Among the 1,769 edits that actually changed the original answer, the method certified 637.

Use the results file to compare all nine budgets. In the notebook, `compare(8)` returns the main comparison and `compare(0)` shows the original rule.

[Phase_8_Budget_Results.csv](../docs/files/phase-8/Phase_8_Budget_Results.csv)

# One input and three outcomes

On split 1706, seed 0, the model originally chose 16 for `2 + 14`. The dynamic method selected units **18, 53, 57, 96, 56, 124, 49 and 77**. Keep the same list and change only which attention heads receive their edited outputs. The head numbers start at zero.

| Heads | Lead | Possible gain | Forecast | Model | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 0, 1, 2 | 11.5514 | 11.3296 | 0 | 0 | Certify |
| 0, 1, 3 | 0.0102 | 4.5847 | 14 | 12 | Defer |
| 0, 2, 3 | 2.1558 | 4.9181 | 0 | 0 | Defer |

**Subtract the possible gain from the lead.** With heads 0, 1 and 2, the tightest remaining lead was about 0.22 points. The winner was safe even though one score missed by 0.1395. With heads 0, 1 and 3, candidate 12 could erase a lead of just 0.0102. The model chose 12 and the forecast missed. In the third row the forecast matched, but the bound was inconclusive.

Filter the cases file to `split_seed == 1706`, `seed == 0`, `a == 2` and `b == 14` to see all five edits. Check `dynamic_slack` before revealing `actual`. A value above 0.000000001 passes the numerical margin check.

[Phase_8_Replay_Cases.csv](../docs/files/phase-8/Phase_8_Replay_Cases.csv)

# How we chose the eight units

We used the same four-head ReLU transformer and 6,000 training steps as the [Phase 7 ReLU Gates Lab](phase-7.md). We trained six new models on two fresh splits, 1706 and 1707, with seeds 0, 1 and 2. Each model saw 221 ordered pairs and held out 34 pairs in both orders. The task was addition modulo 17.

**Measure the edit.** Advance the first number’s two strongest Fourier waves by one step. Record the original response, four single-head edits and six pairs. These 11 measurements give a forecast based on individual effects and pair interactions. Test the four triples and the full edit on each of the 68 held-out inputs per model.

**Choose one list per input before seeing the five target responses.** The fixed list uses training examples to identify the eight units with the largest average effect on the missing terms. The dynamic list ranks each unit by how much its omitted correction could affect the scores. The random control samples eligible units without replacement in one reproducible order per input.

**What the budget counts.** Only the selected units get their exact nonlinear corrections added to the forecast. Ranking and certification still inspect all 128 units, internal head signals and learned weights. The 11 measurements still use the full network. This experiment measured the number of correction terms, leaving computational speed and human understanding untested.

## How to bound an omitted correction

For one unit, choose the sign so that its correction is positive when the unit crosses zero. The sign is +1 if the unit starts off and −1 if it starts on. Multiply the original input and each head’s change by that sign to get b and dᵢ. For the edited heads S, dropping negative changes gives an upper bound U. Let p be the correction predicted by the 11 measurements and e the missing part.

```math
U=\max\left(0,b+\sum_{i\in S}\max(0,d_i)\right),\qquad -p\le e\le U-p.
```

Rank by the larger absolute endpoint, averaged across the five edits and multiplied by the unit’s average absolute output weight. For each rival, multiply both endpoints by its output weight minus the winner’s weight for that unit. Add the larger product from each omitted unit. This bounds the rival’s possible gain. Check all 16 rivals and keep the smallest remaining lead.

**Verification.** A separate NumPy calculation reconstructed both eight-unit forecasts, checked the bounds by enumerating the head combinations and reproduced every certificate. Retraining in the reference environment reproduced all six sets of weights. The argument assumes real arithmetic. The numerical margin is a precaution against rounding.

# What this tells us about transparency

**Established tools.** Activation patching tests how internal changes affect a prediction. Interval bounds can establish that a particular decision is stable under specified uncertainty. Reporting coverage alongside errors makes the cost of deferring visible.

**Our finding.** The ranking rule improved how often we could establish the winner. It left most score vectors unexplained. On split 1707, seed 2, the model got zero of 68 original test sums right, yet accounted for 72 of the 86 strict passes with dynamic selection. A faithful explanation can reproduce faulty reasoning.

**Open question.** Can a person use the short list to anticipate unfamiliar edits? Can we identify a smaller sufficient set without inspecting the full hidden layer? This study does not establish that the eight units form a minimal circuit.

## Phase 8 milestone

- [ ] Reproduce 831 certified winners with zero false certificates and 1,209 deferrals at a cap of eight.

- [ ] Explain one case where a certified winner still fails the score test.

- [ ] Find a deferred case where the forecast matches and a deferred case where it misses.

- [ ] Compare the two splits before making a claim about a better ranking.

**[Continue to Phase 9](phase-9.md).** Start with eight corrections and add more only when the winner is uncertain. On a new split, compare this stopping rule with fixed budgets. Track average corrections, coverage, deferrals and false certificates without consulting the target scores to decide when to stop.

# Reading guide

- [Gowal et al. · On the Effectiveness of Interval Bound Propagation](https://arxiv.org/abs/1810.12715) gives background on conservative bounds in neural networks.

- [Geifman and El-Yaniv · Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) motivates measuring how often a system declines to decide.

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) connects Fourier features with modular addition.

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042) examines how the intervention and evaluation metric shape a conclusion.

[Black-Box AI Research Roadmap](roadmap.md)
