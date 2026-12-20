An input-specific list of up to eight hidden units certified 831 of 2,040 edited decisions. A fixed list certified 667. The input-specific approach made three more winner errors overall, even as it increased the number of predictions that could be guaranteed.

# Results

**A match** means the forecast chose the same answer as the edited model. This definition includes cases where the edited model makes an arithmetic error.

**A certified winner** means that even the largest allowed contribution from omitted units cannot put any of the other 16 answers ahead. When the bound is too loose to decide, the method **defers**. A deferred forecast might still be right.

**A strict pass** means the winner matches and all 17 scores are within 0.0001 of the model’s scores. We subtract the average score from each set of 17 before comparing them. This preserves the winner.

## Eight corrections per input

Each row covers the same 2,040 replays. The first row uses the uncorrected rule. A wrong winner is a mismatch with the model, including cases flagged as uncertain. Mean error is the average absolute difference across all 17 centered scores.

| Selection | Wrong winners | Certified | Strict passes | Mean error |
| --- | ---: | ---: | ---: | ---: |
| No corrections | 120 | 616 | 61 | 0.5185 |
| Fixed | **110** | 667 | 62 | 0.4600 |
| Random eligible | 117 | 702 | 84 | 0.4658 |
| Dynamic | 113 | **831** | **86** | **0.4529** |

**Where the methods disagree.** Compared with the fixed list, the dynamic list corrected 16 mistakes and introduced 19. It certified more winners on all six models. It made seven more winner errors on split 1706 and four fewer on split 1707. These repeated tests share models, inputs and reversed pairs, so the counts describe these runs.

**What deferral caught.** All 831 dynamic certificates agreed with the edited model. Of the 1,209 deferred cases, 1,096 forecasts matched and 113 missed. Among the 1,769 edits that actually changed the original answer, the method certified 637.

[Interactive figure · Winner agreement, certification and score accuracy by correction budget](../docs/phase-8.html#experiment)

At a cap of 64, the input-specific method certified **1,921 winners**. Only **965** forecasts matched both the winner and every score. At the maximum cap of 128, it passed all 2,040 strict tests. A cap of eight was too small for a complete reconstruction.

## Three edits of the same input

On split 1706, seed 0, the model originally chose 16 for `2 + 14`. The dynamic method selected units **18, 53, 57, 96, 56, 124, 49 and 77**. Only the subset of edited heads varied across these three replays. The head numbers start at zero.

| Heads | Lead | Possible gain | Forecast | Model | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 0, 1, 2 | 11.5514 | 11.3296 | 0 | 0 | Certify |
| 0, 1, 3 | 0.0102 | 4.5847 | 14 | 12 | Defer |
| 0, 2, 3 | 2.1558 | 4.9181 | 0 | 0 | Defer |

**Remaining lead.** With heads 0, 1 and 2, the tightest remaining lead was about 0.22 points. The winner was safe even though one score missed by 0.1395. With heads 0, 1 and 3, candidate 12 could erase a lead of just 0.0102. The model chose 12 and the forecast missed. In the third row the forecast matched, but the bound was inconclusive.

# Methods

We used the same four-head ReLU transformer and 6,000 training steps as [Phase 7](phase-7.md). We trained six new models on two fresh splits, 1706 and 1707, with seeds 0, 1 and 2. Each model saw 221 ordered pairs and held out 34 pairs in both orders. The task was addition modulo 17.

We advanced the two strongest Fourier components of the first operand by one step. The original response, four single-head substitutions and six pairs defined a forecast that included individual effects and pair interactions. The four triples and the full edit were held out for testing on 68 inputs per model.

**Selection before observing the five targets.** The fixed list uses training examples to identify the eight units with the largest average effect on the missing terms. The dynamic list ranks each unit by how much its omitted correction could affect the scores. The random control samples eligible units without replacement in one reproducible order per input.

**What the budget counts.** Only the selected units get their exact nonlinear corrections added to the forecast. Ranking and certification still inspect all 128 units, internal head signals and learned weights. The 11 measurements still use the full network. This experiment measured the number of correction terms, leaving computational speed and human understanding untested.

## Bounding an omitted correction

For each unit we chose the sign so that its correction is positive when the unit crosses zero. The sign is +1 if the unit starts off and −1 if it starts on. Multiply the original input and each head’s change by that sign to get b and dᵢ. For the edited heads S, dropping negative changes gives an upper bound U. Let p be the correction predicted by the 11 measurements and e the missing part.

```math
U=\max\left(0,b+\sum_{i\in S}\max(0,d_i)\right),\qquad -p\le e\le U-p.
```

The ranking uses the larger absolute endpoint, averaged across the five edits and multiplied by the unit’s average absolute output weight. For each rival, multiply both endpoints by its output weight minus the winner’s weight for that unit. Add the larger product from each omitted unit. This bounds the rival’s possible gain. The smallest remaining lead over all 16 rivals must exceed 0.000000001.

**Verification.** A separate NumPy calculation reconstructed both eight-unit forecasts, checked the bounds by enumerating the head combinations and reproduced every certificate. Retraining in the reference environment reproduced all six sets of weights. The argument assumes real arithmetic. The numerical margin is a precaution against rounding.

# Discussion and limitations

**Established tools.** Activation patching tests how internal changes affect a prediction. Interval bounds can establish that a particular decision is stable under specified uncertainty. Reporting coverage alongside errors makes the cost of deferring visible.

**Our finding.** The ranking rule improved how often we could establish the winner. It left most score vectors unexplained. On split 1707, seed 2, the model got zero of 68 original test sums right, yet accounted for 72 of the 86 strict passes with dynamic selection. A faithful explanation can reproduce faulty reasoning.

**Open question.** Can a person use the short list to anticipate unfamiliar edits? Can we identify a smaller sufficient set without inspecting the full hidden layer? This study does not establish that the eight units form a minimal circuit.

# References

- [Gowal et al. · On the Effectiveness of Interval Bound Propagation](https://arxiv.org/abs/1810.12715)

- [Geifman and El-Yaniv · Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042)

# Data and reproducibility

The CPU notebook reads the unopened ZIP from its working directory. It includes six trained models, the test plan, a standalone Python script and the complete results. The setting `CACHE = None` triggers retraining. The budget table reports nine caps. The case table records the margin, forecast and observed class for individual edits.
