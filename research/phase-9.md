Checking the winning class after every eight corrections reduced the number of exact terms by 53.8%. Both stopping policies certified the same 1,927 of 2,040 winners. Early stopping preserved much less of the score vector.

# Results

In [Phase 8](phase-8.md) we chose eight hidden units and checked whether any remaining units could overturn the winner. Here we give a difficult edit another eight corrections each time it needs them. A correction adds back one hidden unit’s missing contribution to the predicted scores for one edit.

**The fixed budget** uses every eligible term up to the cap. **Early stopping** checks after each batch of eight. Once the forecast lead is greater than every rival’s maximum possible gain, it keeps that answer and stops. A replay that runs out of budget without a guarantee counts as a deferral. Both policies use the same input-specific ranking.

The primary comparison used a cap of 64. The fixed policy used fewer than 64 corrections on average because some inputs have fewer than 64 units with any possible effect.

| Across 2,040 edits | Early stopping | Fixed budget |
| --- | ---: | ---: |
| Exact correction terms | 48,870 | 105,780 |
| Mean terms per edit | 23.96 | 51.85 |
| Winners certified | 1,927 (94.46%) | 1,927 (94.46%) |
| Deferrals | 113 | 113 |
| False certificates | 0 | 0 |
| Winner matches including guesses | 2,016 | 2,016 |
| Winner and all scores matched | 152 (7.45%) | 1,309 (64.17%) |

A **strict match** requires the correct model winner and all 17 centered scores within 0.0001. Centering subtracts each vector’s average and preserves its winner. Early stopping certified **1,775** answers that missed this stricter test. Among the 113 deferrals, 89 guesses agreed with the edited model and 24 were wrong. Of the 1,626 edits that changed the original answer, 1,524 received a certificate.

[Interactive figure · Decision coverage and score fidelity by stopping rule](../docs/phase-9.html#experiment)

At a cap of 128, both policies certify every winner. Only the fixed policy reproduces all 17 scores on every edit. Increasing the cap cannot force the early policy to revisit a winner it has already certified.

## A stable but incorrect forecast

On split 1708, seed 2, the unedited model chose 12 for `12 + 1`. Its arithmetic was already wrong. We changed selected attention heads and asked which answer the edited model would choose. The head numbers start at zero.

| Edited heads | Terms used | Forecast | Smallest remaining lead | Action | Model |
| --- | ---: | ---: | ---: | --- | ---: |
| 0, 1, 2 | 8 | 4 | +0.811 | Certify | 4 |
| 0, 2, 3 | 32 | 7 | +1.912 | Certify | 7 |
| 0, 1, 3 | 40 | 7 | +1.598 | Certify | 7 |
| 0, 1, 2, 3 | 64 | 7 | −1.005 | Defer | 4 |

For the four-head edit, the answer stayed at 7 after every batch from 8 through 64. At 64 the lead over 4 was 1.575, but 4 could still gain up to 2.580. Subtracting gave **−1.005**. The rule deferred and the actual model chose 4. Counting repeated predictions as evidence of certainty would have failed here.

## Between-model variation

| Split and seed | Unedited sums correct / 68 | Mean early terms | Mean fixed terms | Certified / 340 |
| --- | ---: | ---: | ---: | ---: |
| 1708 · 0 | 6 | 22.66 | 48.34 | 331 |
| 1708 · 1 | 6 | 21.28 | 44.28 | 329 |
| 1708 · 2 | 4 | 34.60 | 60.68 | 287 |
| 1709 · 0 | 8 | 23.93 | 56.07 | 331 |
| 1709 · 1 | 56 | 19.76 | 55.96 | 328 |
| 1709 · 2 | 0 | 21.51 | 45.79 | 321 |

Both policies certified the same set on each model at 64. The model that failed every original sum still had 321 edited decisions we could certify. This measures faithfulness to the model. Arithmetic accuracy needs its own test.

# Methods

**Training.** Six one-block ReLU transformers learned addition modulo 17. On each of two new splits, 1708 and 1709, we held out 34 pairs in both orders and trained on 221 ordered examples. We used seeds 0, 1 and 2, four heads, 128 hidden units and 6,000 steps. Every run stayed in the analysis. Held-out arithmetic accuracy ranged from 0 to 56 correct out of 68. Splits can share pairs.

**Forecast.** We advanced the first number’s two strongest Fourier components by one step. We measured the baseline, the four single-head substitutions and the six pairs. These 11 probes predict the sum of individual effects and pair interactions. We evaluated the four triples and the all-head substitution separately for each held-out input. That gives 6 × 68 × 5 = 2,040 replays. The inputs, edits and models are related, so these counts are descriptive.

**Rank and bound.** We used the [Phase 8 residual intervals](phase-8.md) to rank units by their possible effect, averaged over the five edits. Each omitted unit has a lower and upper residual, L and U. For rival c and forecast winner w, let D be the centered output weight for c minus the weight for w. The maximum possible gain of c is bounded by the sum of the larger endpoint products over omitted units.

```math
G_c=\sum_{j\,\mathrm{omitted}}\max(D_{cj} L_j,D_{cj} U_j),\qquad s=\min_{c\ne w}(z_w-z_c-G_c).
```

**Stop or defer.** Here z is the current forecast. The rule certifies the winner when the smallest remaining lead s exceeds 0.000000001. Otherwise it adds another batch if the cap allows it. Ranking and the stop test use weights, head outputs, probes and already selected corrections. We calculated the actual five target outputs only after both policies had recorded their forecasts. The proof assumes real arithmetic. The numerical margin is a precaution against rounding.

**Checks.** An independent NumPy implementation rebuilt the edits using trigonometric projections, enumerated head subsets and recomputed the bounds using interval centers and radii. It reproduced the primary decisions and aggregate counts across ten caps and both policies. The largest discrepancy in the tested remaining leads was below 0.000000000001. Retraining in the reference CPU environment reproduced all six sets of weights.

# Discussion and limitations

**What this experiment adds.** In this model family a short explanation often settles the class while leaving large errors in the score vector. The result concerns the specified edits. We still inspect all 128 units to rank and bound them, use the full network for 11 probes and repeatedly check the margins. We counted exact correction terms per edit. Runtime savings, minimal circuits and human understanding remain untested.

# References

**Established methods.** Activation patching lets us change selected internal signals. Interval arithmetic bounds omitted contributions. Selective prediction reports when the system has enough evidence to answer. [Hadad, Katz and Bassan](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b5afe13494c825089b1e3944fdaba212-Abstract-Conference.html) study stronger guarantees over continuous regions and patches. [Anani and colleagues](https://proceedings.mlr.press/v306/anani26a.html) ask whether a circuit’s membership survives changes to the discovery dataset.

The [19 December research update](updates.md#review-2026-12-19) discusses ranking stability, prompt distributions and reconstruction quality.

# Data and reproducibility

The ZIP contains six checkpoints, the original study plan, a Python script, training logs and results. The notebook reads it directly on CPU. The setting `CACHE = None` repeats training. The archive’s `paths.csv` records each batch through 64 terms for further analysis.
