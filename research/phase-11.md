Choosing hidden units separately for each edit raised the share of predictions we could certify from 43.8% to 61.0%. The guarantee covered the winning answer and all 17 scores. All 352 additional certificates came from edits to three attention heads. When we edited all four, the three rankings tied.

# Results

**21 December 2026.** A transformer learned to add two numbers modulo 17. We changed selected attention heads and asked how much of the hidden computation we needed to recover its response. A correction restores one hidden unit's missing contribution. We could spend at most 64 corrections on an edit.

A **joint certificate** means we could guarantee the winner and bound the error in each score before seeing the edited model's output. A **strict match** means those conditions actually held when we checked. For both tests, we subtract the average of the 17 scores and allow an absolute error of 0.0001 per centered score. A deferred forecast might still be accurate.

## Which units should we correct first?

The original method used one list per input for all five edits. The new method asks how much each unit could affect this particular edit. We compared both with a seeded random order over the same units. Every row below covers the same 2,040 edits on six fresh checkpoints.

| Ranking | Joint certificates | Strict matches | Mean corrections | False certificates |
| --- | ---: | ---: | ---: | ---: |
| Shared across edits | 893 | 931 | 56.99 | 0 |
| Seeded random | 866 | 944 | 57.22 | 0 |
| Per edit | **1,245** | **1,258** | **51.74** | **0** |

The per-edit order kept all 893 cases certified by the shared order and added 352, a gain of **17.3 percentage points** before rounding the rates. It used 105,550 corrections compared with 116,260 for the shared order. This saves 9.2% of counted terms. The cost of calculating the rankings and checking the bounds is separate.

[Interactive figure · How the correction budget changes coverage](../docs/phase-11.html#experiment)

## All the gains came from editing three heads

Each row represents 408 edits. Values count joint certificates at the primary setting. Head numbers start at zero.

| Heads replaced | Shared | Random | Per edit | Gain over shared |
| --- | ---: | ---: | ---: | ---: |
| 0, 1, 2 | 178 | 174 | 245 | +67 |
| 0, 1, 3 | 183 | 172 | 281 | +98 |
| 0, 2, 3 | 182 | 176 | 276 | +94 |
| 1, 2, 3 | 179 | 173 | 272 | +93 |
| All four | 171 | 171 | 171 | 0 |

**Exploratory check.** After seeing the tie, we counted units whose allowed contribution included a nonzero value. In every four-head edit, all units in the shared pool still had a possible effect. For triples, the average count fell from 71.67 shared units to between 51.91 and 57.37, depending on the triple.

Across all edits, exactly 1,245 had at most 64 units with a possible effect. These were precisely the cases the per-edit order certified. It placed all of those units first. The evidence leaves open whether ranking them by size adds value once the zero-effect units have been put last.

## Cases where the winner changed

For 1,787 edits, the edited model chose a different answer. In the remaining 253, the winner stayed the same. We assigned these groups only after revealing the outputs. No certificate failed in either group.

| Winner | Ranking | Certified | Strict matches | Mean corrections |
| --- | --- | ---: | ---: | ---: |
| Changed | Shared | 724 | 757 | 57.59 |
| Changed | Random | 707 | 772 | 57.80 |
| Changed | Per edit | 1,024 | 1,036 | 53.33 |
| Unchanged | Shared | 169 | 174 | 52.74 |
| Unchanged | Random | 159 | 172 | 53.13 |
| Unchanged | Per edit | 221 | 222 | 40.49 |

## What failed?

The per-edit order deferred 795 times. Of those forecasts, 13 met the strict target and **782 missed it**, including 19 wrong winners. With the forecasts fixed, a tighter bound could recover at most those 13 successful deferrals.

The per-edit order gained 328 strict matches and lost one compared with the shared order. The loss occurred on input **(16, 0)**, split 1713, seed 2, with heads 1, 2 and 3 edited. All three methods correctly predicted that the winner would change from 6 to 10. All deferred. The maximum score error was 0.00008799 under the shared ranking and 0.00010051 under the per-edit ranking, just outside the target. A better aggregate result can still leave an individual forecast worse.

## Variation between models

Each row covers 340 edited cases and 68 original sums. The three middle columns count joint certificates. Every model improved over the shared ranking. Ability to solve the original task varied widely.

| Split and seed | Shared | Random | Per edit | Correct sums |
| --- | ---: | ---: | ---: | ---: |
| 1712 · 0 | 257 | 253 | 298 | 60 |
| 1712 · 1 | 166 | 159 | 233 | 28 |
| 1712 · 2 | 127 | 121 | 190 | 28 |
| 1713 · 0 | 254 | 250 | 286 | 0 |
| 1713 · 1 | 2 | 0 | 70 | 66 |
| 1713 · 2 | 87 | 83 | 168 | 6 |

The model that missed every held-out sum still yielded 286 certificates. The model that solved 66 of 68 yielded just 70. This is why we measure **agreement with the model** and **arithmetic accuracy** separately.

# Methods

**Design.** The [analysis plan](https://github.com/Musteel/black-box-ai-research/blob/main/research/phase-11-plan.md) was recorded locally before training. We used the [Phase 10](phase-10.md) architecture and 6,000 AdamW steps on each split and seed. Each one-block, four-head model had 128 ReLU units, 221 training pairs and 34 held-out pairs tested in both orders. We retained all final checkpoints.

**Intervention.** Advance the first operand's two strongest Fourier components by one position. Substitute the corresponding attention outputs for each triple of heads and for all four heads. Eleven probes per input cover the original, four singles and six pairs. Their contributions and pair interactions give the initial forecast. The unedited replay had to reproduce the original model.

**Ranking.** For edit $t$ and unit $j$, let $A_{tj}$ be the larger absolute endpoint of the [Phase 10 residual interval](phase-10.md). Let $B_{cj}$ be the centered output weight for class $c$. The shared order uses the mean of $A_{tj}$ over edits times the mean of $|B_{cj}|$ over classes. The per-edit order uses

```math
s_{tj} = A_{tj} \max_c |B_{cj}|.
```

Higher values come first, with ties broken by unit index. Random keys come from NumPy PCG64 seeded by `[1100, split, fit seed]`. All methods use the positive shared-score pool. A selected member still costs one correction if its potential is zero for this particular edit.

**Stopping and checks.** Every eight positions we checked the lower bound on the winner's lead and the upper bound on the largest score error. The first must exceed 0.000000001 and the second plus that guard must be within tolerance. We stopped at the first joint pass or deferred at the cap. We fixed the forecasts for each fit before checking the edited outputs. The secondary grid covered caps 8, 16, 32, 64, 96 and 128 at tolerances 0.0001, 0.01 and 0.1. All three orders reconstructed every score in a separate full-correction pass without early stopping.

# Discussion and limitations

A second training run reproduced all six parameter sets, training histories and eight planned result tables. A separate NumPy calculation checked rankings, predictions, bounds and stopping points across 110,160 repeated case and setting rows. The largest numerical difference was below 0.00000000000055. No winner, score or joint certificate failed. These are real-arithmetic bounds checked in float64 with a guard. A proof covering floating-point rounding remains open.

The six models solved 188 of 408 held-out sums. Fits share splits, inputs recur in both orders and each input gives five related edits. The numbers describe this finite experiment. We tested one seeded random order per edit. Ranking and certification require internal access. These tests leave human understanding, runtime savings, and transfer to larger models unmeasured.

## Proposed Phase 12

Does ordering the remaining units by size help after excluding zero-effect units for each edit? Compare a magnitude ranking, a seeded shuffle and the original shared ordering restricted to that same per-edit pool. Keep an unrestricted shared control. Use fresh splits and report joint coverage, strict matches, mean corrections and false certificates separately for triples and all four heads. Test the tight target and a looser tolerance where incomplete corrections may suffice. This comparison has yet to run.

# References

[Phase 10](phase-10.md) defines the interval derivation and shared control. The [21 December review](updates.md#review-2026-12-21) discusses [Wen et al.](https://arxiv.org/abs/2612.30827) on controlled changes to arithmetic outputs and [Rafiuddin and Subah](https://arxiv.org/abs/2612.31107) on isolating the effect of feature selection. These are related studies on different tasks.

# Data and reproducibility

Run the executed notebook or [Python script](https://github.com/Musteel/black-box-ai-research/blob/main/research/run_phase11.py) with the unopened ZIP beside it. Set `CACHE = None` to retrain. The archive includes the plan, source, versions, six checkpoints, histories, split assignments, per-model and per-edit tables, audit and exploratory counts. The budget CSV includes all edits and two subsets. Use the rows marked `all` for totals. The case CSV contains one row per edit and order at the primary setting.
