At a budget of 64 hidden units, filtering out units that could not affect an edit raised coverage from 636 to 1,093 of 2,040 edits. Sorting the remaining units by their maximum possible effect added no certificates at the tight error limit. At a looser limit it added 36 on balance.

# Results

**25 December 2026.** [Phase 11](phase-11.md) showed that choosing hidden units separately for each intervention helped reconstruct the response of a small transformer. That choice changed two things at once. It moved units with no possible contribution to the end of the list and gave priority to the largest remaining effects. Which change mattered?

We changed three or four attention heads in a network trained to add two numbers modulo 17. A correction restores one hidden unit’s missing contribution to the forecast. A **certificate** guarantees the same winner and a bound on the error in each of the 17 scores before inspecting the edited output. A **strict match** is an observed success after inspection. Both use scores centered by subtracting their mean.

## Filtering accounts for the tight result

The **shared** ranking uses one list for all five edits to a given input. **Filtered** keeps that order and skips units whose contribution is bounded at zero for this particular edit. **Magnitude** sorts the filtered units by the largest effect they could have on any score. **Shuffle** randomly orders the same filtered units using a fixed seed.

| Order at tolerance 0.0001 | Certified / 2,040 | Strict matches | Mean corrections | False certificates |
| --- | ---: | ---: | ---: | ---: |
| Shared | 636 | 709 | 59.324 | 0 |
| Filtered | 1,093 | 1,108 | 52.983 | 0 |
| Magnitude | 1,093 | 1,107 | 52.982 | 0 |
| Shuffle | 1,093 | 1,141 | 52.984 | 0 |

Filtering preserved all 636 existing certificates and added **457**. Coverage rose from 31.2% to 53.6%. All three filtered orders certified exactly the same edits. Those were the 1,093 cases with at most 64 potentially contributing units. No order certified any of the 947 cases with more than 64.

The tie is specific to the endpoint and budget. At 32 corrections, magnitude certified 251 cases and filtered certified 250 at the same tolerance. At 128 every order certified all 2,040 edits.

[Interactive figure · Separate the effect of filtering from the effect of sorting](../docs/phase-12.html#experiment)

## Ordering matters at a looser tolerance

Allowing up to 0.1 error per centered score gives partial reconstructions a better chance to pass. The winner must still be correct. These numbers use the same models, inputs and cap of 64.

| Order at tolerance 0.1 | Certified / 2,040 | Strict matches | Mean corrections | Certified with over 64 possible units |
| --- | ---: | ---: | ---: | ---: |
| Shared | 840 | 1,225 | 58.065 | 70 |
| Filtered | 1,206 | 1,399 | 52.414 | 113 |
| Magnitude | 1,242 | 1,422 | 51.995 | 149 |
| Shuffle | 1,101 | 1,370 | 52.962 | 8 |

Magnitude gained 38 certificates and lost two relative to filtered. That is a net gain of 36, or 1.8 percentage points. The advantage was positive for each fit. At the intermediate tolerance of 0.01, magnitude certified 1,125 cases against 1,112 for filtered.

### Two cases that went the other way

Both losses occurred on edits to three heads. All four policies predicted the correct winner and met the 0.1 target on inspection in both cases. The interval for the magnitude order was too wide to certify either forecast.

| Split, seed and input | Edited heads | Filtered bound | Magnitude bound | Magnitude error observed |
| --- | --- | ---: | ---: | ---: |
| 1714 · 1 · (9, 6) | 0, 1, 3 | 0.08989 | 0.10757 | 0.00165 |
| 1715 · 2 · (8, 1) | 0, 1, 2 | 0.08596 | 0.11171 | 0.06837 |

In the first case, a unit-by-unit priority rule produced a smaller observed error than the filtered order’s 0.00194, yet left a larger bound on the combined error.

## Three heads versus four

Each cell gives **certificates / strict matches / mean corrections**. Head indices start at zero. The triple group combines all four possible choices of three heads.

| Tolerance and group | Shared | Filtered | Magnitude | Shuffle |
| --- | ---: | ---: | ---: | ---: |
| 0.0001 · triples (1,632) | 518 / 591 / 59.27 | 975 / 990 / 51.34 | 975 / 989 / 51.34 | 975 / 1,017 / 51.34 |
| 0.0001 · four (408) | 118 / 118 / 59.55 | 118 / 118 / 59.55 | 118 / 118 / 59.55 | 118 / 124 / 59.55 |
| 0.1 · triples (1,632) | 693 / 1,056 / 57.81 | 1,059 / 1,230 / 50.75 | 1,093 / 1,249 / 50.23 | 983 / 1,224 / 51.32 |
| 0.1 · four (408) | 147 / 169 / 59.07 | 147 / 169 / 59.07 | 149 / 173 / 59.04 | 118 / 146 / 59.53 |

At the tight limit, all 457 gains from filtering came from the triples. At 0.1, the 36 additional certificates from sorting split into 34 for triples and two for all four heads. No false winner, score or joint certificate appeared in either group at any tested setting.

## Why the random control deserves a closer look

All five shuffles certified 1,093 cases at the tight limit. They produced **1,132–1,141 strict matches**, more than either deterministic filtered order. At 0.1, their certificate counts varied from 1,098 to 1,102, below magnitude’s 1,242.

**Exploratory check.** Among the 947 cases with more than 64 possible units, the first shuffle met the tight target 48 times against 14 for magnitude. Yet its median maximum score error was 0.3355 against 0.2434 for magnitude. Passing a small threshold more often can coexist with a larger typical error. We have yet to identify what produced these unusually accurate random forecasts.

# Methods

**Fixed design.** We recorded the [analysis plan](https://github.com/Musteel/black-box-ai-research/blob/main/research/phase-12-plan.md) locally before training. Each split (1714 and 1715) has 221 training inputs and 34 held-out pairs tested in both orders. We used seeds 0, 1 and 2, training each one-block, four-head transformer with 128 ReLU units for 6,000 AdamW steps. We retained all six models.

**Reconstruction.** Advance the first operand’s two strongest Fourier components by one step, then replace the selected head outputs. We use eleven probes per input covering the baseline, four singles and six pairs. For each of five target edits we start with the pairwise forecast. The [Phase 10 interval calculation](phase-10.md) bounds each hidden unit’s missing contribution. We verified the unedited replay and locked each fit’s forecasts before revealing its edited outputs.

**Selection.** Let $A_{tj}$ denote the larger absolute residual endpoint for unit $j$ and edit $t$, and $B_{cj}$ the centered output weight for class $c$. The shared priority $S$ and per-edit maximum $M$ are

```math
S_j = \operatorname{mean}_t(A_{tj})\operatorname{mean}_c(|B_{cj}|), \qquad M_{tj}=A_{tj}\max_c |B_{cj}|.
```

Shared uses units with positive $S$. The other three orders use positive $M$ for the current edit. This removes terms proved to have zero contribution under the interval calculation. A positive bound still permits the realized contribution to be zero. Ties use unit index. NumPy PCG64 uses the seed sequence `[1200, split, fit seed]` for the first shuffle and prefixes 1201–1204 for the sensitivity checks.

**Stopping.** Check every eight positions. Stop when the lower bound on the winning margin exceeds 0.000000001 and the maximum score error bound plus that guard is within tolerance. Defer at the cap otherwise. We tested caps 8, 16, 32, 64, 96 and 128 at tolerances 0.0001, 0.01 and 0.1. Every order also had to reconstruct every score in a full pass without stopping.

**Independent checks.** A second training run reproduced all six parameter sets, training histories and ten result tables. A separate NumPy calculation checked rankings, predictions, intervals and stopping decisions for 293,760 case and setting rows across eight orders, including four extra shuffles. The largest numerical discrepancy was below $3.3\times10^{-13}$. These are real-arithmetic bounds checked in float64 with a guard. A proof covering rounding remains open.

# Discussion and limitations

Filtering had the largest effect at the primary setting. It used 108,085 correction terms against 121,021 for shared. Sorting by magnitude then saved only two additional terms across the entire sample. This count excludes probes, sorting and interval calculations. We did not measure execution speed.

The models answered **160 of 408** unedited sums correctly. Two fits missed every held-out sum. A reconstruction can faithfully reproduce those mistakes. The six checkpoints, repeated inputs and overlapping interventions limit generalization. The method requires access to weights and activations. It does not show that a person understands the computation.

## Proposed Phase 13

Why did shuffling yield more strict matches on difficult edits? On fresh splits, compare the filtered, magnitude and seeded random orders at cap 64. Freeze the forecasts, then classify very small errors according to whether omitted contributions were individually negligible or larger terms canceled. Report the sum of absolute contributions, the absolute value of their sum, the strict match rate and the median and worst error. Keep these after-the-fact diagnostics separate from certification. The test has yet to run.

# References

The [25 December review](updates.md#review-2026-12-25) connects [Arenas et al.](https://arxiv.org/abs/2612.40833) on relevance and cancellation, [Zhao](https://arxiv.org/abs/2612.31652) on the scope of a guarantee after filtering and [Chawla et al.](https://arxiv.org/abs/2612.35760) on interactions between selected components. These studies test different systems.

# Data and reproducibility

Run the executed notebook or [Python script](https://github.com/Musteel/black-box-ai-research/blob/main/research/run_phase12.py) beside the unopened ZIP. Set `CACHE = None` to retrain. The archive includes the plan, versions, code, CPU weights, split assignments, histories, per-fit results, shuffle sensitivity and numerical audit. The case CSV contains both cap-64 comparisons. Pair rows within each tolerance by split, seed, input and edited heads. The budget and paired tables include all edits and two subsets. Use only `all` for totals.
