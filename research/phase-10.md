**We could guarantee the winning answer in 1,767 of 2,040 edits. Requiring all 17 scores to agree within 0.0001 cut that number to 787.** At the planned cap of 64, the stronger stopping rule saved just 0.32% of the corrections used by a fixed budget. It issued no false certificates.

> [!CALLOUT]
>
> **Try this in five minutes**
>
> Start with 64 corrections. Relax the tolerance from 0.0001 to 0.1. Then return to 0.0001 and raise the cap to 96. Which change certifies more edits? In section 5 of the notebook, see why two forecasts with secure winners were both deferred even though one was accurate.

[Interactive experiment · How much can we guarantee about all 17 scores?](../docs/phase-10.html#experiment)

# What counts as a successful explanation?

The model assigns a score, or logit, to each possible answer from 0 to 16. The largest score wins. We subtract the average score from all 17 so a common shift cannot change our verdict. The **tolerance** is the largest absolute error we allow in any one of these centered scores.

A **certificate** is a guarantee calculated before seeing the edited model’s scores. A **strict match** is what we observe after revealing them. It requires the same winner and every score within tolerance. The model can be wrong about arithmetic and the explanation can still match it perfectly.

In [Phase 9](phase-9.md), we stopped as soon as the winner was safe. Here we ask whether we can save work while guaranteeing the scores as well. A correction restores the missing contribution of one hidden unit for one edit.

## The primary comparison

All policies used the same rankings, the same held-out edits and the same cap of 64. We judged them all by the same joint criterion, including the policy that stops on the winner alone.

| Stopping rule | Mean corrections | Winner certified | Both certified | Strict matches |
| --- | ---: | ---: | ---: | ---: |
| Fixed budget | 56.44 | 1,767 | 787 | 842 |
| Winner alone | 31.75 | 1,767 | 20 | 143 |
| Winner and scores | 56.26 | 1,767 | 787 | 842 |

The fixed and joint policies certified the same 787 edits. The joint policy used 114,767 terms versus 115,140 fixed, saving 373. Both skip units whose bounds show zero potential. The winner alone was predicted correctly 1,973 times under each policy. An accurate guess and an advance guarantee answer different questions.

[Phase_10_Budget_Results.csv](../docs/files/phase-10/Phase_10_Budget_Results.csv)

# Why did 1,253 edits get deferred?

Only **55** of those forecasts met the strict target after we revealed the model outputs. In the other **1,198** the forecast itself missed the target. Tightening the bound alone could recover at most those 55 with the current forecasts. Of the 1,198 misses, 67 predicted the wrong winner.

Both examples below use split 1710, seed 0 and heads 0, 1 and 2. Both used 64 corrections and cleared the winner test.

| Input | Forecast and actual winner | Bound on score error | Observed maximum error | Decision |
| --- | ---: | ---: | ---: | --- |
| (0, 2) | 3 | 0.020385 | 0.020385 | Defer, real miss |
| (1, 10) | 15 | 1.036644 | Under 0.000000000001 | Defer, accurate forecast |

In the first case, the leading class still had over 9.65 points of guaranteed margin. Its scores missed the tolerance by a factor of about 204. In the second, the range allowed by the omitted units was wide, but their realized effect was negligible.

[Phase_10_Replay_Cases.csv](../docs/files/phase-10/Phase_10_Replay_Cases.csv)

## Where the rule worked

Each model contributed 68 original inputs and five edits per input. The first three result columns below refer to edited behavior. The final column measures ordinary addition modulo 17 before any edit.

| Split and seed | Both certified / 340 | Deferred | Mean terms | Correct sums / 68 |
| --- | ---: | ---: | ---: | ---: |
| 1710 · 0 | 178 | 162 | 54.15 | 0 |
| 1710 · 1 | 268 | 72 | 40.21 | 2 |
| 1710 · 2 | 115 | 225 | 59.52 | 0 |
| 1711 · 0 | 44 | 296 | 62.89 | 20 |
| 1711 · 1 | 117 | 223 | 59.94 | 0 |
| 1711 · 2 | 65 | 275 | 60.84 | 16 |

| Heads edited | Both certified / 408 | Deferred | Mean terms | Strict matches |
| --- | ---: | ---: | ---: | ---: |
| 0, 1, 2 | 159 | 249 | 56.11 | 171 |
| 0, 1, 3 | 163 | 245 | 56.26 | 176 |
| 0, 2, 3 | 159 | 249 | 56.25 | 172 |
| 1, 2, 3 | 158 | 250 | 56.22 | 174 |
| All four | 148 | 260 | 56.44 | 149 |

As an exploratory check, the winner changed in 1,768 edits. The joint rule certified 586 of those and 201 of the 272 edits that retained the winner. An unchanged winner can still hide changes to the scores. These groups differ in several ways, so this comparison cannot explain the cause of the gap.

At cap 64, relaxing the tolerance to 0.01 certified 814 edits and relaxing it to 0.1 certified 968. Keeping 0.0001 and raising the cap to 96 certified 1,673. At 128 all 2,040 passed, using 71.25 terms on average versus 71.79 fixed. This is close to paying for every eligible correction.

# Reproduce the test

[Phase_10_Score_Lab.ipynb](../docs/files/phase-10/Phase_10_Score_Lab.ipynb)

[Phase_10_Experiment.zip](../docs/files/phase-10/Phase_10_Experiment.zip)

Keep the ZIP closed beside the notebook and run the cells in order on CPU. For a standalone replay, copy `run_phase10.py` from the archive beside the ZIP and run `python run_phase10.py`. Set `CACHE = None` to retrain. The archive includes the plan recorded before training, split assignments, six checkpoints, training histories, per-model and per-edit tables, and an audit log.

1. **Train six models.** For split seeds 1710 and 1711, hold out 34 pairs in both orders. Fit each one-block, four-head transformer on 221 ordered examples for 6,000 steps with seeds 0, 1 and 2. Retain every model. No accuracy filter or checkpoint selection.
2. **Make the edit.** Advance the first operand’s two strongest Fourier components by one step. Substitute the corresponding edited head outputs for each group of three and for all four heads. Check the original replay against the direct network output.
3. **Keep the targets hidden.** Fit a pairwise forecast using 11 probes per input, covering the baseline, four single edits and six pairs. Rank the 128 ReLU units by the mean of their largest absolute residual endpoints across the five targets times their mean absolute centered output weight. All policies share this input-specific order.
4. **Stop on the planned rule.** Check every eight positions, skipping terms with zero potential. Fixed continues to the cap. The winner rule stops when all rivals are ruled out. The joint rule also requires the score bound below. Report caps 8, 16, 32, 64, 96 and 128 at tolerances 0.1, 0.01 and 0.0001. Defer at the cap if either condition is unresolved.
5. **Reveal and audit.** Only after fixing the forecasts, evaluate all five targets. Log matches and every false guarantee. Require complete reconstruction at the full fixed budget. Independently recompute the inputs, rankings, bounds and first passing batches with NumPy.

## How the bound works

Remove the linear part of each ReLU at the original input. Its remaining hinge is nonnegative. Dropping every negative signed step from the edit gives an upper bound on this hinge. Subtract the pair forecast for the hinge from both endpoints to get the omitted residual interval $[L_j,U_j]$ for unit $j$. For an already corrected unit set both endpoints to zero.

For centered output weight $B_{cj}$, bound the missing contribution to class $c$ by choosing the smaller and larger products separately, then summing over units.

```math
l_c=\sum_j\min(B_{cj}L_j,B_{cj}U_j)
```

```math
u_c=\sum_j\max(B_{cj}L_j,B_{cj}U_j)
```

Let $R=\max_c\max(|l_c|,|u_c|)$. The score test requires $R+10^{-9}$ to be at most the tolerance. For the winner test use each rival’s weights minus the winner’s weights. Require the forecast lead over each rival to exceed its maximum possible gain by more than $10^{-9}$. This second test protects close decisions.

**Checks and limits.** A repeat training run reproduced all six parameter sets and the result tables. Across 110,160 policy, budget and tolerance rows, an independent NumPy implementation matched the stops and the largest numerical discrepancy in checked values was under $4.2\times10^{-13}$. No winner, score or joint certificate failed. These are sufficient bounds in real arithmetic with float64 checks and a numerical guard. Rigorous floating-point verification remains open.

The six models got only **38 of 408** unedited sums right. Inputs, edits and settings repeat, so the 2,040 edits are dependent. Term counts exclude probes, ranking, bound calculations and audit work. They say little about runtime. The method requires access to weights and activations. It explains a specified intervention in these small models and leaves open whether people understand the computation or whether it transfers to a larger network.

## Phase 10 milestone

- [ ] Reproduce 787 joint certificates, 1,253 deferrals and zero false certificates at 64.
- [ ] Explain why 55 deferrals could pass after reveal.
- [ ] Find a case with a guaranteed winner and an error above 0.0001.
- [ ] Compare the effect of 96 corrections with that of relaxing the tolerance to 0.1.

**Proposed Phase 11.** Can a ranking specific to each edit prevent the actual score misses? Rank by the largest absolute endpoint for that edit times the largest absolute centered output weight. Compare against the shared ranking and a seeded random order on fresh splits. Keep the same stopping rule, caps and tolerances. Compare joint coverage, strict matches, mean corrections and false certificates, separating edits that change the winner. This comparison has yet to run.

[19 December research supplement](updates.md#phase-10-supplement) · [Research roadmap](roadmap.md)
