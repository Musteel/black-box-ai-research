Shuffling hidden units produced 30 near-perfect forecasts on 498 difficult edits, compared with 14 when we ranked units by their maximum possible impact. None of those 30 successes required cancellation. The shuffle sometimes captured every contribution that mattered, yet it also produced larger typical and worst errors.

# Results

**26 December 2026.** A prediction can be accurate for two quite different reasons. The parts we left out may have done very little. Or a positive contribution may have hidden a large negative one. [Phase 12](phase-12.md) raised this question when random selection unexpectedly produced more close matches. We tested the two explanations on fresh training splits.

We changed three or four attention heads in six small transformers. A forecast starts from measurements of single heads and pairs. Each correction adds the missing effect of one hidden unit. We could afford 64 corrections. For **498 of 2,040 edits** more than 64 units might contribute. Those edits form the difficult set.

## When the shuffle worked

A **strict match** requires the forecast to give the same answer as the edited model and to come within 0.0001 of each of its 17 centered scores. The table counts edits. Each error is the largest absolute discrepancy among the 17 scores.

| Order | Same answer | Strict matches | Median error | Worst error |
| --- | ---: | ---: | ---: | ---: |
| Filtered | 483 / 498 | 16 / 498 | 0.19528 | 4.56049 |
| Magnitude | 485 / 498 | 14 / 498 | 0.17501 | 4.37339 |
| First shuffle | 482 / 498 | 30 / 498 | 0.26002 | 5.81057 |

The first shuffle and magnitude both passed 12 edits. The shuffle gained **18** and lost **2**. In 15 of the 18 gains the omitted contributions were numerically silent. In the other three their absolute values added up to less than the tolerance for every score. Across all 30 shuffle successes, the corresponding counts were 18 and 12. Even if all omitted contributions to a given score had pointed the same way, their combined size would still have passed the score test.

All five shuffles yielded more strict matches than magnitude, ranging from 27 to 40. None of these matches needed cancellation to pass at 0.0001. All five shuffles also had larger median errors than magnitude. A count of very close matches would hide that tradeoff.

[Interactive figure · When does a match depend on cancellation?](../docs/phase-13.html#experiment)

## A case where cancellation mattered

Raising the tolerance changed the answer. At 0.01, four of the first shuffle’s 83 difficult matches needed cancellation. In one, a single omitted effect exceeded the limit.

**Input (4, 0), split 1717, fit seed 2, heads 0, 1 and 2.** For score 11, the largest omitted contribution had size 0.013586. Together the omitted contributions had absolute sizes totaling 0.035844. Their signs reduced the final discrepancy to 0.008672. The largest error across all scores was 0.009477. Both the forecast and the edited model chose class 5. The prospective error bound was 3.00318, far too wide to certify this outcome.

| Allowed error | Filtered matches | Magnitude matches | Shuffle matches | Shuffle matches needing cancellation |
| --- | ---: | ---: | ---: | ---: |
| 0.0001 | 16 | 14 | 30 | 0 |
| 0.01 | 83 | 84 | 83 | 4 |
| 0.1 | 199 | 215 | 165 | 14 |

All rows use the same 498 difficult edits and the same frozen forecasts. At 0.1, the shuffle gained 15 matches and lost 65 against magnitude. The choice of error limit reverses the comparison.

## Which successes could we predict in advance?

At the tight limit, all three orders certified the same 1,542 of 2,040 edits. These were precisely the cases where every eligible unit fit in the budget. The other 498 edits produced **zero certificates** at that limit. Counting the observed matches across the full sample gives 1,558 for filtered, 1,556 for magnitude and 1,572 for the first shuffle. There were no false certificates across the tested orders and limits.

On difficult edits involving three heads, the first shuffle matched 28 of 327 against 13 for magnitude. With all four heads changed it matched 2 of 171 against 1. Across the six fits the paired differences were −1, +5, +3, +1, 0 and +8 in split and seed order. The advantage varied substantially by checkpoint.

## How often could a random selection cover every material term?

Once we reveal the effects, a simple sampling calculation predicts **20.93** complete selections on average per shuffle. The five observed counts were 18, 26, 20, 19 and 15. This calculation asks whether every unit with an effect above 0.000000001 was selected. A strict match can still occur after missing one of those units.

**Exploratory result.** We split the difficult cases by the number of eligible units after inspecting the data. Where just one to four units had to be left out, the first shuffle produced 21 matches in 104 edits against five for magnitude. Both methods matched nine of the other 394 edits. This accounts for the entire net gain of 16 for the first shuffle. The other shuffles also gained matches outside that band. The boundary needs a fresh test.

# Methods

We fixed the [analysis plan](https://github.com/Musteel/black-box-ai-research/blob/main/research/phase-13-plan.md) locally before training. Each split (1716 and 1717) held out 34 pairs of residues in both orders, leaving 221 training inputs. We fit seeds 0, 1 and 2 for 6,000 AdamW steps each. All models used one block, four attention heads and 128 ReLU units. We kept every fit. The task was addition modulo 17.

**Intervention and controls.** Advance the first operand’s two strongest Fourier components by one step. Replace the outputs of each triple of heads, then all four. Use the original, four singles and six pairs as probes. All orders exclude terms with zero upper bound on absolute impact. Filtered preserves the shared priority across edits. Magnitude orders by the largest possible effect on any score for this edit. Random orders use NumPy PCG64 seeded with the prefix 1300 through 1304, split and fit seed. The first is primary. Ties use unit index.

**Stopping and reveal.** Apply 64 corrections or exhaust the eligible pool, whichever comes first. We disabled early stopping so every tolerance evaluates identical forecasts. For each fit we froze the selected units, predictions and bounds for all seven orders before evaluating the five target outputs. The [Phase 10](phase-10.md) certificate requires a lower bound above 0.000000001 on the winner’s margin and a maximum score error bound plus that guard within tolerance.

**After the reveal.** For each omitted unit $j$ and class $c$, let $d_{jc}$ be its signed correction to the centered score. We recorded three quantities.

```math
E=\max_c\left|\sum_j d_{jc}\right|,\qquad A=\max_c\sum_j |d_{jc}|,\qquad L=\max_{j,c}|d_{jc}|.
```

We checked $E$ against the actual prediction error. For a strict match at tolerance $t$, classify the omitted effects in this order.

| Class | Test | Interpretation |
| --- | --- | --- |
| Silent | $A \le 10^{-9}$ | Negligible even before combining signs |
| Small | $10^{-9} < A \le t$ | Within the score budget even without offsetting signs |
| Mixed | $L \le t < A$ | Small effects needed opposing signs to pass |
| Large | $L > t$ | At least one effect exceeded the limit on its own |

For $m$ material units among $n>64$ eligible ones, a uniform sample covers all $m$ with probability $\binom{n-m}{64-m}/\binom{n}{64}$ if $m \le 64$, and zero otherwise. We sum these probabilities across edits. This uses the realized effects, which are unavailable when choosing the units.

**Checks.** Constructed examples exercised all four diagnoses and both kinds of mismatch. An initial NumPy check stopped on a matrix shape error. We restored the edit and input axes and reran the checks without changing the models or protocol. A separate calculation using trigonometric components and all head subsets verified the selections, scores, bounds and omitted effects for 14,280 forecasts. The largest numerical difference was below $2.51 \times 10^{-13}$. The unedited and full-correction replays passed. A second training run reproduced all six parameter sets, histories and seven planned tables.

# Discussion and limitations

These results explain the shuffle’s close matches on two fresh splits. They do not determine what happened on the original Phase 12 inputs. Some effects may offset each other even when cancellation is unnecessary for passing. The numerical guard handles small roundoff in our tests. It provides no formal proof about floating-point behavior.

The models answered **98 of 408** unedited sums correctly. One fit scored zero. Predicting an edited model can reproduce its mistakes. The inputs and head sets overlap, the model is small and the procedure needs internal access. We have no evidence here of a speedup, human understanding or complete transparency.

## Proposed Phase 14

Does the number of eligible units predict when shuffling helps? Fix the 65–68 and 69-or-more groups before fitting on fresh splits. Compare a rule that shuffles only in the first group with always sorting and always shuffling. Use the same cap and paired strict matches, then report median and worst error, winner changes and lost certificates. Never use the revealed number of material units to select the order. This experiment has not run.

# References

The [26 December review](updates.md#review-2026-12-26) discusses [Khemais](https://arxiv.org/abs/2612.31863) on the limits of patch-based diagnosis and [Farooq](https://arxiv.org/abs/2612.31878) on matching controls. Neither paper tested our shuffle procedure. [Phase 12](phase-12.md) supplies the original observation and ranking definitions.

# Data and reproducibility

Run the [standalone script](https://github.com/Musteel/black-box-ai-research/blob/main/research/run_phase13.py) or notebook with the unopened experiment ZIP in the working directory. Set `CACHE = None` to retrain. The archive includes the executed notebook, weights, split assignments, histories, the protocol, code and eight tables. The notebook cells ran in order in IPython because a separate Jupyter kernel could not open sockets. All eight output tables matched the script.

In the two summary CSVs, use `all` for full totals. The groups overlap. The archive’s `cases.csv` records predictions at the tight limit. Its `scores.csv` gives all 17 score decompositions for difficult matches at 0.1, including stricter matches. Filter by the error column E for the tighter limits. The README defines the columns.
