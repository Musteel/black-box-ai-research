Advancing two Fourier components shifted a transformer’s answer by one in 95 of 204 tests. Equally large edits to other components achieved 3.95% agreement. The forecast was most fragile when the original prediction was wrong.

# Results

**The model forecast** advances the model’s original answer by one, wrapping 16 to 0. **The arithmetic target** advances the true sum by one. These targets disagree whenever the model was wrong to begin with.

| Seed 0 input | Original guess | Model forecast | Arithmetic target | After the edit |
| --- | ---: | ---: | ---: | ---: |
| 9 + 7 | 16 | 0 | 0 | **0** |
| 0 + 8 | 10 | 11 | 9 | **9** |

For `9 + 7`, the forecast correctly predicted the wrap to zero. For `0 + 8`, the edited model gave the correct answer to `1 + 8`. The forecast failed because it carried the original mistake forward. Both new input pairs had appeared in training.

[Interactive figure · One-step forecasts and model responses on 204 test cases](../docs/phase-5.html#experiment)

**The difference is largest on mistakes.** The forecast matched 89 of 106 originally correct answers (84.0%) and only 6 of 98 originally wrong answers (6.1%). Among the 98 mistakes, the edit instead gave the correct new sum 60 times. Seed 1 supplied 62 of the mistakes and heavily influenced this subgroup.

**Which sums were new?** Every starting pair was held out. After the increment, 159 cases mapped to training pairs. The edited model got 129 of those 159 new sums right (81.1%). When both pairs were held out, it got 20 of 45 right (44.4%). The overall arithmetic score of 149/204 therefore includes familiar inputs.

## Matched-distance comparison

| Seed | Waves | Original sums correct | Forecast matched | Control | Advantage |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 1 and 6 | 38/68 | 30/68 (44.12%) | 5.69% | 38.43 |
| 1 | 1 and 8 | 6/68 | 5/68 (7.35%) | 3.33% | 4.02 |
| 2 | 2 and 6 | 62/68 | 60/68 (88.24%) | 2.84% | 85.39 |

**The result depends on edit size.** At full strength the selected pair beat the control for all three seeds. But matching distances enlarged some control edits by as much as 14.18 times. When we shortened both edits to the smaller natural length, the average hit rates were 6.05% and 1.05%. Seed 2 then had zero hits for either edit.

**Previously trained models.** On the six saved Phase 4 networks, forecast matches averaged 52.45% on split 1701 and 40.20% on split 1702. Their matched controls averaged 1.11% and 2.12%. The splits overlap, so these are additional checks on the same task.

## Error in the full score vector

A logit is a score assigned to one possible answer. We centered the 17 logits for each input by subtracting their mean. This preserves the winning answer and probabilities. One forecast shifted the entire vector one place around the clock. The control kept the scores unchanged.

| Seed | Mean error for one step | Mean error for no change | Worst one-step error |
| --- | ---: | ---: | ---: |
| 0 | 6.93 | 9.13 | 35.12 |
| 1 | 16.40 | 12.53 | 118.69 |
| 2 | 7.39 | 21.22 | 32.75 |

Errors are absolute differences in centered logits. The one-step forecast improved on no change for seeds 0 and 2. For seed 1, predicting no change worked better. Even the successful `9 + 7` forecast missed one score by 12.03.

**Exact reconstruction failed.** The project test required every edited choice to match and every score error to be at most 0.0001. The worst miss was 118.69. Shifting two waves helps steer the answer, but this rule leaves much of the computation unexplained.

# Methods

The comparison used a fresh split, 1703, with 221 training rows and 68 test rows. Keeping reversed pairs together left 34 distinct unordered test problems. Editing only the first operand gave different interventions for the two orders. Results from three seeds produced 204 related tests.

A one-block transformer with four attention heads, 48 coordinates per embedding and 128 squaring units trained for 6,000 steps per seed. All three final checkpoints fit every training example. We retained the final weights regardless of intermediate performance.

We decomposed the learned embeddings into a mean and eight sine–cosine components. The two frequencies with the greatest total squared magnitude across the 17 numbers formed the set K. For operand `a` we replaced these components with the corresponding values at `(a + 1) mod 17`. The other six components, mean, second operand and weights remained fixed. The resulting hybrid embedding may differ from every real number embedding.

```math
E'(a)=E(a)+\sum_{k\in K}\left[F_k((a+1)\bmod 17)-F_k(a)\right]
```

Here `E` is the learned number vector and `Fₖ` is the contribution of wave `k`. For a code check, advancing all eight waves recovered the output of a real input increment to numerical precision.

For each case, we tested all 15 pairs of the six remaining waves. We rescaled each change to move the first number vector the same distance as the selected edit. The control reports the average of those 15 outcomes. The advantage is the difference in percentage points.

# Exploratory head interventions

**Exploratory test.** We recorded the outputs of the four attention heads before and after the edit. We copied the edited output of one head into the original run, then let the rest of the model finish normally. We selected the head with the smallest training score error and compared its held-out answers with the complete two-wave edit.

| Seed | Selected head | Replay only this head | Replay the other three |
| --- | ---: | ---: | ---: |
| 0 | 3 | 16/68 | 48/68 |
| 1 | 1 | 11/68 | 40/68 |
| 2 | 2 | 16/68 | 24/68 |

Head numbers run from 0 to 3. None of the selected heads could reproduce the edit alone. The result leaves room for the heads to work together and for later layers to change their effect.

# Discussion and limitations

**Established methods** include Fourier decomposition, interventions on internal values, and testing predictions on held-out examples. Here they show that targeted edits can move the answer in a predictable direction more often than the chosen controls.

**Open question.** Can a compact rule explain when the model will preserve a mistake, correct it or produce a different one? A complete account still needs to predict downstream scores and explain why the same edit works differently across training seeds.

# References

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)

- [Geiger et al. · Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997)

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042)

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844)

# Data and reproducibility

The notebook loads the nine saved models directly from the ZIP in the same folder. The setting `CACHE = None` repeats training on CPU. The archive includes weights, splits, training histories, 9,180 control comparisons, full score vectors and the original experiment plan.

Rows with `split_seed = 1703` identify the primary test. The case table separates the original output, forecast, edited output, shifted truth and real increment. The flag `new_pair_in_train` indicates whether the new pair appeared in training.
