**Can you change a model’s answer by exactly one?** We advanced two repeating patterns inside a transformer trained to add on a 17-position clock. Its answer moved by one in **95 of 204 tests (46.57%)**. Equally large edits to other patterns did so 3.95% of the time. The clearest limit appeared when the model started with a wrong answer.

> [!CALLOUT]
>
> **First 15 minutes**
>
> Seed 0 guessed that `0 + 8 = 10`. If you advance the first number by one inside the model, would you expect 11 or 9? Write down your reason, then check the two examples below. Open sections 4 and 5 of the notebook to see every output score.

[Phase_5_Fourier_Steering_Lab.ipynb](../docs/files/phase-5/Phase_5_Fourier_Steering_Lab.ipynb)

# Two predictions for the same edit

Phase 4 showed that removing strong waves could damage accuracy. Phase 5 asks a harder question. If we advance two of those waves by one clock step, can we predict the new answer and the scores of all 17 choices?

**The model forecast** advances the model’s original answer by one, wrapping 16 to 0. **The arithmetic target** advances the true sum by one. These targets disagree whenever the model was wrong to begin with.

| Seed 0 input | Original guess | Model forecast | Arithmetic target | After the edit |
| --- | ---: | ---: | ---: | ---: |
| 9 + 7 | 16 | 0 | 0 | **0** |
| 0 + 8 | 10 | 11 | 9 | **9** |

For `9 + 7`, the forecast correctly predicted the wrap to zero. For `0 + 8`, the edited model gave the correct answer to `1 + 8`. The forecast failed because it carried the original mistake forward. Both new input pairs had appeared in training.

## Explore the 204 tests

Start with all three seeds. Switch from **Originally correct** to **Originally wrong**. The first bar measures agreement with the model forecast. The controls use the same forecast. The last two bars compare the edited answer with the new sum and with the model’s response to changing the actual input.

[Interactive experiment · One-step forecasts and model responses on 204 test cases](../docs/phase-5.html#experiment)

**The difference is largest on mistakes.** The forecast matched 89 of 106 originally correct answers (84.0%) and only 6 of 98 originally wrong answers (6.1%). Among the 98 mistakes, the edit instead gave the correct new sum 60 times. Seed 1 supplied 62 of the mistakes, so compare seeds individually too.

**Which sums were new?** Every starting pair was held out. After the increment, 159 cases mapped to training pairs. The edited model got 129 of those 159 new sums right (81.1%). When both pairs were held out, it got 20 of 45 right (44.4%). The overall arithmetic score of 149/204 therefore includes familiar inputs.

# How to change one internal representation

**Use a fresh split.** Split 1703 contains 221 training rows and 68 test rows. Each pair stays with its reverse, leaving 34 distinct unordered test problems. We edit only the first operand, so the two orders give different interventions. Across three seeds this produces 204 tests on related cases.

**Keep the Phase 4 model.** Train a one-block transformer with four attention heads, 48 coordinates per number vector and 128 hidden units with a squaring activation. Use 6,000 steps for each seed. Keep the final weights even if another checkpoint scored better. All three models fit every training example.

**Select two waves.** The discrete Fourier transform separates the learned number vectors into a mean and eight sine–cosine components. Rank those components by their total squared size across the 17 numbers, without using the test results. Call the two strongest frequencies K.

**Advance only those components.** For the first input `a`, replace the selected parts of its vector with their values at `(a + 1) mod 17`. Leave the other six waves, mean, second operand and weights fixed. The resulting hybrid vector may never occur for a real number.

```math
E'(a)=E(a)+\sum_{k\in K}\left[F_k((a+1)\bmod 17)-F_k(a)\right]
```

Here `E` is the learned number vector and `Fₖ` is the contribution of wave `k`. For a code check, advancing all eight waves recovered the output of a real input increment to numerical precision.

## Compare equal changes

For each case, try all 15 pairs of the six remaining waves. Rescale each change to move the first number vector the same distance as the selected edit. Average the 15 outcomes. The last column gives the advantage over that average in percentage points.

| Seed | Waves | Original sums correct | Forecast matched | Control | Advantage |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 1 and 6 | 38/68 | 30/68 (44.12%) | 5.69% | 38.43 |
| 1 | 1 and 8 | 6/68 | 5/68 (7.35%) | 3.33% | 4.02 |
| 2 | 2 and 6 | 62/68 | 60/68 (88.24%) | 2.84% | 85.39 |

[Phase_5_Seed_Results.csv](../docs/files/phase-5/Phase_5_Seed_Results.csv)

**The result depends on edit size.** At full strength the selected pair beat the control for all three seeds. But matching distances enlarged some control edits by as much as 14.18 times. When we shortened both edits to the smaller natural length, the average hit rates were 6.05% and 1.05%. Seed 2 then had zero hits for either edit.

**Check the earlier models.** On the six saved Phase 4 networks, forecast matches averaged 52.45% on split 1701 and 40.20% on split 1702. Their matched controls averaged 1.11% and 2.12%. The splits overlap, so these are additional checks on the same task.

# How close is the explanation?

## Predicting every output score

A logit is a score assigned to one possible answer. Subtract the average of all 17 logits for that input. This keeps the winning answer and probabilities unchanged. Now forecast that every score moves one place around the clock. Compare the edited scores with that forecast and with a forecast of no change.

| Seed | Mean error for one step | Mean error for no change | Worst one-step error |
| --- | ---: | ---: | ---: |
| 0 | 6.93 | 9.13 | 35.12 |
| 1 | 16.40 | 12.53 | 118.69 |
| 2 | 7.39 | 21.22 | 32.75 |

Errors are absolute differences in centered logits. Lower is better. The one-step forecast improved on no change for seeds 0 and 2. For seed 1, predicting no change worked better. Even the successful `9 + 7` forecast missed one score by 12.03.

**Exact reconstruction failed.** The project test required every edited choice to match and every score error to be at most 0.0001. The worst miss was 118.69. Shifting two waves helps steer the answer, but this rule leaves much of the computation unexplained.

## Can a single attention head reproduce the edit?

**Exploratory test.** Record the outputs of the four attention heads before and after the edit. Copy the edited output of one head into the original run, then let the rest of the model finish normally. Select the head with the smallest score error on training rows. Use its held-out answers to check agreement with the complete two-wave edit.

| Seed | Selected head | Replay only this head | Replay the other three |
| --- | ---: | ---: | ---: |
| 0 | 3 | 16/68 | 48/68 |
| 1 | 1 | 11/68 | 40/68 |
| 2 | 2 | 16/68 | 24/68 |

Head numbers run from 0 to 3. None of the selected heads could reproduce the edit alone. The result leaves room for the heads to work together and for later layers to change their effect.

## What the evidence supports

**Established methods** include Fourier decomposition, interventions on internal values, and testing predictions on held-out examples. Here they show that targeted edits can move the answer in a predictable direction more often than the chosen controls.

**Open question.** Can a compact rule explain when the model will preserve a mistake, correct it or produce a different one? A complete account still needs to predict downstream scores and explain why the same edit works differently across training seeds.

# Reproduce the experiment

Place the notebook and ZIP file together and run the notebook in Jupyter. Leave the ZIP closed to load the nine saved models. Set `CACHE = None` to retrain them on CPU. The archive includes weights, splits, training histories, 9,180 control comparisons, full score vectors and the original experiment plan.

[Phase_5_Experiment.zip](../docs/files/phase-5/Phase_5_Experiment.zip)

**Read the case table.** Filter `split_seed` to `1703` for the primary test. Compare `original`, `forecast`, `edited`, `shifted_truth` and `real_increment`. Filter `new_pair_in_train` to false to retain only cases where both pairs were held out.

[Phase_5_Cases.csv](../docs/files/phase-5/Phase_5_Cases.csv)

## Research log

- [ ] Find an example where the model advances a wrong prediction by one and the edited sum remains wrong.

- [ ] Use seed 2 to explain how reducing edit length changes the conclusion. Record the full-size and smaller-size hit rates.

- [ ] Give a peer four examples and ten minutes to predict the model’s responses. Record the result separately from arithmetic accuracy. This human test is still open.

- [ ] For the next experiment, choose a pair of heads on training examples from a fresh split. Freeze the choice. Compare replaying each alone and both together using label agreement and maximum score error.

## Research papers

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217). Compare the paper’s evidence for a Fourier computation with the two-wave intervention here.

- [Geiger et al. · Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997). Ask what a simpler explanation should predict when an internal variable changes.

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042). Examine how the choice of baseline and metric affects the conclusion.

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844). Consider how different internal algorithms could produce the same correct sum.
