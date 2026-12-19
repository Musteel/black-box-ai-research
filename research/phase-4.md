**Does a transformer use repeating patterns to add numbers?** Removing the two strongest waves in its number representations cut average accuracy on unseen sums from **67.65% to 7.84%**. Removing two waves at random left **42.68%** accuracy. The waves matter. How the network combines them to add is still an open question.

> [!CALLOUT]
>
> **First 15 minutes**
>
> Start with split 1701 and seed 0. Predict which pair will hurt accuracy more when removed, frequencies 2 and 8 or 1 and 4. Try both in the explorer below. Then open section 5 of the notebook and check how many individual predictions changed.

[Phase_4_Modular_Addition_Lab.ipynb](../docs/files/phase-4/Phase_4_Modular_Addition_Lab.ipynb)

# Addition on a 17-position clock

Imagine a clock numbered 0 through 16. Start at 13 and move 9 steps. You land on 5 because `13 + 9 = 22` and `22 − 17 = 5`. The transformer gets the two numbers and an equals sign. It learns to choose one of the 17 possible answers.

**The split.** Of 289 ordered pairs, 221 went into training and 68 into testing. Each answer appears 13 times in training and four times in the test. We kept each pair and its reverse together, so the 68 test rows represent 34 distinct problems. All doubles stayed in training.

[Phase_4_Split.csv](../docs/files/phase-4/Phase_4_Split.csv)

**The model.** After a pilot on a 19-position clock, we fixed a one-block transformer with four attention heads, 48 numbers per embedding and a 128-unit hidden layer that squares its inputs. It has no positional encoding. We trained three copies with different random seeds for 6,000 steps each and always used the last checkpoint.

**Memorization check.** By step 500 all three copies got every training example right. At that point seed 1 got 0 of 68 test answers right. It reached 48 of 68 by step 6,000. The model learned something that transferred to unseen pairs, but it still made 20 errors.

## Why look for waves?

A number’s **embedding** is the vector the network learns for that number. The discrete Fourier transform rewrites the 17 vectors as their mean plus eight repeating patterns. Frequency 2 makes two full turns as the input goes around the clock. Each frequency includes a sine and a cosine.

```math
\theta_k(n)=\frac{2\pi kn}{17},\qquad \cos(x+y)=\cos x\cos y-\sin x\sin y
```

With `x = θₖ(a)` and `y = θₖ(b)`, the right side combines features of the two operands. Squaring a sum can produce the products this identity needs. That makes this a plausible way to add. The experiment tests one part of that idea.

# What changed when we removed two waves?

1. **Select by energy.** Measure each wave’s squared size across all number vectors. Choose the top two for each model without using test accuracy to rank them.

2. **Remove both waves.** Subtract them from the number vectors for both operands. Leave the mean, the equals sign and every later weight untouched. Run the same 68 test examples again.

3. **Compare with random removal.** Average over all 28 ways to choose two of eight frequencies, including the selected pair. This gives the exact average for a uniform random choice.

4. **Keep just the selected pair and the mean.** Check whether the simplified model gives the same answers as the original.

## Try any of the 28 pairs

Choose a split, training seed and pair of frequencies. Compare your choice with the strongest pair and the random average. Each bar shows accuracy on that model’s held-out examples.

[Interactive experiment · Held-out accuracy after removing two frequencies](../docs/phase-4.html#experiment)

**Check your prediction.** On split 1701, seed 0 started with 44 correct answers. Removing 2 and 8 left only 4 correct and changed 64 decisions. Removing 1 and 4 raised accuracy to 48 correct and changed 8 decisions.

[Phase_4_Frequency_Tests.csv](../docs/files/phase-4/Phase_4_Frequency_Tests.csv)

## Results by training seed

These are the primary results for split 1701. The last column gives the extra drop from removing the strongest pair, in percentage points. For seed 0, subtract 5.88% from 45.38% to get 39.50 points.

| Seed | Strongest pair | Original | Pair removed | Random removal | Extra drop |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 2 and 8 | 64.71% | 5.88% | 45.38% | 39.50 |
| 1 | 5 and 8 | 70.59% | 17.65% | 40.65% | 23.00 |
| 2 | 7 and 8 | 67.65% | 0.00% | 42.02% | 42.02 |
| **Mean** | | **67.65%** | **7.84%** | **42.68%** | **34.84** |

[Phase_4_Seed_Results.csv](../docs/files/phase-4/Phase_4_Seed_Results.csv)

## Does the size of the change explain the result?

The strongest pair held 57% to 83% of the energy in the changing part of the embeddings. Removing it usually makes a larger change. For each of the 15 pairs that share neither selected frequency, we removed that pair and then ran a separate test that weakened the strongest pair by the same total distance in the embedding table.

| Seed | Strongest pair drop | Random drop | Extra drop at equal distance |
| --- | ---: | ---: | ---: |
| 0 | 58.82 points | 19.33 points | +10.98 points |
| 1 | 52.94 points | 29.94 points | −7.25 points |
| 2 | 67.65 points | 25.63 points | +5.49 points |

**Seed 1 changes the conclusion.** At equal distance, weakening its strongest pair did less damage on average. The size of the change matters, and this control compares partial weakening with full removal. We cannot isolate a special role for these frequencies from this evidence alone.

## What happened with a different split?

After the primary test, we repeated the same training procedure on split 1702. Seven of the 34 unordered test pairs also appeared in the first test, so this is a sensitivity check. All three models again reached perfect training accuracy.

| Seed | Strongest pair | Original | Pair removed | Random removal | Extra drop |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 5 and 8 | 64.71% | 11.76% | 43.38% | 31.62 |
| 1 | 2 and 5 | 79.41% | 2.94% | 51.68% | 48.74 |
| 2 | 2 and 5 | 23.53% | 2.94% | 18.91% | 15.97 |
| **Mean** | | **55.88%** | **5.88%** | **37.99%** | **32.11** |

**Keep the weak run.** Seeds 1 and 2 picked the same frequencies, yet one solved 54 test rows and the other only 16. Inspect their training curves and errors before claiming either learned a general addition rule. Frequency 8 appeared in all three primary pairs and only one pair on the second split.

# How transparent is the model?

**A simpler model can score higher and still explain less.** Keeping only frequencies 2 and 8 plus the mean raised seed 0 from 44 to 52 correct answers on split 1701. It also changed 18 of 68 decisions. In Phase 3, identical labels hid differences in scores. Here, even the labels changed.

**A rule that gets the math right can miss the model’s mistakes.** We fitted four sine and cosine coefficients to training scores using the expression `a + b − candidate answer`. That expression already contains the sum. The formula solved every test example but agreed with the original models only 67.65% of the time on average on split 1701. For `0 + 7` it correctly said 7. Seed 0 predicted 15.

**Established tools.** Fourier decomposition identifies what is represented. Controlled removal measures dependence under a specified edit. Testing on unseen pairs measures generalization. Each answers a different question.

**Open research problem.** Which attention heads and hidden units combine the operands, and can a proposed computation predict errors and changes in output scores? We have evidence that the models rely on periodic information. A complete explanation of their computation remains out of reach.

## Research log

- [x] Reproduce the 39.50-point difference for seed 0 and explain why the equal-distance comparison gives 10.98 points.

- [x] Use the saved predictions to find a sum where the two-wave version fixes a mistake and a sum where it creates one.

- [x] Compare the seed 2 errors across the two splits. Record which errors recur on the seven shared problems.

- [x] Design a follow-up on a fresh split. Rotate the selected waves for one operand by one clock step. Predict whether the output scores will shift by one class, then compare with equal-size changes to other waves. Score both correct and incorrect cases.

## Reproduce the experiment

**Start from scratch** by running the notebook in order on CPU. **Skip training** by extracting the archive beside the notebook and setting `WEIGHTS = Path("Phase_4_Checkpoints")` in section 1. The archive includes the six trained models, settings, training curves, predictions and all tables.

[Phase_4_Checkpoints.zip](../docs/files/phase-4/Phase_4_Checkpoints.zip)

**Data guide.** The split file lists all 289 pairs twice, once per split. The seed results contain six rows. The frequency tests cover all 168 two-wave removals. Accuracy is stored as a fraction. Columns ending in `_pp` use percentage points.

## Research papers

- [Power et al. · Grokking](https://arxiv.org/abs/2201.02177) (2022). Compare the timing of training and test accuracy gains with seed 1.

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) (2023). Compare their evidence for a computation inside the network with our narrower test of the input embeddings.

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844) (2023). Look for a test that can distinguish two ways of computing the same sum.
