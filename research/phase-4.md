Removing the two strongest Fourier components of number embeddings reduced mean held-out accuracy from 67.65% to 7.84%. Random pairs left 42.68% accuracy. Matching the size of the perturbation weakened the evidence that these particular frequencies were essential.

# Results

On the primary split (1701), all three models lost more accuracy when the two strongest frequencies were removed than when two frequencies were removed at random. The difference ranged from 23.00 to 42.02 percentage points.

| Seed | Strongest pair | Original | Pair removed | Random removal | Extra drop |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 2 and 8 | 64.71% | 5.88% | 45.38% | 39.50 |
| 1 | 5 and 8 | 70.59% | 17.65% | 40.65% | 23.00 |
| 2 | 7 and 8 | 67.65% | 0.00% | 42.02% | 42.02 |
| **Mean** | | **67.65%** | **7.84%** | **42.68%** | **34.84** |

[Interactive figure · Held-out accuracy after removing two frequencies](../docs/phase-4.html#experiment)

**Pair dependence.** On split 1701, seed 0 started with 44 correct answers. Removing 2 and 8 left only 4 correct and changed 64 decisions. Removing 1 and 4 raised accuracy to 48 correct and changed 8 decisions.

## Perturbation size as a control

The strongest pair held 57% to 83% of the energy in the changing part of the embeddings. Removing it usually makes a larger change. For each of the 15 pairs that share neither selected frequency, we removed that pair and then ran a separate test that weakened the strongest pair by the same total distance in the embedding table.

| Seed | Strongest pair drop | Random drop | Extra drop at equal distance |
| --- | ---: | ---: | ---: |
| 0 | 58.82 points | 19.33 points | +10.98 points |
| 1 | 52.94 points | 29.94 points | −7.25 points |
| 2 | 67.65 points | 25.63 points | +5.49 points |

**Seed 1 changes the conclusion.** At equal distance, weakening its strongest pair did less damage on average. The size of the change matters, and this control compares partial weakening with full removal. We cannot isolate a special role for these frequencies from this evidence alone.

## Replication on a second split

After the primary test, we repeated the same training procedure on split 1702. Seven of the 34 unordered test pairs also appeared in the first test, so this is a sensitivity check. All three models again reached perfect training accuracy.

| Seed | Strongest pair | Original | Pair removed | Random removal | Extra drop |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 5 and 8 | 64.71% | 11.76% | 43.38% | 31.62 |
| 1 | 2 and 5 | 79.41% | 2.94% | 51.68% | 48.74 |
| 2 | 2 and 5 | 23.53% | 2.94% | 18.91% | 15.97 |
| **Mean** | | **55.88%** | **5.88%** | **37.99%** | **32.11** |

On split 1702, seeds 1 and 2 selected the same frequencies, yet one solved 54 test rows and the other only 16. Frequency 8 appeared in all three primary pairs and only one pair on the second split.

# Methods

The one-block transformer learned addition modulo 17. For example, 13 + 9 yields 5 after wrapping at 17. Given two numbers and an equals sign, the model chooses one of 17 answers.

**The split.** Of 289 ordered pairs, 221 went into training and 68 into testing. Each answer appears 13 times in training and four times in the test. We kept each pair and its reverse together, so the 68 test rows represent 34 distinct problems. All doubles stayed in training.

**The model.** After a pilot on a 19-position clock, we fixed a one-block transformer with four attention heads, 48 numbers per embedding and a 128-unit hidden layer that squares its inputs. It has no positional encoding. We trained three copies with different random seeds for 6,000 steps each and always used the last checkpoint.

**Memorization check.** By step 500 all three copies got every training example right. At that point seed 1 got 0 of 68 test answers right. It reached 48 of 68 by step 6,000. The model learned something that transferred to unseen pairs, but it still made 20 errors.

## Frequency decomposition

A number’s **embedding** is the vector the network learns for that number. The discrete Fourier transform rewrites the 17 vectors as their mean plus eight repeating patterns. Frequency 2 makes two full turns as the input goes around the clock. Each frequency includes a sine and a cosine.

```math
\theta_k(n)=\frac{2\pi kn}{17},\qquad \cos(x+y)=\cos x\cos y-\sin x\sin y
```

With `x = θₖ(a)` and `y = θₖ(b)`, the right side combines features of the two operands. Squaring a sum can produce the products this identity needs. That makes this a plausible way to add. The experiment tests one part of that idea.

## Ablation and retention

For each trained model we ranked the eight frequencies by total squared magnitude across the number vectors. We subtracted the strongest pair from both operands, leaving the mean, equals sign and weights unchanged. The random baseline averages all 28 pairs, including the selected pair. A complementary retention test kept only the strongest pair and the mean.

# Discussion and limitations

**A simpler model can score higher and still explain less.** Keeping only frequencies 2 and 8 plus the mean raised seed 0 from 44 to 52 correct answers on split 1701. It also changed 18 of 68 decisions. In Phase 3, identical labels hid differences in scores. Here, even the labels changed.

**A rule that gets the math right can miss the model’s mistakes.** We fitted four sine and cosine coefficients to training scores using the expression `a + b − candidate answer`. That expression already contains the sum. The formula solved every test example but agreed with the original models only 67.65% of the time on average on split 1701. For `0 + 7` it correctly said 7. Seed 0 predicted 15.

**Established tools.** Fourier decomposition identifies what is represented. Controlled removal measures dependence under a specified edit. Testing on unseen pairs measures generalization. Each answers a different question.

**Open research problem.** Which attention heads and hidden units combine the operands, and can a proposed computation predict errors and changes in output scores? We have evidence that the models rely on periodic information. A complete explanation of their computation remains out of reach.

# References

- [Power et al. · Grokking](https://arxiv.org/abs/2201.02177) (2022)

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) (2023)

- [Zhong et al. · The Clock and the Pizza](https://arxiv.org/abs/2306.17844) (2023)

# Data and reproducibility

The notebook supports CPU training or replay from the extracted archive with `WEIGHTS = Path("Phase_4_Checkpoints")`. The archive includes six models, settings, training curves, predictions and tables.

**Data guide.** The split file lists all 289 pairs twice, once per split. The seed results contain six rows. The frequency tests cover all 168 two-wave removals. Accuracy is stored as a fraction. Columns ending in `_pp` use percentage points.
