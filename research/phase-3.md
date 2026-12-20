A linear probe recovered the number of active signal bits in 78 of 80 held-out cases. Copying four selected neurons transferred a decision in 18 of 40 tests. Decodable information alone gave an incomplete account of how the network reached its decisions.

# Results

A count-based forecast predicted the direction of the score change in 36 of 40 interventions. Selected groups transferred 18 decisions, compared with an expected 10.9 for uniformly sampled four-neuron groups. No distractor patch changed the class.

[Interactive figure · Five-bit activation patching results](../docs/phase-3.html#experiment)

**Why the two outcomes differ.** In seed 0, pairs 2 and 4 have a donor count of 1 and a recipient count of 2. The rule predicts a rise of 11.31. On pair 2, the score rises by 6.263, from −8.648 to −2.385. On pair 4, it rises by 15.646, from −8.529 to +7.116. H7 contributes zero to the first shift and +18.31 to the second. The count alone loses this difference.

## Results by training seed

Shift MAE is the mean absolute difference between predicted and measured changes in logit units. The last column gives the expected number of transfers out of eight for a uniformly chosen four-neuron group.

| Seed | Selected neurons | Right direction | Shift MAE | Transfers | Random mean |
| --- | --- | --- | --- | --- | --- |
| 0 | H7 H10 H14 H15 | 8/8 | 4.70 | 4/8 | 2.13/8 |
| 1 | H1 H5 H9 H15 | 6/8 | 4.18 | 6/8 | 2.28/8 |
| 2 | H4 H5 H9 H15 | 6/8 | 5.04 | 3/8 | 1.88/8 |
| 3 | H5 H9 H11 H15 | 8/8 | 2.77 | 4/8 | 2.75/8 |
| 4 | H2 H8 H9 H11 | 8/8 | 1.74 | 1/8 | 1.88/8 |

**Where the explanation failed.** Direction errors occurred on pairs 3 and 4 for seed 1 and pairs 6 and 7 for seed 2. Two of these patches had no effect. Seed 4 had the smallest forecast error but transferred only one decision, below its random baseline. The totals are descriptive because the same eight pairs were used in every run.

**How much the count helped.** The mean forecast error was 3.69 logits. Predicting no movement gave 8.73. A follow-up rule using only odd versus even predicted the same directions in all 40 cases and had an error of 4.45. The more detailed count improved the estimated size of the change, but its direction alone gives no evidence that the network explicitly counts.

**Distractor control.** None of the 40 distractor patches reversed the class. The mean absolute shift was 0.091 logits. The network could still respond slightly to irrelevant bits.

## Necessity and sufficiency

**Removal** counts how many classes changed when the four chosen units were replaced. **Retention** counts how many classes stayed correct when those four were kept and the other 12 were replaced. Each test uses all 16 reserved inputs. The replacements were either zero or each neuron’s mean activation on the discovery set.

| Seed | Removal with zero | Removal with mean | Retention with zero | Retention with mean |
| --- | --- | --- | --- | --- |
| 0 | 4/16 | 4/16 | 14/16 | 14/16 |
| 1 | 6/16 | 0/16 | 9/16 | 14/16 |
| 2 | 4/16 | 2/16 | 10/16 | 12/16 |
| 3 | 5/16 | 0/16 | 12/16 | 14/16 |
| 4 | 0/16 | 0/16 | 14/16 | 14/16 |

For seed 1, zeroing the selected group changed six decisions. Replacing it by its mean changed none. No selected group preserved all 16 decisions on its own under either replacement. This limits the claim we can make about these particular groups.

# Methods

In Phase 2, two copies of a neuron could share its job. Here we test groups of neurons. Each input has five bits. The correct answer is 1 when an odd number of the **first three** bits are 1. The last two bits are distractors. For example, `10110` has two active signal bits, so its label is 0.

**Training.** Each network has five inputs, 16 ReLU neurons and one output score, called a logit. Scores at or above zero give class 1. Five initializations, seeds 0–4, each learned all 32 cases after 1,000 full-batch Adam updates at a learning rate of 0.03.

**The split.** The classifiers trained on every input. For the explanation experiment, 16 cases were used for discovery and 16 were reserved as eight disjoint pairs. The probe, group selection and forecast estimates used only discovery cases. The results test the explanation on reserved cases. They do not measure prediction accuracy on unseen data.

## Reading the signal count from hidden activations

A linear probe is a separate model trained to recover information from hidden activations. After rounding, it recovered the signal count in **78 of 80** reserved cases across the five seeds. Its mean absolute error was 0.064 in count units. Predicting the discovery mean gave 0.750. Shuffling the discovery targets 500 times per seed gave an average of 0.958.

The signal count was easy to read. To test its role in the decision, we changed the network’s hidden activations and measured the effect.

## Group selection and intervention

For each network, we compared all 1,820 four-neuron groups on 12 discovery pairs differing in one signal bit. Selection minimized the mean squared error in full score changes. We estimated the selected group’s average contribution at each signal count from 0 to 3. The difference between the donor and recipient averages predicted the signed shift.

With the group and forecast frozen, we replaced the four recipient activations with the donor values, leaving the other 12 intact. A transfer required the recipient to acquire the donor’s class. Controls used donors differing in a distractor bit and every equally sized group on signal pairs.

# Exploratory subset analysis

**Exploratory follow-up.** After the reserved tests, we checked all 65,536 subsets in each network under both replacements. This search reused the complete truth table. It asks which units preserve the labels with fixed weights, a different objective from predicting the size of an intervention.

With zero replacement, the smallest successful groups had four or five units. With mean replacement, seed 4 needed just **H4, H8 and H9**. The other 13 units contributed constants that could be folded into the bias. This reduced model matched all 32 classes, although its scores differed from the original by up to 8.94 logits.

## Reduced model for seed 4

Let `d` be the first bit minus the third bit, `b` the second bit and `R(t)` the larger of zero and `t`. Rounding the coefficients and dropping the distractors gives the following rule.

```math
\begin{aligned}
h_4 &= R(2.63d+1.62(b-1))\\
h_8 &= R(-2.21d+1.55(1-b))\\
h_9 &= 2.68 R(-d-b)\\
z &= 4.20-3.59h_4-3.25h_8+3.51h_9
\end{aligned}
```

For `10110`, both `d` and `b` are zero. Only H8 is active, at 1.55. The simplified score is `4.20 − 3.25 × 1.55 = −0.8375`, giving class 0. The rounded rule also matched all 32 classes. This establishes agreement on binary decisions for this seed. It leaves the original scores and internal responses only partially explained.

# Discussion and limitations

The best group for predicting a score change need not preserve the whole decision. The exhaustive three-unit result reused the full truth table, so its agreement is descriptive. All five seeds shared the same eight test pairs. The data support a claim about these interventions, with no independent test of generalization to new tasks.

# References

[Hewitt and Liang](https://aclanthology.org/D19-1275/) motivate probe controls. [Geiger et al.](https://arxiv.org/abs/2106.02997) connect proposed internal variables to interventions. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) examine how patching choices affect interpretation. [Miller et al.](https://arxiv.org/abs/2407.08734) investigate sensitivity to ablation methods. The five-bit results above come from the accompanying notebook.

# Data and reproducibility

The notebook trains all five networks on the complete five-bit domain. The intervention table identifies the donor, recipient and shift for each test. The seed summary reports selection and control results.
