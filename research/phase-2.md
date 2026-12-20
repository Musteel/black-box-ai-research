All eight directed one-bit edits reversed the XOR decision. Yet a bit could receive zero attribution. We compared four approaches to explaining the same network and found that even identical input explanations could conceal different responses to neuron removal.

# Results

At input `01`, the first bit receives zero credit relative to `00` because it has the same value in both inputs. Flipping it still reverses the class. The result depends on whether the question concerns a change from a reference or a new intervention.

[Interactive figure · Bit contributions by reference input](../docs/phase-2.html#experiment)

- **SHAP with all four inputs.** The average score is −0.070. The first and second bits contribute +3.955 and +4.114 relative to that average. Together with the average, they reproduce the score of +7.999.

- **SHAP from 00.** Only the second bit changes. It receives the whole +16.144 difference.

- **Integrated Gradients from 11.** Only the first bit changes. It receives the whole +15.827 difference along this path.

- **Direct edits to 01.** Flipping the first bit gives `11` and a score of −7.828. Flipping the second gives `00` and a score of −8.145. Across the four starting inputs, all eight directed one-bit edits reverse the class.

**Same starting point, different answers.** From `00` to `11` the score rises by just 0.317. SHAP assigns +0.007 and +0.310 by averaging two orders of changing discrete bits. Integrating the gradient exactly along the diagonal gives −10.237 and +10.554. Both sums agree. The second method also uses the model’s behavior at fractional inputs.

## Identical input explanations, different mechanisms

We duplicated H3, assigning each copy half the original output weight. The copies sum to H3’s original contribution on every input. All nine attribution and edit settings produced identical results across networks. Removing one neuron on `00` exposed a difference.

| Intervention on 00 | Logit | Class |
| --- | --- | --- |
| Both networks intact | −8.145 | 0 |
| Remove H3 from the original | +3.036 | 1 |
| Remove one copy from the second network | −2.555 | 0 |
| Remove both copies | +3.036 | 1 |

# Methods

**Experiment setup.** The notebook includes all 17 trained parameters from Phase 1, seed 42, after 1,000 updates. It uses double precision for the calculations. All four scores agree with the original run within 0.000002. Every result uses the **logit**, the score before the sigmoid. A score of zero or higher gives class 1.

## Attribution and intervention estimates

Each pair lists the first bit followed by the second. SHAP and Integrated Gradients (IG) divide a score difference. The local slopes estimate the effect of going from 0 to 1. Flip effects measure the change from the current input. A bit already equal to 1 flips in the opposite direction to a positive step.

| Method and reference | 00 | 01 | 10 | 11 |
| --- | --- | --- | --- | --- |
| Model logit | −8.145 | +7.999 | +7.696 | −7.828 |
| SHAP · uniform | −3.962, −4.114 | +3.955, +4.114 | +3.962, +3.803 | −3.955, −3.803 |
| SHAP · 00 | 0, 0 | 0, +16.144 | +15.841, 0 | +0.007, +0.310 |
| IG · 00 | 0, 0 | 0, +16.145 | +15.842, 0 | −10.237, +10.554 |
| IG · 11 | +10.237, −10.554 | +15.827, 0 | 0, +15.524 | 0, 0 |
| Local slopes · 0.5 | +12.066, +12.369 | −12.052, +12.369 | +12.066, −11.749 | −12.052, −11.749 |
| Local slopes · 2 | +3.885, +4.188 | −3.871, +4.188 | +3.885, −3.568 | −3.871, −3.568 |
| Flip effects | +15.841, +16.144 | −15.827, −16.144 | −15.841, −15.524 | +15.827, +15.524 |

IG uses 2,048 midpoints here. Both 64 and 2,048 samples give the same displayed values. The CSV keeps both settings and lists the error for each input. A blank metric means it does not apply to that method.

## Numerical checks and local fit

**SHAP.** With only two features, we can evaluate every subset exactly. For both backgrounds, the two contributions add to the model score minus the reference score within `1e−10` across all inputs.

**Integrated Gradients.** The largest sum error was 0.001138 from `00` and 0.000732 from `11` at both sample counts. On the `00` to `01` path, H3 turns off about 99.9905% of the way along. Both grids miss that last segment. Integrating each interval between changes in the active neurons reduces the maximum sum error below `1e−10`.

**LIME-style regression.** For each target, we fitted a weighted line to all four scores. A neighbor’s weight is `exp(−number of differing bits / width)`. A smaller width puts more weight on nearby inputs. This controlled version uses every corner and ordinary weighted least squares.

| Width | Absolute error at 01 | Worst error for the fit centered on 01 | Mean absolute error across eight flips |
| --- | --- | --- | --- |
| 0.5 | 0.450 | 24.568 at 10 | 3.775 |
| 2 | 4.514 | 12.270 at 10 | 11.956 |

The narrow fit is closer at `01`, but it predicts the wrong class at `10`. Adding the interaction `x₁ × x₂` makes a single regression fit all four corners within rounding error. These are training cases. The calculation offers no guarantee for fractional inputs.

## Parameter randomization

All nine settings changed in every one of 20 fresh, untrained networks with seeds 100–119. Each comparison used all eight values from four inputs and two bits. A vector counted as changed if any entry moved by more than `1e−8`.

Some **individual zeros** remained. When a bit matched a fixed reference, its contribution was forced to zero in this setup. Seed 102 produced identical scores at all four corners. Its zero vectors have no direction, so the notebook omits them from cosine similarity. These checks show sensitivity to the trained parameters. They do not identify the hidden mechanism.

# Discussion and limitations

**What this establishes.** Identical input explanations are compatible with different responses to a single-neuron intervention. The two copies together play the role that H3 played alone. This is a reason to test groups of neurons in [Phase 3](phase-3.md).

The four inputs exhaust the binary domain. Gradient paths also traverse fractional inputs, where the model was never trained. Agreement on total attribution therefore leaves the division between features unresolved.

# References

[Lundberg and Lee on SHAP](https://arxiv.org/abs/1705.07874) and [Sundararajan, Taly and Yan on Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) describe how feature credit is assigned. [Ribeiro, Singh and Guestrin on LIME](https://arxiv.org/abs/1602.04938) motivate the local fit. [Wachter, Mittelstadt and Russell on counterfactuals](https://arxiv.org/abs/1711.00399) motivate the input edits. [Adebayo et al. on sanity checks](https://arxiv.org/abs/1810.03292) motivate parameter randomization. The numbers and duplicate-neuron test are from this study.

# Data and reproducibility

The notebook embeds the seed-42 checkpoint. The comparison table includes both integration resolutions, both kernel widths and direct changes for each binary input.
