The four-neuron network yielded an exact account of its binary decisions across all 16 neuron masks. A shorter rule preserved every class on that domain but disagreed with the network at 75 of 441 points between the corners.

# Results

The full reconstruction reproduced all 64 masked scores to within 0.00001 logit units. Its largest absolute error was about 0.00000159. The compact rule preserved the 64 decisions while increasing the largest score error to about 0.00074.

**Ablation effects.** On `00`, H3 contributes −11.181. Removing it raises the logit from −8.145 to +3.036, flipping the class. On `10`, removing H1 lowers the logit from +7.696 to +1.528. The class stays 1. Looking only at label changes would hide H1’s contribution.

[Interactive figure · Changes in the four XOR scores under neuron removal](../docs/phase-1.html#experiment)

Each bar shows the reconstructed logit for a single input. The zero line marks the decision boundary. The ticks show the unmodified model.

# Methods

XOR returns 1 when the two bits differ. In the order `00`, `01`, `10`, `11`, the targets are `0, 1, 1, 0`. A single straight line cannot separate the two opposite positive corners from the negative pair. A hidden layer can change the geometry. All four cases are training examples, so perfect accuracy here measures fit.

We fit a network with 17 parameters, `Linear(2, 4) → ReLU → Linear(4, 1)`, using seed 42, Adam at 0.03 and 1,000 full-batch updates. The loss was [binary cross-entropy on logits](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html). We crossed the four binary inputs with all 16 masks and compared the reconstructed scores with a separate forward pass through the masked PyTorch layer.

## Contribution of a hidden unit

Each neuron adds its bias to a weighted sum of the two bits. ReLU sets negative values to zero. The product of that activation and the output weight gives the signed contribution. The final score, or **logit**, is the output bias plus all four contributions.

```math
h_j=\max(0,w_{j1}x_1+w_{j2}x_2+u_j),\qquad z=b+\sum_{j=1}^{4}v_jh_j
```

Here `u` and `b` are the hidden and output biases. The sigmoid converts `z` into a probability. The network predicts 1 when `z ≥ 0`. Setting the output of neuron `j` to zero changes this model’s logit by exactly `−vⱼhⱼ` because the final layer is linear. Deeper networks can have interactions downstream.

## The compact rule

In the reference run, H1 and H4 are active at every corner. Together with the output bias they give a base score. H2 adds a large positive correction at `01`. H3 subtracts a large amount only at `00`. This gives a short, approximate rule for the intact model.

```math
z_{\mathrm{short}}\approx 3.035+4.661x_1-15.524x_2+20.488 I_{01}-11.181 I_{00}
```

`I₀₁` is 1 only at `01` and `I₀₀` is 1 only at `00`. The displayed numbers are rounded. The notebook keeps full precision and separates the two base neurons so either can be switched off. Its compact rule drops H2’s tiny contributions on `00` and `11`.

# Discussion and limitations

**Scope of the approximation.** We extended the two indicator terms to `(1−x₁)x₂` and `(1−x₁)(1−x₂)` on a 21 × 21 grid. The shortcut changed 75 decisions relative to the network. At `(0.5, 1)` the network scored +0.085 and the shortcut scored −5.037. The fractional inputs have no assigned XOR labels. This comparison tests fidelity outside the binary domain.

**Variation across seeds.** Ten of the eleven seeds learned all four labels. Seed 6 learned three. The full reconstruction still matched its scores. An explanation can faithfully describe a mistake.

The exhaustive result applies to this checkpoint and these masks. Whether a person can use the rule to predict unfamiliar interventions remains untested. [Phase 2](phase-2.md) examines how much of this internal structure can be inferred from input attributions.

# References

[Doshi-Velez and Kim](https://arxiv.org/abs/1702.08608) distinguish several ways to evaluate interpretability. [Sharkey et al.](https://arxiv.org/abs/2501.16496) discuss the challenge of extending mechanistic explanations to larger models.

# Data and reproducibility

The CPU reference run used Python 3.12 and PyTorch 2.8. The notebook generates the four inputs locally and saves eight checkpoints per run, including initialization, weights, activations, gradients and scores. The `xor_runs` directory contains the training history, neuron contributions, mask tests, scope test, seed comparisons and figures.
