**Can you turn a trained network into a rule that another person can use to predict what happens inside it?** Start with XOR. Its entire input domain fits on a sheet of paper, yet two networks can learn the same answers using different neurons.

> [!CALLOUT]
>
> **Your first 30 minutes**
>
> Open the notebook in Jupyter. Clear the saved outputs for a blind attempt. Run sections 1–4, then stop. For input `00`, predict what happens to the score and class if you switch off H3. Write down why before running section 5.

[Phase_1_XOR_Lab.ipynb](../docs/files/phase-1/Phase_1_XOR_Lab.ipynb)

**The research goal** is to explain one trained model, on stated inputs, under stated interventions. For this small network you can check every binary input and every combination of hidden neurons switched off. Whether the explanation is understandable to someone else needs a separate test. Extending such guarantees to a large, general-purpose model is an [open research problem](https://arxiv.org/abs/2501.16496).

# Phase 1  Reconstructing XOR

## The experiment

XOR returns 1 when the two bits differ. In the order `00`, `01`, `10`, `11`, the targets are `0, 1, 1, 0`. A single straight line cannot separate the two opposite positive corners from the negative pair. A hidden layer can change the geometry. All four cases are training examples, so perfect accuracy here measures fit.

Use Python, Jupyter and PyTorch on CPU. The notebook runs without a dataset download. Its reference run used Python 3.12 and PyTorch 2.8. Install missing packages in a notebook cell with `%pip install torch numpy matplotlib`.

**Keep the first run fixed.** Use `Linear(2, 4) → ReLU → Linear(4, 1)`, seed 42, Adam at 0.03 and 1,000 full-batch updates. The network has 17 parameters. Feed the raw output to [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html). It already applies the sigmoid needed for the loss.

## Five study sessions

| Session | What to do | Evidence to keep |
| --- | --- | --- |
| 1 · 30 min | Train the model. Compare steps 0, 50 and 1,000. Find the first row with four correct predictions in `history.csv`. | Loss curve, first correct step and four final scores. |
| 2 · 45 min | Work through `00` by hand. For each of H1–H4, list the inputs that activate it and whether it raises or lowers the score. | A 4 × 4 contribution table and one sentence per neuron. |
| 3 · 45 min | Predict changes before switching neurons off. Try H3 on `00`, H1 on `10`, then H2 and H4 together on `01`. | Predicted and measured changes, including every wrong guess. |
| 4 · 60 min | Write a short rule. Compare it with the full calculation across all 16 on/off combinations per input. Then try fractional inputs. | Maximum error, class disagreements and one counterexample. |
| 5 · 45 min | Hide the answers for seed 0. Derive a fresh rule and predict four interventions. Compare seeds 0–9 with 42. | A new explanation, four predictions and a record of failed fits. |

Each run saves eight checkpoints including initialization, weights, hidden activations, gradients and scores. The `xor_runs` folder also contains `history.csv`, `neurons.csv`, `mask_tests.csv`, `scope_test.csv`, `seeds.csv`, figures and a research log. If a run misses a corner, keep it and inspect which units never activate. Compare [software versions and devices](https://docs.pytorch.org/docs/2.8/notes/randomness.html) before comparing weights.

## The calculation to understand

Each neuron adds its bias to a weighted sum of the two bits. ReLU sets negative values to zero. Multiply the remaining activation by the output weight to find the neuron’s signed contribution. The final score, or **logit**, is the output bias plus all four contributions.

```math
h_j=\max(0,w_{j1}x_1+w_{j2}x_2+u_j),\qquad z=b+\sum_{j=1}^{4}v_jh_j
```

Here `u` and `b` are the hidden and output biases. The sigmoid converts `z` into a probability. Predict 1 when `z ≥ 0`. Setting the output of neuron `j` to zero changes this model’s logit by exactly `−vⱼhⱼ` because the final layer is linear. Deeper networks can have interactions downstream.

## Switch neurons off

In the seed-42 experiment, each checked box keeps one neuron active when its gate opens. Predict the effect first, then uncheck H3 and inspect `00`. Restore H3, uncheck H1 and inspect `10`. Watch how far the logit moves even when the class stays the same.

[Interactive experiment · XOR neuron ablation experiment](../docs/phase-1.html#experiment)

**Worked example.** On `00`, H3 contributes −11.181. Removing it raises the logit from −8.145 to +3.036, flipping the class. On `10`, removing H1 lowers the logit from +7.696 to +1.528. The class stays 1. Looking only at label changes would hide H1’s contribution.

## What the trained model learned

In the reference run, H1 and H4 are active at every corner. Together with the output bias they give a base score. H2 adds a large positive correction at `01`. H3 subtracts a large amount only at `00`. This gives a short, approximate rule for the intact model.

```math
z_{\mathrm{short}}\approx 3.035+4.661x_1-15.524x_2+20.488 I_{01}-11.181 I_{00}
```

`I₀₁` is 1 only at `01` and `I₀₀` is 1 only at `00`. The displayed numbers are rounded. The notebook keeps full precision and separates the two base neurons so either can be switched off. Its compact rule drops H2’s tiny contributions on `00` and `11`.

**Full reconstruction.** Record each neuron’s active corners from its weights. Express the gate using binary indicators, keep every contribution and compare the resulting score with a separate run of the masked PyTorch layer. For seed 42, all 64 scores matched within 0.00001 logit units. The maximum absolute error was about 0.00000159.

**Where the shortcut fails.** The compact rule gave the same 64 classes, with a maximum score error of about 0.00074. Extending its indicators as `(1−x₁)x₂` and `(1−x₁)(1−x₂)` to a 21 × 21 grid changed 75 of 441 decisions relative to the network. At `(0.5, 1)` the network scored +0.085 and the shortcut scored −5.037. Fractional inputs have no assigned XOR label here.

**A useful failure.** Ten of the eleven seeds learned all four labels. Seed 6 learned three. The full reconstruction still matched its scores. An explanation can faithfully describe a mistake.

## When to move on

- [ ] Calculate one score by hand within 0.01 and explain how all four neurons contribute.

- [ ] Reproduce the four intact scores and all 16 single-neuron ablations within 0.00001 using unrounded weights. Check the combined interventions too.

- [ ] On a fresh run, record four predictions before revealing results. Aim for four correct directions, including zero, and four correct classes. Investigate every miss.

- [ ] Give a peer a one-page explanation and four unseen intervention questions. Record correct answers and time. Revise any part they cannot use.

- [ ] Save one failure, the boundary of the claim and the next experiment.

**Research log entry**

> I tested seed [seed] on [inputs]. I predicted [change] because [reason]. The largest error was [value]. The explanation failed on [case]. My next test is [experiment].

# Foundations and mathematical prerequisites

**Behavior** describes what comes out for a given input. **Attribution** divides a prediction or a change in prediction among features. **Mechanistic interpretability** asks which internal computations produce the behavior and tests that account by changing them. A local explanation covers a case or neighborhood. A global explanation must state the entire domain it claims to cover.

An inherently interpretable model, such as a small decision tree, can serve as a baseline you can inspect directly. A post-hoc explanation approximates or analyzes a fitted model. The Boolean rule “the bits differ” is a perfect description of XOR, yet it says nothing about which of this network’s neurons will change the score.

| Learn | Why it matters | Check your understanding |
| --- | --- | --- |
| Boolean logic and geometry | XOR requires an interaction. | Draw the four corners and express XOR as `x₁ + x₂ − 2x₁x₂`. |
| Vectors and matrices | Each row of the first weight matrix defines a gate. | Trace the shapes from two inputs to four hidden activations to one logit. |
| Derivatives and the chain rule | Gradients measure local sensitivity. | Away from a ReLU threshold, derive the slope as the sum of `vⱼwⱼ₁` over active neurons. Check it with a small finite difference. |
| Probability and optimization | Scores, probabilities and losses answer different questions. | Explain why a logit of zero gives probability 0.5 and why loss can improve after accuracy reaches 4/4. |
| Experimental design | Initialization and reference choices can change the result. | Keep every seed. Compare the same inputs under two baselines and report the spread of errors. |

# Phase 2  Comparing explanations of one prediction

[Phase 2 XOR Explanation Lab](phase-2.md)

Start with input `01` and explain the **logit** throughout. Run notebook section 8 for exact two-feature Shapley values and Integrated Gradients. Then add the local surrogate and counterfactual checks below. Each method answers a different question.

| Established method | Python experiment | What to check |
| --- | --- | --- |
| [SHAP](https://arxiv.org/abs/1705.07874) | Average each bit’s marginal contribution over the two possible orders. Compare a uniform background with `00` alone. | The credits should sum to the score minus the background mean. Record which credits change. |
| [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) | Integrate gradients from `00` and from `11` to `01`. Use 64 and 2,048 midpoint samples. | Measure the gap between summed credits and the score change. Both paths cross nonbinary inputs. |
| [LIME](https://arxiv.org/abs/1602.04938) | Fit a LIME-style linear surrogate to the four logits with `LinearRegression`. Weight rows by `exp(−distance / width)` using Hamming distance and widths 0.5 and 2. | Compare error at `01` with the worst error across all corners. A local fit can miss the interaction. |
| Counterfactuals | Flip each bit of `01` separately. Compare the new scores with the original. | Which edits change the decision? These are input changes. A neuron ablation changes the computation. |

**Milestone.** Produce one comparison table covering all four inputs. State the target, baseline and error for each method where applicable. Randomize the model weights and recompute the explanations. Investigate any unchanged result before interpreting it. Agreement between attribution methods alone cannot identify the internal algorithm.

# Phase 3  Mechanistic interpretability with five bits

[Phase 3 Mechanistic Interpretability Lab](phase-3.md)

A **feature** is a signal the model represents. A **circuit** is a set of components and connections proposed to carry out a computation. A probe can detect information in activations even if the network never uses it for the output.

1. Train a small two-layer ReLU classifier on the 32 five-bit strings. Give it label 1 if an odd number of the first three bits are 1, otherwise 0. The last two are distractors. Keep all 32 cases for exhaustive analysis and report fit separately.

2. Group inputs by the number of active signal bits. Use a linear probe to test whether a hidden layer encodes that count. Compare with shuffled targets. Set aside eight input pairs for the final intervention test before choosing units. Keep those pairs out of probe fitting and unit selection.

3. Pair inputs differing in one signal bit. Copy selected activations from the original run into the altered run. This is **activation patching**. Predict the signed logit shift first. Compare with equally sized random groups and a distractor-bit flip.

4. Test necessity by removing the candidate group and sufficiency by retaining only that group at the chosen layer. Repeat with zero and mean replacements. Record where conclusions change.

**Milestone.** Fix the candidate group on discovery cases. Test eight reserved pairs across five seeds. Report predicted versus measured changes, mean absolute error, random-control results and failures by seed. An unstable effect is a reason to narrow the claim or revise the proposed circuit.

# Phase 4  Investigating an open problem

[Phase 4 Modular Addition Lab](phase-4.md)

Try a small transformer trained on addition modulo 17. Preselect training and held-out pairs from the 289 possibilities. Learn modular arithmetic, sine and cosine, and the discrete Fourier transform as needed. Follow [Nanda et al.](https://arxiv.org/abs/2301.05217) to test whether periodic features help implement addition in your model.

**Milestone.** Save a reproducible split and three training seeds. Measure held-out accuracy before and after removing candidate frequency components and matched random components. Report the difference for each seed. If the model fails to generalize, treat it as a case study in memorization and revisit training before claiming an addition algorithm.

# Phase 5  Predicting the effect of an internal change

[Phase 5 Fourier Steering Lab](phase-5.md)

Advance the two strongest waves for the first number by one clock step. Predict whether the answer and all 17 scores will shift by one. Test the rule on a fresh split, compare equally large edits to other waves and check cases the model originally got wrong.

**Milestone.** Report forecast matches, correct new sums and maximum score error separately. In the first three runs, 95 of 204 answers followed the forecast. Only 6 of 98 original mistakes moved as predicted. The simple rule failed the test for an exact explanation.

# Phase 6  Reverse engineering attention circuits

[Phase 6 Attention Circuits Lab](phase-6.md)

Choose two attention heads using training inputs, then test whether copying their edited outputs reproduces the full model’s response. Compare the individual heads, the pair and the remaining heads. Derive the interaction terms created when the network squares their combined signals.

**Milestone.** On two fresh splits, the chosen pairs matched 82/204 and 137/204 edited decisions. Including all four heads and six interaction terms reproduced all 17 scores within 0.0001 across 19,992 replay tests. The formula uses the learned weights and the squaring layer. Why the heads learned their roles remains open.

# Phase 7  Reconstructing a ReLU network

[Phase 7 ReLU Gates Lab](phase-7.md)

Replace the square with ReLU and repeat the 11 measurements for each input. Forecast what happens when three or four heads change together. Track which hidden units switch on or off during each measurement and check whether those switches explain the errors.

**Milestone.** The original rule matched 1,942 of 2,040 ReLU decisions. Only 178 also matched all 17 scores within 0.0001. Using the internal head outputs, weights and gate changes reproduced the scores in all 19,992 tests across 49 edit settings. Whether a person can predict the same behavior with a short explanation remains open.

# Phase 8  How much can eight neurons explain?

[Phase 8 Eight-Unit Explanations Lab](phase-8.md)

Choose up to eight correction terms for each input before testing five edits. Compare the list with eight units chosen from training data and a random selection. Bound how much the omitted units could help each competing answer. Certify the winner only if every competitor stays behind.

**Milestone.** Across six new models and 2,040 replays, the input-specific list certified 831 winners, up from 667 with the fixed list. All certified winners matched the model. The dynamic list made 113 errors across all forecasts versus 110 for the fixed list. Only 86 dynamic forecasts matched all 17 scores and the winner. The method still needs the full network for the initial measurements.

# Phase 9  When can we stop correcting?

[Phase 9 Adaptive Stopping Lab](phase-9.md) · [Research updates](updates.md)

Start with eight corrections and add eight more only while a rival can still overtake the forecast winner. Compare this with a fixed budget using the same ranking. Hold out the outcomes of each three-head and four-head edit until both policies finish.

**Milestone.** At a cap of 64, early stopping used 23.96 corrections per edit versus 51.85. Both policies certified the same 1,927 of 2,040 winners, deferred 113 times and issued zero false certificates. Early stopping reproduced the winner and all 17 scores in 152 cases versus 1,309 with the fixed budget.

# Phase 10  Can we certify every score?

[Phase 10 Score Lab](phase-10.md) · [Research supplement](updates.md#phase-10-supplement)

Test whether a short correction list can guarantee both the winner and all 17 centered scores. Compare three stopping rules at six caps and three tolerances on fresh splits.

**Milestone.** At cap 64 and tolerance 0.0001 the joint rule certified 787 of 2,040 edits with zero false certificates and saved only 0.32% of correction terms versus the fixed budget. Of 1,253 deferrals, 1,198 missed the target on inspection. Raising the cap to 96 certified 1,673 edits.

**Proposed Phase 11.** Rank the units separately for each edit. Compare with shared and seeded random rankings on new splits under identical caps and stopping rules. Measure actual score misses as well as certificate coverage.

## Established tools and open questions

| What researchers can test | What remains open |
| --- | --- |
| Trace activations, measure attribution and intervene on chosen components. | Which internal variables give the clearest explanation when several features share neurons? |
| Compare an extracted circuit with the model on defined cases and interventions. | How can we detect important omitted or backup pathways across unfamiliar inputs and different interventions? |
| Check every case in a small finite domain or prove a specified equivalence analytically. | How can people verify a concise explanation of a large model across its full range of behaviors? |

# Criteria for genuine transparency

**Judge each claim separately.** These are proposed project tests. They do not form a universal certification standard.

| Criterion | Evidence to require |
| --- | --- |
| Scope and coverage | Identify the checkpoint, input domain, output quantity, audience and allowed interventions. Count tested cases and list exclusions. |
| Computational fidelity | Compare actual and reconstructed scores. Report maximum absolute error and class agreement separately. A label lookup cannot explain the hidden computation. |
| Causal fidelity | Predict the sign and size of changes before intervention. Include combined removals, controls and alternative replacements. Distinguish a model intervention from a real-world causal claim. |
| Human understanding | Have a peer predict four new cases from the rule without running the network. Aim for 4/4 within ten minutes. Ask which step was hardest. |
| Completeness and simplicity | Account for every component or bound what was omitted. Remove one term at a time and report the worst resulting error. |
| Robustness and reproducibility | Rerun from saved settings, vary seeds and test boundary cases. Distinguish the same procedure working again from the same internal mechanism recurring. |

**Defensible conclusion for Phase 1.** The full rule reproduces this checkpoint’s scores within tolerance on every binary input under all tested on/off masks. The shorter explanation preserves the decisions on that domain. Its fractional counterexample rules out a broader claim. Human understanding remains to be tested. A claim over a continuous domain would need a separate argument, such as checking every feasible ReLU region analytically.

# Recommended papers in reading order

## Start with the evaluation question

- [Doshi-Velez and Kim · Towards a Rigorous Science of Interpretable Machine Learning](https://arxiv.org/abs/1702.08608) (2017). Decide which evidence needs a human participant and which checks can be automated.

- [Rudin · Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead](https://arxiv.org/abs/1811.10154) (2019). Compare what a small tree exposes directly with what you had to reconstruct.

## Test explanations and internal computations

- [Adebayo et al. · Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) (2018). Design a randomization control before interpreting a convincing plot.

- [Geiger et al. · Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997) (2021). Map a proposed variable to activations and ask what a swap should do.

- [Zhang and Nanda · Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042) (2024). Change the perturbation and metric to see if the same components still appear important.

## Choose a research question

- [Elhage et al. · Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (2022). Explore why a single neuron can carry several signals.

- [Nanda et al. · Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) (2023). Identify the intervention that supports the proposed modular-addition algorithm.

- [Sharkey et al. · Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) (2025). Choose one unresolved issue and write down a result that would change your mind.

**How much can I simplify a learned computation before I lose the ability to predict what happens when I change it?** Use the seed-0 experiment to give your first answer.
