# Review 2026-12-26

**26 December 2026, with 19–25 December overlap for indexing delays.** We found one new survey record and no newly verified empirical paper or independent replication since the [25 December review](#review-2026-12-25). Two older preprints that we could not fully inspect then are now reviewed below. The [Phase 13 results](phase-13.md) give the project’s own evidence on why some random selections work.

## New survey record

[Venkat Ram Reddy Ganuthula · Seeing Is Not Explaining](https://www.alphaxiv.org/abs/2612.ai-model-interpretability-explanation-evaluation) · alphaXiv AI Track, v1, 26 December 2026

The indexed abstract distinguishes understanding a computation, changing it successfully and knowing when to rely on its answer. These goals need different tests. We could verify the listing and abstract only. We treat this as commentary on prior work. We could not verify peer review or a new experiment.

**Project implication.** Keep the edited answer, the error across all scores and the accuracy of the original model separate. In Phase 13, a correct forecast sometimes reproduces a wrong sum.

## Two preprints from the previous search

Both appeared in the [22 December machine learning listings](https://arxiv.org/list/cs.LG/2026-12). Their submission histories go back to September. We inspected both full manuscripts this time.

[Abdallah Khemais · A Universal Sweep-Ratio Ceiling for Activation Patching](https://arxiv.org/abs/2612.31863) · v1 submitted 2 September 2026 · [full text, sections 7 and 7.9](https://arxiv.org/html/2612.31863v1)

The author reports a 36.1% reduction in the cost of testing patch sites on an eight-layer CPU model by restoring saved intermediate values. The more revealing finding is negative. In a separate test, the proposed diagnostic failed all three criteria for deciding where to add a layer. The control placement gave lower loss for two of three seeds. This result is specific to the task, placement rule and training budget.

**Project implication.** Explaining a result after the fact gives us a candidate for the next test. In Phase 13 we could count the units that mattered only after observing their effects. Phase 14 would have to choose an order using information available beforehand. We made no timing claim.

[Hassan Farooq · Does Knowledge Distillation Preserve Explanation Faithfulness?](https://arxiv.org/abs/2612.31878) · v1 submitted 11 September 2026 · [full text](https://arxiv.org/html/2612.31878v1)

The author removed features from each model according to its own ranking and measured the change in its output. The ranking of teacher and student reversed between the two datasets. Against an equally small control trained on hard labels, the distilled model had 1.44 and 3.08 times the average logit drop. On the second dataset about 95% of cases showed no response for the small models. That limits the meaning of the larger ratio. The models were tree-based. This is indirect evidence about test design, with a second dataset in the same paper.

**Project implication.** Hold the eligible units and correction budget fixed. Report paired gains and losses and the number of near-zero effects alongside the headline rate. Those counts change how we interpret a seemingly better random selection.

## Coverage and limits

We checked the [machine learning](https://arxiv.org/list/cs.LG/recent), [AI](https://arxiv.org/list/cs.AI/recent) and [language](https://arxiv.org/list/cs.CL/recent) listings, whose newest entries were dated 25 December. We also searched scholarly web results and indexed arXiv text for circuit discovery, patching, causal intervention, explanation faithfulness, XAI, cancellation, verification and replication. We compared titles, authors, version-independent arXiv identifiers and available DOIs with the bibliography and prior reviews. No new peer-reviewed result could be confirmed in this window.

**Still unresolved.** A search result for [Bolik, Stöpler and Andrzejak](https://arxiv.org/abs/2608.11197) reports a revision on 18 December. We could not compare the primary versions. We make no claim about a new result from that revision. Indexing and full-text access remain incomplete.

# Review 2026-12-25

**22–25 December 2026, with a 15–21 December overlap for indexing delays.** Seven manuscripts newly listed in this window inform [Phase 12](phase-12.md). The central question is what a small set of chosen components actually explains. Some methods predict behavior well without identifying a unique mechanism. Others guarantee an outcome only after an earlier selection step. We therefore tested the selection step and the ordering step separately.

## When does zero mean irrelevant?

[Marcelo Arenas, Ricardo Rodriguez-Reveco and María Alejandra Schild · A Spectral Theory of Explanations](https://arxiv.org/abs/2612.40833) · submitted 24 December, listed 25 December · extended manuscript, authors report AAAI-27 acceptance

For Boolean classifiers and interventional SHAP with a uniform background, the authors explain why attribution and formal relevance can disagree. SHAP weights interactions by their order. Relevance can depend on exact cancellation. They show that no linear index on the spectral coefficients generally vanishes exactly for irrelevant features. They construct a nonlinear index that does.

**For this project.** Phase 12 excludes a term only if the interval and output weights bound its contribution at zero. A small attribution or a small observed sum would be insufficient. The theorem concerns Boolean features. Our numerical test concerns hidden units under a particular edit.

## Where does the guarantee start?

[Dongfang Zhao · CertK](https://arxiv.org/abs/2612.31652) · submitted 18 December, listed 22 December · preprint

CertK selects attention keys distributed across devices. The final selection preserves the exact top set among the candidates that survived screening. An approximate local scorer can still exclude a key during screening. This is a useful distinction even when downstream benchmark performance looks similar.

**For this project.** Check the whole output after dropping terms. In Phase 12, every filtered order had to reconstruct every score when allowed to finish, including cases deferred under the smaller budget.

## Can one ranking identify the right circuit?

[Aviral Chawla, Giorgio Boccarella and Juniper Lovato · Evolutionary Search for Epistatic Circuits in LLMs](https://arxiv.org/abs/2612.35760) · submitted 21 December, listed 23 December · preprint

On an indirect-object task in Qwen-2.5-0.5B, the authors report that swapping circuit edges at a fixed 0.1% budget raised their held-out faithfulness measure from 0.33 to 0.83. Different searches found different circuits with similar performance. When the counterfactual changed, all compared methods lost most of their faithfulness. The search also required thousands of circuit evaluations.

[Daniel Palamarchuk, Zhongzheng Xu and Sarah Wiegreffe · Revisiting and Expanding Circuit Overlap Metrics](https://arxiv.org/abs/2612.35319) · submitted 21 December, listed 22 December · preprint. The 22 December revision fixed figure display only and counts once.

The authors compared 52 circuits, including 48 from a controlled tracking benchmark. Directional and importance-weighted overlap tracked transfer better across variants of the same task. Two measures of whole-circuit similarity were indistinguishable by this criterion. Tests that exchanged parts of the circuits localized differences hidden by the overall scores.

**For this project.** Keep identical budgets and compare the same edits one by one. Equal totals can hide different successes. In Phase 12 we checked which cases changed and separated three-head from four-head interventions.

## Can a weaker reconstruction still teach us something?

[Frank Qiu · Many-to-Many Sparse Routing between Interpretable Features](https://arxiv.org/abs/2612.36334) · submitted 22 December, listed 23 December · preprint

Qiu fitted a sparse map between two sets of learned features. Its weights helped predict intervention effects. A competing transcoder had lower reconstruction error in all 18 comparisons across layers and budgets. Even so, a larger fraction of the sparse map’s edges helped reconstruction than in the correlation-based control. Ranking an entire approximation and testing individual connections answer different questions.

**For this project.** Report both the guarantee and the observed error. The shuffle control’s extra strict matches at the tight threshold prompted a separate check of the typical error in difficult cases.

## Does the choice of baseline or metric change the answer?

[Seungjae Ryan Lee · A Self-versus-Peer Test of Pre-generation Probes](https://arxiv.org/abs/2612.40550) · submitted 24 December, listed 25 December · author reports acceptance at the NeurIPS 2026 AIMO Interpretability Challenge Workshop

On an 8,000-problem comparison, a probe using the target Olmo model’s representation had a rank correlation of 0.350 with its adjusted solve-rate target. A probe using a peer model’s representation reached 0.348. Much of the predictive signal was shared. Prediction alone gives weak evidence of a model-specific mechanism.

[Aishwarya Budhkar and Trishita Dhara · Do XAI Metrics Agree in Digital Pathology?](https://arxiv.org/abs/2612.32789) · submitted 12 December, newly listed 22 December · preprint

Across three image datasets, the preferred explainer varied with the model and the evaluation metric. The experiments used image tiles. The result is indirect evidence about choosing metrics and says little about our transformer’s internal computation.

**For this project.** A control should share everything except the factor under test. We kept the same eligible terms for all three filtered orders and recorded the winner, all scores and the cost of corrections separately.

## Search coverage and exclusions

We checked the [machine learning](https://arxiv.org/list/cs.LG/2026-12), [language](https://arxiv.org/list/cs.CL/2026-12) and [AI](https://arxiv.org/list/cs.AI/2026-12) listings, including a search of replacements, plus full-text arXiv and scholarly web searches covering circuits, XAI, causal interventions, replication, verification and faithful explanations. We compared primary manuscripts, submission histories, titles, author names, version-independent arXiv IDs and available DOIs against the earlier reviews and bibliography. The dates above distinguish submission from listing. We selected the contributions most relevant to the experiment.

**Status.** We reviewed five preprints and two manuscripts reporting acceptance. We could not independently confirm a new peer-reviewed proceedings version or a direct replication of this experiment. Our second fit is an internal reproducibility check. The studies above report their own results.

**Search limits.** We could not inspect the full manuscripts for arXiv 2612.31863 and 2612.31878 or resolve the previously flagged revision of 2608.11197. We excluded them from the findings. The searches do not guarantee complete coverage of revisions.

**Next test.** [The Phase 13 proposal](phase-12.md#proposed-phase-13) asks whether small errors after shuffling came from individually negligible terms or cancellation between larger terms. That distinction needs direct measurements after the forecasts are frozen.

# Review 2026-12-21

**20–21 December 2026 · 13–19 December overlap for indexing delays.** Four new submissions and one revision appeared in the 21 December arXiv listings. The manuscripts were submitted earlier. Their listing dates explain why they enter this review after the 19 December supplement. The strongest lesson for [Phase 11](phase-11.md) is to ask what a control actually rules out. Correctly forecasting a change, identifying its cause and checking the answer against ground truth are three separate tests.

## When another wrong digit helps

[Liuyuan Wen, Haotian Zhang, Wenya Wang, Wenbin Li and Yang Gao · A Wrong Turn in Addition](https://arxiv.org/abs/2612.30827) · v1 submitted 18 December · authors report ICLR 2027 acceptance

In 800 selected addition problems, Qwen3-4B-Instruct-2507 made an early error. The next digit was correct 41.5% of the time when the model read its own mistake. Supplying the right digit raised that figure to 98.38%. Even supplying a different wrong digit gave 89.63% ([Table 1](https://arxiv.org/html/2612.30827v1)). Changing the model's continuation can yield a large improvement without fixing the first error. This measures the next digit on a selected subset.

**Implication.** A random intervention can be informative in its own right. Keep all three rankings and count what each certifies. Our single-output modular addition model cannot test the paper's proposed mechanism for generating a sequence of digits.

## What does an edit-specific choice buy?

[Rifat Rafiuddin and Faria Zarin Subah · SAE-Locked LoRA](https://arxiv.org/abs/2612.31107) · v1 submitted 18 December · authors report ICLR 2027 acceptance

The authors restrict a knowledge edit to sparse features selected for that edit. On CounterFact they report a locality score of 89.5 against 63.7 for ordinary LoRA, with edit success of 99.6 against 99.8. A separate comparison holding the objective fixed gave a smaller gain of 7.5 locality points over principal components (paired 95% interval 6.7–8.3). AlphaEdit had higher locality in the [main comparison](https://arxiv.org/pdf/2612.31107).

**Implication.** The choice of control changes the claim. Phase 11 changes both which units come first and how their weights are summarized. Phase 12 would compare rankings within the same set of units that can affect the particular edit. We reconstruct model outputs here. We do not change the stored knowledge of the model.

## Can one model verify another?

[Mingyu Jin and colleagues · Glassbox for a Black Box](https://arxiv.org/abs/2612.29452) · v1 submitted 16 December · preprint

A probe read the internal activations of an open model as it processed a closed model's reasoning. Across five benchmarks the best attention-head probe achieved mean AUROC 0.824 for detecting incorrect answers, versus 0.789 for prompting the same reader as a judge. Transfer from mathematics was weaker on law and medicine. The [authors](https://arxiv.org/html/2612.29452v1) also flag optimistic single-neuron selection on held-out scores.

**Implication.** This is evidence that a reader can rank errors. The generator's internal mechanism remains unknown. In Phase 11, the analysis has access to the actual model's weights. We report its arithmetic accuracy alongside the fidelity of our reconstruction and retain even the weakest fit.

## What makes a causal explanation composable?

[Shunxing Fan and Jiji Zhang · Characterizing Constructive Causal Abstraction via Intervention Composition](https://arxiv.org/abs/2612.29649) · v1 submitted 17 December · authors report ICLR 2027 acceptance

A mathematical counterexample shows that even a low-level model without causal edges can admit high-level descriptions with very different causal graphs under a strong abstraction criterion. The authors establish conditions under which preserving the composition of interventions constrains the mapping. The [theorem](https://arxiv.org/html/2612.29649v1) depends on the allowed intervention domain.

**Implication.** Even perfect recovery of 17 outputs for five edits would leave open how two proposed high-level causes interact. Future claims should name the interventions they cover and test combinations explicitly. We have no proof of a unique causal abstraction.

## A revised account of transfer between circuits

[Nura Aljaafari, Danilo S. Carvalho and André Freitas · Towards Coherent Mechanistic Interpretability through Inductive Logic](https://arxiv.org/pdf/2605.21303) · v2 dated 18 December · revised preprint

The [May record](https://arxiv.org/abs/2605.21303) used a different title, *From Circuit Evidence to Mechanistic Theory*. The December manuscript recasts the method as learning logical rules from circuits. It compares transferred rules with random and same-layer removals across ten transformers and eleven behaviors. The authors report larger performance drops for the components their rules selected. In a separate classification test the reported performance was comparable to a graph kernel. The logical proofs concern relations between rules. Equivalent model behavior under all interventions remains unproven.

**Implication.** Keep results by checkpoint. A transferable procedure can select different units on every model. Testing whether the same mechanism recurs requires a separate transfer experiment.

## Coverage and exclusions

We searched arXiv full-text results and the [machine learning](https://arxiv.org/list/cs.LG/2026-12), [language](https://arxiv.org/list/cs.CL/2026-12) and [AI](https://arxiv.org/list/cs.AI/2026-12) listings, including replacements, and checked scholarly web results for XAI, mechanistic interpretability, causal interventions, faithful explanations, circuits and verification. Date-filtered search results included older work. We used the dated announcement lists and primary manuscripts to check inclusion, comparing arXiv identifiers without version suffixes, DOIs where available, titles and authors against the reading list and both previous updates. Cross-listings count once.

We could verify three author statements about acceptance, with no independently verified new proceedings publication or independent replication of this project's test in this search. The other two records are preprints. We could see a replacement listing for arXiv 2608.11197, but could not retrieve its manuscript to check what changed. It remains unscreened. Coverage is incomplete and the findings above are the authors' results.

**Project decision.** [The Phase 11 report](phase-11.md) separates planned results from an exploratory count of units with a possible effect. The next comparison would test whether the size of that effect helps order the units once zero-effect units have been removed.

# Phase 10 supplement

**19 December 2026 · Search window 20 November–19 December 2026.** The previous review already covered today. A second search of arXiv and scholarly web results found two additional papers within the same 30 days. Neither is known to have appeared since the first search. We checked titles, authors, versions and arXiv identifiers against the reading list and earlier review. We found no verified new independent replication of the Phase 10 test.

We looked for work on mechanistic interpretability, circuit discovery, XAI, causal interventions, faithful explanations and verification. The results below come from the authors’ studies. The project tests a different model and task.

## Does the replay itself work?

[Soroosh Tayebi Arasteh, Andreas Maier and Daniel Truhn · CRISP](https://arxiv.org/abs/2612.29399) · 17 December 2026 · arXiv v1. The authors report acceptance at ICLR 2027. We reviewed the manuscript.

At a short answer budget of 128 tokens, replaying an unmodified reasoning trace failed the authors’ validity check for 30 of 135 model and benchmark pairs. Another 26 failed the test of whether the intervention changed the recoverable answer. All 22 replay failures retested at 4,096 tokens passed the replay check. The setup itself can change what an experiment appears to show.

**What changes here?** Check that the unedited replay reproduces the model before interpreting a head substitution. Then report whether the winner actually changed. In [Phase 10](phase-10.md) all original replays passed. The joint rule certified 586 of 1,768 edits that changed the winner and 201 of 272 that preserved it. This exploratory comparison of hidden activations does not replicate the reasoning-trace study or establish semantic validity.

## What survives when we show only a few features?

[Bill Kay, Bhaskarjit Sarmah and Stefano Pasquali · A Two-Axis Evaluation Metric for Trustworthiness in Sparse Autoencoders for Mechanistic Interpretability](https://arxiv.org/abs/2612.18644) · 11 December 2026 · arXiv v1 preprint

A sparse autoencoder encodes a model activation using a small number of active features. The authors compared how well the full code reconstructed the activation with how well the features shown to a reader preserved a particular concept. In one example, reconstruction looked ordinary while the four displayed features carried about as much decodable information about that concept as four random features. The loss varied by concept.

**What changes here?** Evaluate the short explanation on its own. Forecasting a winner, recovering all scores and showing a meaningful concept are three separate claims. Phase 10 tested the first two. A seeded random ranking is a proposed Phase 11 control. Even perfect score recovery leaves the concept question open.

## Decision for the next experiment

At the primary setting, 1,198 of 1,253 deferrals missed the empirical target. Better bounds alone have limited room to help at the current forecasts. [The Phase 10 report proposes Phase 11](phase-10.md). It will test which units we choose to correct. The earlier review below records the starting point for Phase 10.

# Review 2026-12-19

**20 November–19 December 2026.** This first review covers 30 days of new work on circuit discovery, causal interventions and explanation fidelity. Three papers suggest different ways to test what happens when an explanation appears to work. The results below come from the authors’ studies. [Phase 9](phase-9.md) uses separate synthetic experiments.

## Does the choice of prompts change the conclusion?

[Liu, Lu and Heng · CircuitPERTURB](https://arxiv.org/abs/2612.20402) · 13 December 2026 · arXiv preprint

A head that matters most on one mix of prompts can lose that position on another. The authors check whether claims about component importance hold across prompt mixes allowed by aggregate logs. Their method can withhold an answer when the evidence is insufficient. A guarantee depends on the allowed mixes and on the comparison being made.

**Project implication.** Keep the head edits separate. As an exploratory check at cap 64, Phase 9 certified 372 of 408 all-head edits and 395 of 408 edits involving heads 1, 2 and 3. Giving those groups different weights would change the pooled rate. This comparison concerns model decisions, a different target from component importance.

## Can we rank units without a single corrupted example?

[Zhang, Zhao, Min and Chen · Beyond Patching](https://arxiv.org/abs/2611.30939) · 23 November 2026 · arXiv preprint

The authors use gradients across paraphrases to identify shared directions and rank units. They compare the method with patching approaches on twelve circuit-discovery tasks in two language models. Recovering familiar components on those tasks leaves open whether the same ranking predicts unfamiliar interventions.

**Project implication.** Compare a ranking learned from repeated formulations with the current bound-based ranking. Freeze both rankings before checking unseen edits and use the same correction budgets. This is a proposed control.

## What does a good reconstruction leave out?

[Ngo and Nguyen · Matryoshka Transcoders and Hierarchy Misalignment](https://arxiv.org/abs/2612.21282) · 14 December 2026 · arXiv manuscript reporting acceptance at NeurIPS 2026

A transcoder predicts a feed-forward layer’s outputs from its inputs. In experiments on Gemma-2-2B, a nested feature hierarchy did not consistently preserve the expected advantage in separating broad features from narrower ones. The loss function influenced which features the hierarchy favored. Transfer to other architectures remains an open question.

**Project implication.** A convincing reconstruction on one measure can hide failures on another. Phase 10 should test both the winning label and the whole score vector. Even a perfect score reconstruction would leave the meaning of individual features open.

## What to test next

[Phase 9](phase-9.md) shows that the winner can be secure long before all scores are reconstructed. The next experiment will test whether a tolerance on every score can be guaranteed while still saving corrections. Report the result by model and edit type, including failed cases. The [reading list](../docs/papers.html) includes related work on formal verification and circuit stability.
