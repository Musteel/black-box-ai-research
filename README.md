# Black-Box AI Research

Can we explain a neural network well enough to predict what happens when we change it?

This research site reports thirteen experiments, from tracing a four-neuron XOR model to checking which decisions and scores can be guaranteed after an intervention on a transformer. The experiments use synthetic inputs. Each result refers to the trained networks and interventions described in its report.

[Live site](https://musteel.github.io/black-box-ai-research/) · [Research updates](research/updates.md) · [Research roadmap](research/roadmap.md) · [Reading list](research/papers.json) · [All research files](docs/files/) · [Checksums](docs/SHA256SUMS.txt)

## Research reports

| Phase | Question | Files |
| --- | --- | --- |
| [01 · XOR](research/phase-1.md) | Can every input and ablation be reconstructed? | [Notebook](docs/files/phase-1/) |
| [02 · Attribution](research/phase-2.md) | Can a bit with zero credit still change the prediction? | [Notebook and comparisons](docs/files/phase-2/) |
| [03 · Activation patching](research/phase-3.md) | Can four neurons transfer a decision? | [Notebook and interventions](docs/files/phase-3/) |
| [04 · Modular addition](research/phase-4.md) | What happens when two frequency components are removed? | [Notebook, split, checkpoints and scores](docs/files/phase-4/) |
| [05 · Fourier steering](research/phase-5.md) | Will a one-step change in two waves move the answer by one? | [Notebook and replays](docs/files/phase-5/) |
| [06 · Attention circuits](research/phase-6.md) | Which interactions reconstruct a squaring layer? | [Notebook and models](docs/files/phase-6/) |
| [07 · ReLU gates](research/phase-7.md) | Which switches explain the missing score terms? | [Notebook, weights and results](docs/files/phase-7/) |
| [08 · Eight-unit explanations](research/phase-8.md) | When is a winner safe despite omitted corrections? | [Notebook, budgets and cases](docs/files/phase-8/) |
| [09 · Adaptive stopping](research/phase-9.md) | How soon can we certify a winner, and what detail do we lose? | [Notebook, models, budgets and cases](docs/files/phase-9/) |
| [10 · Score guarantees](research/phase-10.md) | Can we certify the winning class and every score? | [Notebook, models, budgets and cases](docs/files/phase-10/) · [Python](research/run_phase10.py) |
| [11 · Unit selection](research/phase-11.md) | Does ranking units for each edit improve coverage? | [Notebook, models, budgets and cases](docs/files/phase-11/) · [Python](research/run_phase11.py) · [Plan](research/phase-11-plan.md) |
| [12 · Filtering and ranking](research/phase-12.md) | Does sorting matter after excluding units with zero effect? | [Notebook, models, paired results and cases](docs/files/phase-12/) · [Python](research/run_phase12.py) · [Plan](research/phase-12-plan.md) |
| [13 · Omitted contributions](research/phase-13.md) | Do large effects cancel in successful random forecasts? | [Notebook, models and results](docs/files/phase-13/) · [Python](research/run_phase13.py) · [Plan](research/phase-13-plan.md) |

### What the latest result means

In [Phase 13](https://musteel.github.io/black-box-ai-research/phase-13.html) the first shuffle matched 30 of 498 difficult edits at a per-score tolerance of 0.0001. Magnitude ranking matched 14. None of the 30 needed cancellation. The shuffle had a higher median error and fell behind at tolerance 0.1. The models got 98 of 408 unedited sums right.

The [26 December review](research/updates.md#review-2026-12-26) distinguishes one survey record from two older preprints now checked in full. [Phase 14](research/phase-13.md#proposed-phase-14) would test a selection rule based on how many units might contribute.

### Previous results

In [Phase 12](https://musteel.github.io/black-box-ai-research/phase-12.html), skipping hidden units with zero possible contribution raised coverage from 636 to 1,093 of 2,040 edits at a cap of 64 and a per-score tolerance of 0.0001. Sorting the remaining units by magnitude added no certificates there. At tolerance 0.1, it gained 38 and lost two. All tested certificates held. The six models correctly answered only 160 of 408 unedited sums.

The [25 December 2026 review](research/updates.md#review-2026-12-25) covers seven newly listed studies. [Phase 13](research/phase-13.md) investigated why some randomized forecasts were unusually accurate.

In [Phase 11](https://musteel.github.io/black-box-ai-research/phase-11.html), the per-edit ranking certified the winner and every score in 1,245 of 2,040 edits, compared with 893 for a shared list and 866 for a random order. All 352 additional certificates came from triples of attention heads. The three orders tied on all-head edits. At a cap of 64 and tolerance of 0.0001, the new ranking averaged 51.74 corrections. The models got 188 of 408 unedited sums right.

The [21 December 2026 review](research/updates.md#review-2026-12-21) covers four newly listed manuscripts and a revision. [Phase 12](research/phase-12.md) tested whether the order matters once units with zero potential for each edit are excluded.

In [Phase 10](https://musteel.github.io/black-box-ai-research/phase-10.html) we could certify 1,767 winners, but only 787 of 2,040 edits also had all 17 centered scores guaranteed within 0.0001 at cap 64. The joint rule saved 0.32% of exact corrections. Of 1,253 deferrals, 1,198 missed the target after inspection. All certificates held. Only 38 of 408 original sums were correct. Reconstructing these models can reproduce their mistakes.

The [19 December 2026 supplement](research/updates.md#phase-10-supplement) adds two papers to the original review. It motivated the shared and random controls in Phase 11.

In [Phase 9](https://musteel.github.io/black-box-ai-research/phase-9.html), both policies certified 1,927 of 2,040 edited predictions at a cap of 64. Both deferred 113 times with zero false certificates. Checking after each batch of eight used 53.8% fewer exact terms. Early stopping matched the winner and every centered score within 0.0001 in 152 cases, compared with 1,309 for the fixed budget. These counts measure fidelity to the edited model. They do not establish mathematical competence, human understanding or faster inference.

The [19 December 2026 review](research/updates.md#review-2026-12-19) discusses three papers that motivated the score test.

## Reproducibility

Open [docs/index.html](docs/index.html) in a browser after downloading the project. The site includes local copies of the plots and thirteen interactive experiments. The main pages work offline. The links to scholarly publications and GitHub require an internet connection.

Open the notebook for a phase in Jupyter. Put its matching ZIP beside it, still zipped, when the notebook requests a checkpoint archive. Follow the setup cell and choose the supplied settings before varying a seed or budget. See the individual reports for selection criteria, held-out tests and version details.

## Update the site

The static website lives in [docs](docs/). Each report lives in `research/phase-N.md`. Its first paragraph is the abstract. The corresponding entry in [studies.json](research/studies.json) supplies its title, index entry and summary figure. Each report links an interactive figure in `research/experiment-N.html` and ends with the original research files. The [research agenda](research/roadmap.md) connects the reports and outstanding questions. The individual HTML pages are generated by [tools/build.py](tools/build.py). The shared CSS, JavaScript and fonts live under [docs/assets](docs/assets/). The generator uses Python 3 and Pandoc 3. Run from the repository root.

```sh
python tools/build.py
python tools/check.py
python -m http.server 8000 --directory docs
```

Open [the local preview](http://localhost:8000). If adding new results, review their provenance and remove any private metadata before rebuilding. Commit source and generated pages together. The test script checks local links, anchors, downloads, ZIP integrity and checksums. The current snapshot is self-contained and has no external runtime dependencies.

## GitHub Pages

The publishing source is the **main** branch and the **/docs** folder. Select **Settings → Pages → Deploy from a branch** and use those values. The empty .nojekyll file keeps GitHub Pages from reprocessing the generated site. The [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) describes this setup. If you fork the project, update the GitHub repository address in the generator and rebuild.

## Sources and fonts

The paper index links to original publications. Lab results come from the supplied experiments. DM Sans, DM Mono and Fraunces are bundled with their SIL Open Font License texts under [docs/assets/fonts](docs/assets/fonts/).
