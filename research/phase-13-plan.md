# Phase 13 protocol · 26 December 2026

Fixed locally before fitting or testing. This is a prospective analysis plan without an external preregistration.

**Question.** Does the shuffle advantage in strict matches on difficult edits recur? When a forecast succeeds, did material contributions cancel or were the missing effects negligible? The second question is retrospective. It cannot certify an unseen result.

**Sample and stopping.** Keep the Phase 12 synthetic addition task modulo 17, architecture, split procedure, training settings, Fourier edit, 11 probes and all five target head sets. Use fresh split seeds 1716 and 1717, fit seeds 0, 1, 2 and 6,000 AdamW steps. Retain all six endpoints regardless of accuracy, all 68 held-out ordered inputs per fit and all 2,040 edits. End the experiment after these fits and the specified comparisons. Halt on a failed invariant. Do not select fits, seeds or budgets from outcomes.

**Controls.** Use the Phase 12 filtered shared order and per-edit magnitude order on the same eligible pool. Shuffle by independent PCG64 keys with seed sequence [1300, split seed, fit seed] and repeat separately with 1301–1304. Break ties by unit index. Correct the first 64 eligible units or all if fewer. No early stopping, so tolerances compare the same predictions. Freeze every forecast, selection and interval before revealing target outputs within a fit. Verify unedited replay, all-unit reconstruction, interval containment and an independent NumPy reconstruction to 1e-9. Include constructed controls for exact zero, tiny residual, large cancellation, mixed small terms and failed reconstruction.

**Primary endpoint.** Difficult means more than 64 eligible units before inspection. Compare first shuffle versus magnitude on the same difficult edits. A strict match requires the correct edited winner and maximum absolute error E across 17 mean-centered scores at most 0.0001. Count paired gains, losses and net by fit and overall. Compare with filtered. Report winner agreement, median and worst E, and prospective joint certificates (winning margin lower bound above 1e-9 and maximum score radius plus 1e-9 within tolerance). Check for false certificates. Treat repeated edits descriptively.

**Diagnosis after reveal.** For omitted correction d[j,c] to score c, compute the absolute signed sum per score, the sum of absolute contributions per score and the largest single absolute contribution. Denote the respective maxima E (checked against direct replay), A and L. Record each score for difficult strict matches. Classify strict matches in this order.

1. Numerically silent if A <= 1e-9.
2. Small in total if A <= tolerance but above the guard.
3. Small terms with cancellation if L <= tolerance < A.
4. Large terms with cancellation if L > tolerance.

The last two need cancellation to pass the score test. Report counts for all strict matches and for shuffle gains over magnitude. A strict match with a near tie may depend on the winner test too.

**Sensitivity.** Report all edits, difficult triples and difficult four-head edits, individual fits, each shuffle and thresholds 0.01 and 0.1. On difficult edits count units with any contribution above 1e-9. Given m such units among n eligible, compute the chance a uniform sample of 64 covers every one as C(n-m,64-m)/C(n,64), zero for m > 64. Compare the sum of these probabilities with actual counts of full coverage. This uses information revealed after the forecast and is distinct from a probability of a strict match. No independent-sample inference.
