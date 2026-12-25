# Phase 12 protocol · 25 December 2026

Fixed locally before fitting or testing. This is an analysis plan without an external preregistration.

**Question.** Does ranking possible correction terms by their maximum impact improve coverage once every ranking can exclude exactly the same zero-effect terms? A separate comparison estimates the effect of exclusion alone.

**Sample.** Use the Phase 11 architecture and training settings on fresh split seeds 1714 and 1715, fit seeds 0, 1, 2 and exactly 6,000 AdamW steps. Retain all six endpoints regardless of arithmetic accuracy. Each split has 221 training inputs and 68 test inputs, including both orders of 34 distinct pairs. For each held-out ordered pair shift the first operand's top two Fourier components by one and replace each triple of head outputs and then all four. Keep all 2,040 edits. No outcome-based exclusions or interim sample changes.

**Controls.** Use the same eleven probes and residual intervals for all policies. Let A be the larger absolute endpoint for each unit and edit, B the centered output matrix. Define S as mean A across edits times mean absolute B across classes. Define M as A for this edit times the largest absolute B across classes. Higher values rank first, with stable index ties. Eligibility is determined without looking at the target output.

- Shared takes S over all units with S > 0. This reproduces the unrestricted Phase 11 control.
- Filtered takes S over units with M > 0 for this edit.
- Magnitude takes M over that same filtered pool.
- Shuffle draws one independent uniform key per edit, input and unit in that order, using NumPy PCG64 seeded with [1200, split seed, fit seed]. Restrict to M > 0. Repeat with 1201–1204 for sensitivity, keeping the original shuffle as the stated control.

**Primary comparison.** At cap 64 and absolute tolerance 0.0001, compare magnitude with filtered on the identical edits. Count paired gains and losses of joint certificates. Compare filtered with shared to isolate exclusion and magnitude with shuffle to assess ordering. Report coverage, strict matches, mean corrections, false winner, score and joint certificates. A strict match requires the same winning answer and all 17 centered scores within tolerance when the actual edited model is revealed. Record the number of cases certified while more than 64 units could contribute. Report triples separately from four-head edits and provide per-fit tables. Treat repeated measurements descriptively.

**Secondary comparisons.** Apply the same tests at tolerance 0.1 and cap 64. Also report the full grid of caps 8, 16, 32, 64, 96 and 128 and tolerances 0.0001, 0.01 and 0.1. Report the range over the five shuffles without pooling them as independent data.

**Stopping and checks.** Every eight ranked positions, stop at the first lower bound on winner lead above 1e-9 and upper bound on maximum score error plus 1e-9 within tolerance. Defer at the cap otherwise. Charge each eligible correction actually applied. Keep probes, sorting and verification outside that count. Require original replay agreement. Freeze all orders and forecasts for each fit before evaluating target outputs. Check interval containment, full correction without stopping for each policy, zero false certificates and a separate NumPy calculation of rankings, bounds and first stops. Report failed checks. Treat 1e-9 as a numerical guard and avoid claims of formal floating-point verification.
