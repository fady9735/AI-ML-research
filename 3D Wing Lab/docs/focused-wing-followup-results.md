# Strong-baseline wing follow-up — 12 October 2026

<!-- followup interpretation begin -->

## Main findings

The stronger direct optimiser wins the ten-request comparison once ML training is included. Reusing a surrogate across more requests can repay its upfront cost, provided its proposed designs still meet the stricter quality requirement.

- **uniform ml:** no tested workload met every quality, budget and numerical gate with a full-cost saving.
- **targeted ml:** first qualifying tested workload for fewer total solver calls: **50 requests**; for less total time: **100 requests**. These are the first passing sizes tested, not exact thresholds between sizes.

| 100-request sequence | Full calls | Full time | Requests within 0.2% of direct drag |
|---|---:|---:|---:|
| direct | 2708 | 697.37s | 100/100 |
| uniform_ml | 1781 | 630.98s | 98/100 |
| targeted_ml | 1770 | 632.24s | 100/100 |

Full costs include the common mesh screen and all training/validation/test labels. Every candidate was checked on 32×20; the separate larger-mesh audit covers three predeclared requests. No all-request 48×32 or physical validation is implied.

The 0.2% threshold is a predeclared numerical comparison criterion, not a validated aircraft requirement. A looser engineering requirement could make the starting wing adequate and remove the need for either optimisation method.

![Verified design quality](assets/focused-wing-followup-quality.png)

Targeted sampling should be judged by verified optimisation outcomes, not average regression error alone. On the primary 32×20 grid it meets the quality requirement more often, but the extra finer-grid checks below do not confirm an intrinsic advantage over uniform sampling.

| Ten-request core competitor | Individual requests meeting quality across five seeds |
|---|---:|
| baseline | 0/50 |
| random_search | 29/50 |
| uniform_ml | 50/50 |
| targeted_ml | 50/50 |

The longer workloads have one replicate. Repeat them across seeds and execution periods before treating their timing advantage as general. The post-timing audit cost is disclosed below; adding it equally to each competitor preserves the cost ordering but reduces percentage savings.

## Timing interruption and recovery

The last core seed was interrupted, resumed, then replaced by a continuous run of the **same fixed seed, requests and method order**. The original measurements are archived. Verified drag changed by at most **0 relative**; replacement was triggered by interruption, not performance.

Discarded recovery measurements add **1700 recorded calls / 295.02s** to the research effort, separately from clean per-sequence comparisons. A fatal interruption can lose the in-memory log for one unfinished request; its capped unknown cost is **0–120 calls**. Thus full campaign attempted-call accounting is bounded by **15965–16085**, rather than falsely claimed exact.

The complete 100-request sequence finished before the interruption, so its measured costs and quality were not replaced or reconstructed. Future campaigns should persist attempt journals before solver execution to remove this recovery-accounting uncertainty.

A pre-protocol timing feasibility probe added **12 solver calls / approximately 47.8s**. It is included in the full research-effort accounting above, separately from the frozen comparison.

## Mesh dependence of the borderline quality classifications

After inspecting the quality plot, the two uniform-model misses were rechecked at 40×24 and 48×32. This is a **post-hoc diagnostic**, not a revision of the predeclared medium-grid comparison. No model, threshold or training data was changed.

| Required CL | Uniform excess drag at 32×20 | Uniform excess at 48×32 | Targeted excess at 48×32 | Both pass finest-grid 0.2% criterion |
|---:|---:|---:|---:|---|
| 0.55722 | 0.2121% | 0.1477% | 0.0481% | True |
| 0.59770 | 0.2482% | 0.1829% | 0.0267% | True |

Both uniform cases pass on the finest grid. Thus the primary classification is mesh dependent, and the difference between sampling strategies is not yet a robust accuracy result. The observed primary workload savings remain conditional on its stated solver/verification meshes; stronger claims need all-request finer-grid checks and repeated training samples.

This diagnostic added **60 calls / 116.02s**, included in the full campaign accounting above and separate from predeclared per-sequence cost totals.

<!-- followup interpretation end -->


Question: when does a reusable ML surrogate reduce full computational cost while matching an efficient direct optimiser's numerically verified design quality?

This is a new experiment; the original study and application models are preserved. No physical aircraft-performance claim is made.

## What changed

Direct SLSQP optimises angle of attack explicitly under a lift equality constraint and warm-starts within its own request sequence. An unchanged-wing competitor is included. Method order is randomised before solving, and private solver caches persist within each sequence. Every candidate and baseline is re-trimmed on a joint 32×20 mesh.

Uniform and targeted models each receive a 520-attempt cap and 50-geometry allocation. Targeted sampling uses training-only bootstrap disagreement weighted around predicted optima. Validation selects the final polynomial degree; both models are frozen before final-test scoring.

## Numerical gates

Joint mesh screen passed the predeclared 0.5% final-refinement gate: **True**. Maximum 40×24→48×32 drag change: **0.248%**.

Higher-resolution candidate audit: **15/15** pass the tight gate; **12** gains resolve under the declared paired-mesh criterion. These are three frozen requests, first replicate only; they do not certify every workload request.

## Five-seed ten-request comparison

Full cost includes each model's entire training/validation/test label generation and selection, plus the common mesh screen. Quality means all requests within 0.2% of verified direct drag. Budget means training+online ≤1,200 actual attempted evaluations.

| Method | Mean full calls | Mean full time (s) | Quality-passing seeds | Within-budget seeds |
|---|---:|---:|---:|---:|
| baseline | 150.0 | 248.91 | 0/5 | 5/5 |
| random_search | 1208.0 | 386.27 | 0/5 | 5/5 |
| direct | 422.6 | 289.25 | 5/5 | 5/5 |
| uniform_ml | 701.0 | 360.43 | 5/5 | 5/5 |
| targeted_ml | 690.0 | 359.12 | 5/5 | 5/5 |

Original-wing quality passes: **0/5 complete ten-request sequences**. Direct optimiser success: **49/50**; search-cap exhaustion: **1**. No failed outcome is omitted.

## Training accuracy and cost

| Sampling | Actual label calls | Upfront time (s) | Held-out drag RMSE | Validation gate |
|---|---:|---:|---:|---|
| uniform | 471 / 520 cap | 90.27 | 0.0998% | True |
| targeted | 460 / 520 cap | 88.21 | 0.1169% | True |

Targeted sampling is useful only if its additional acquisition work improves verified outcomes or reduces full cost. A lower prediction error alone is insufficient.

## Actual workload sizes

Five replicates cover 1, 5 and 10 requests; 25, 50 and 100 have one replicate. Prefixes use actual distinct continuous lift requests. No uncertainty interval is inferred for the larger workloads. No baseline/random-search data are fabricated beyond ten requests.

| Requests | Direct full calls / time | Uniform ML full calls / time | Targeted ML full calls / time | ML quality / budget |
|---:|---:|---:|---:|---|
| 1 | 151 / 244.5s | 593 / 335.9s | 582 / 333.9s | uniform_ml: True / False; targeted_ml: True / False |
| 5 | 251 / 262.5s | 641 / 347.0s | 630 / 345.0s | uniform_ml: True / True; targeted_ml: True / True |
| 10 | 377 / 284.5s | 701 / 361.4s | 690 / 360.4s | uniform_ml: True / True; targeted_ml: True / True |
| 25 | 793 / 352.3s | 881 / 403.1s | 870 / 402.5s | uniform_ml: True / True; targeted_ml: True / True |
| 50 | 1413 / 454.4s | 1181 / 472.5s | 1170 / 471.9s | uniform_ml: False / True; targeted_ml: True / True |
| 100 | 2708 / 697.4s | 1781 / 631.0s | 1770 / 632.2s | uniform_ml: False / True; targeted_ml: True / True |

![Measured workload costs](assets/focused-wing-followup-workloads.png)

## Measured break-even

- uniform_ml: first eligible measured call-saving size **None**; time-saving size **None**. Qualifying sizes: calls [], time [].
- targeted_ml: first eligible measured call-saving size **50**; time-saving size **100**. Qualifying sizes: calls [50, 100], time [100].

None means no tested workload passed all quality, budget and numerical gates with lower full cost. These are observed tested sizes, not interpolated thresholds. Larger sizes have only one timing replicate. Mesh-gate failures suppress an advantage claim even if a cost curve looks favourable.

## Higher-resolution paired gains

| Required CL | Method | Finest drag reduction | Last paired-gain change | Tight mesh gate | Gain resolved by screen |
|---:|---|---:|---:|---|---|
| 0.55885 | baseline | 0.0000% | 0.0000 percentage points | True | False |
| 0.55885 | random_search | 0.3448% | 0.0332 percentage points | True | True |
| 0.55885 | direct | 0.5133% | 0.0517 percentage points | True | True |
| 0.55885 | uniform_ml | 0.5158% | 0.0501 percentage points | True | True |
| 0.55885 | targeted_ml | 0.5152% | 0.0484 percentage points | True | True |
| 0.58492 | baseline | 0.0000% | 0.0000 percentage points | True | False |
| 0.58492 | random_search | 0.1633% | 0.0157 percentage points | True | True |
| 0.58492 | direct | 0.4764% | 0.0474 percentage points | True | True |
| 0.58492 | uniform_ml | 0.4764% | 0.0474 percentage points | True | True |
| 0.58492 | targeted_ml | 0.4764% | 0.0474 percentage points | True | True |
| 0.40046 | baseline | 0.0000% | 0.0000 percentage points | True | False |
| 0.40046 | random_search | 0.6116% | 0.0415 percentage points | True | True |
| 0.40046 | direct | 1.0404% | 0.0779 percentage points | True | True |
| 0.40046 | uniform_ml | 1.0511% | 0.0745 percentage points | True | True |
| 0.40046 | targeted_ml | 1.0515% | 0.0741 percentage points | True | True |

All three finest-mesh quality comparisons pass for uniform ML: **True**; targeted ML: **True**. These subset gates also constrain any reported break-even.

## Audit cost and integrity

Post-timing high-resolution audits used **112 additional calls / 197.94s**, reported separately. Conservatively adding this entire audit to every method's workload increases each displayed total by those amounts and does not change the ordering; this is full-campaign accounting, not per-request measured timing.

Completed **520** search records; **520** passed online verification. Attempt/cap/lift accounting errors: **0**. Recorded calls in retained comparisons, training and numerical checks: **14193**. Full campaign recovery accounting is disclosed above.

Failed timed solver attempts: **0**. Preservation hash mismatches: **0** across 9 original documents/models/results.

Shared audit baselines save physical evaluations; the supplemental total is not a fair per-method timing comparison. Methods never share caches during the timed benchmark. Resumed-cache loading/setup is charged to subsequent work; interrupted timings should be treated as a separate execution condition.

## Limits and interpretation

This remains a two-variable induced-drag VLM study. Numerical consistency does not demonstrate CFD/wind-tunnel agreement, profile-drag savings, stall resistance, structural feasibility or whole-aircraft benefit. Finite-difference SLSQP may still be weaker than an analytic-gradient direct solver. Training-seed robustness of adaptive sampling and five-seed large-workload repetitions remain future work.

A starting wing that already passes the tighter quality threshold reduces the practical reason to optimise. If direct optimisation wins after its reformulation, report that result instead of adding complexity merely to force an ML win.

Protocol and reproduction: [follow-up protocol](../research/focused_wing/followup/protocol.md), [research guide](../research/focused_wing/README.md). Raw records: `results/focused-wing-followup/`, including frozen manifest, all attempts, final models, workload assessment and fine audit.
