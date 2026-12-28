# Resolution and derivative study

Study protocol dated 12 October 2026. All quantities below are actual solver outputs or measured costs; no aircraft or experimental validation is claimed.

## Reference resolution

| Joint mesh refinement | Maximum ratio change | Maximum absolute drag change | Passed |
|---|---:|---:|---|
| [40, 24] → [48, 32] | 0.04715 percentage points | 0.2564% | True |

The gates are 0.05 percentage points in paired candidate/direct drag ratio and 0.5% in absolute drag. Every one of the 100 earlier request conditions is checked; these are empirical sensitivity limits, not error bounds.

The aerodynamic backend import measured 0.216 s and is already included once in the common resolution total of 3057.8 s. Per-request timings exclude process startup. Startup, reporting and controller overhead during the resumed worker session are captured by the managed supervisor's observed wall time in `diagnostics/supervisor-result.json`, separately from workload totals; those wall times are not added again. This telemetry covers the resumed session, not the entire earlier interrupted campaign or total project effort.

## Result

The campaign retained 4,500 request/method records: 9 competitors, 5 optimiser seeds and all 100 requests for every seed. 3 fresh training samples produced 6 frozen models. Integrity checks passed: **True**. Complete workload coverage: **True**, with 270 summaries and 15 seed/dataset comparisons per family and workload.

Journal-based timing checks passed: **True**. Every typed canonical operation was inspected, by phase: {'audit': 2218, 'benchmark': 62491, 'resolution': 2093, 'training': 2747}. No unresolved clock gaps, unfinished operations or missing operation timers were found in the canonical journals. This check compares recorded operation durations with host timestamps and, where available, enclosing timers; it does not independently verify every interval of fitting, acquisition or bookkeeping outside solver operations. Evidence and the 10 s discrepancy threshold are recorded in `timing-validity.json`. Any unresolved timing issue withholds elapsed-time savings; calibration or training discrepancies require clean replacement of their affected phase.

These timings describe the bounded-memory implementation in `resolved_serial`. Each competitor retains private mathematical caches and warm starts while inactive numerical problem instances are released. Rebuilding live solver state, release and collection costs are charged inside its timed request; any resulting extra physical execution is journalled and capped. The resolution screen also keeps only one mesh problem active at a time. On the largest forward-only mesh, velocity-matrix evaluation uses bounded row blocks of the installed solver arithmetic; analytic derivative evaluation retains its original graph. Setup, rebuild and release work is charged where recorded. The comparison measures this implementation rather than asserting cost equivalence with either stopped campaign. Process startup/import time lies outside per-request timings; any recorded startup/common-resolution charge and supervisor wall-clock telemetry are disclosed separately.

- **Uniform**: no tested workload passed every quality, resolution and time-saving gate across all 15 seed/dataset comparisons.
- **Targeted**: first qualifying tested workload is 50 requests, across all 15 seed/dataset comparisons.

A qualifying time saving must beat both direct implementations after paying the recorded data-generation costs (including validation/test labels and acquisition), fitting/selection costs and model-loading costs. Final holdout scoring, model-freeze and other bookkeeping outside those timers are excluded from workload totals; resumed-session overhead is disclosed separately by the supervisor. Common resolution setup is added equally to each comparison. Break-even is a tested prefix, never an interpolated or average-only threshold.

The qualifying result is an **elapsed-time break-even**, not a robust reduction in forward evaluations. At 100 requests, uniform models use fewer forward attempts than both direct methods in **0/15** comparisons and targeted models in **2/15** comparisons. Neither family has a tested workload with forward savings against both directs in all 15 comparisons. Derivative batches and their nested adjoint right-hand-side solves are different costs, not additional equivalent forward calls.

## Model errors

| Model | Forward attempts | Validation drag RMSE | Test drag RMSE | Test maximum error | Test alpha RMSE | Validation gate |
|---|---:|---:|---:|---:|---:|---|
| uniform-81021 | 466 | 0.0949% | 0.0994% | 0.2739% | 0.000733° | True |
| targeted-81021 | 449 | 0.1254% | 0.1198% | 0.3640% | 0.001190° | True |
| uniform-81022 | 467 | 0.0927% | 0.1545% | 0.4885% | 0.001504° | True |
| targeted-81022 | 455 | 0.0997% | 0.1706% | 0.4792% | 0.000924° | True |
| uniform-81023 | 461 | 0.0803% | 0.0911% | 0.2470% | 0.001555° | True |
| targeted-81023 | 449 | 0.0997% | 0.0950% | 0.2102% | 0.001022° | True |

Each method has 35 training shapes, seven validation shapes and eight test shapes, with three lift levels per shape. All operating points of a shape stay in one split. All six selections were frozen before final test scoring; test scores did not guide refitting.

## Full 100-request workloads

Ranges below span the five optimiser seeds. ML ranges additionally span the three fresh datasets. Seconds exclude the common resolution setup solely to make the table readable; that setup is included in the machine-readable totals.

| Method | Total time range | Forward attempts range | Derivative batches range | Quality passes range | Valid time wins |
|---|---:|---:|---:|---:|---:|
| baseline | 205.9–256.3 s | 178–178 | 0–0 | 0–0/100 | 0/5 |
| direct_adjoint | 1,092.0–1,269.1 s | 1,177–1,300 | 350–388 | 100–100/100 | 0/5 |
| direct_fd | 581.2–941.1 s | 2,284–5,555 | 0–0 | 100–100/100 | 0/5 |
| uniform | 389.4–473.6 s | 1,300–1,324 | 0–0 | 100–100/100 | 5/15 |
| targeted | 389.7–475.6 s | 1,287–1,310 | 0–0 | 100–100/100 | 15/15 |

![Full cost across tested workloads](assets/focused-wing-resolved-serial-cost.png)

The figure compares recorded training plus loading and online time against direct online time and excludes the equal common resolution constant. Add that constant to both sides when comparing workload totals. Supplemental audits, archived work, controls and unmeasured bookkeeping remain separate research costs, so these ratios are not percentage savings in total project effort. Lines are medians; shading is the full observed seed/dataset range, not a confidence interval. A time ratio below one is necessary but insufficient for a qualifying result.

## Larger-mesh audit

![Fine-mesh drag quality](assets/focused-wing-resolved-serial-quality.png)

The supplemental audit re-trims every design at every one of the 100 conditions for the first optimiser seed. It covers all six models and both direct alternatives. The other four seeds are verified at the selected reference but do not have an independent larger-mesh audit; robustness remains bounded by that scope.

All six models pass the 0.2% finer-mesh quality criterion for all 100 audited requests. However, uniform-81021 and uniform-81023 narrowly exceed the separate 0.05 percentage-point paired-ratio sensitivity gate (0.05054 and 0.05119 percentage points). Their disqualification at the full workload explains why the uniform family has no qualifying break-even despite lower recorded time than both directs. The first-seed audit gate supports all workload comparisons; it is not a separate finer-mesh validation of each of the other four seeds.

| Model | Finest quality passes | Maximum paired ratio change | Maximum absolute drag change |
|---|---:|---:|---:|
| uniform-81021 | 100/100 | 0.05054 percentage points | 0.2598% |
| targeted-81021 | 100/100 | 0.04642 percentage points | 0.2573% |
| uniform-81022 | 100/100 | 0.04995 percentage points | 0.2558% |
| targeted-81022 | 100/100 | 0.04980 percentage points | 0.2549% |
| uniform-81023 | 100/100 | 0.05119 percentage points | 0.2529% |
| targeted-81023 | 100/100 | 0.04790 percentage points | 0.2594% |

## Accounting and failures

Common resolution screening: 2,093 forward attempts and 3057.8 s. Supplemental audit: 2,218 forward attempts and 3583.3 s. These are research costs, separately visible from the timed online comparisons.

Campaign physical starts: {'forward': 63852, 'derivative_batch': 1899, 'adjoint_rhs': 3798}. Failed operations: {}; unfinished operations: {}. Including stopped campaigns, the matcher pilot and all documented solver controls, starts are {'forward': 88626, 'derivative_batch': 2634, 'adjoint_rhs': 5266}.

Failed request records: 0. Budget-limited searches retained: 110. All attempts, including failures, are charged. A started derivative batch contains its separately counted adjoint RHS solves; these are not additive equivalent forward calls.

Attempt-start records are fsynced before numerical execution. Separate outcome records preserve successful values and failures. Interrupted operations remain charged and never become labels. Stopped campaigns, matcher experiments and solver controls are listed explicitly in the frozen `prior-campaign-accounting.json`. Every prior journal root, file hash, start count, failure and unfinished count is verified before inclusion. Prior stopped-campaign exit causes follow the preserved interruption evidence; no memory or aerodynamic failure is inferred from an unexplained exit. Every such reservation remains charged in supplemental accounting and cannot supply a numerical label or an inferred duration. Supplemental unfinished work does not invalidate the separately completed canonical campaign.

## Interpretation and reproducibility

Search and training use 24×16 panels for every method. Quality is assessed after fresh lift matching at the selected larger reference, followed by the audit mesh. This multi-fidelity design compares achieved verified candidates; it does not prove they are globally optimal on the larger mesh. Taper, twist and incidence are bounded, and lift residuals must be within 1e−5.

The aerodynamic model is an isolated rigid NACA 2412 wing, fixed span/nominal area and incompressible induced drag only. It cannot validate total drag, stall, transonic effects, structures or complete aircraft. Numerical agreement and speed gains cannot establish physical accuracy. Five optimiser seeds and three training datasets are repeated samples, not 15 wholly independent physics experiments; direct outcomes are shared across dataset comparisons but fully charged each time.

Reproduce with `.venv/bin/python -m research.focused_wing.resolved_serial.run all`. Completed checkpoints are provenance-checked. Do not resume an interrupted timing block as if its unfinished work were free; archive and repeat that fixed block. See `research/focused_wing/resolved_serial/protocol.md`, `results/focused-wing-resolved-serial/manifest.json`, `workload-summary.json`, `verification.json`, `accounting.json`, `searches/` and `journals/` for the locked settings, all 270 workload summaries and exact physical attempts.

Training generation uses a fixed order, uniform then targeted, within every dataset. Setup, execution order and differing trim counts can affect its elapsed cost; these observations cannot establish an intrinsic acquisition-speed advantage. Previous follow-up accounting remains bounded at 15,965–16,085 attempted calls, including 1,700 discarded recorded calls / 295.02 s and an unlogged fatal request bounded at 0–120 calls. Those historical bounds remain separate from the exact journal starts of the current research. Previous Word documents, reports and installed application models are preserved by SHA-256 checks. The new models are research artifacts; they are not silently deployed into the application.

Python validation before the campaign: 119 tests passed, including 30 new research tests. The new tests cover derivative agreement, independent fine verification, bounded lift matching, crash-safe counts and full-cost quality decisions. Website code was not changed.

### Preserved and supplemental physical work

Each row is a disjoint journal root. Counts come from actual attempt starts; the frozen inventory is a proof of these same files and is not a second bill.

| Item | Forward starts | Derivative batches | Adjoint RHS starts | Failed starts | Unfinished starts |
|---|---:|---:|---:|---|---|
| stopped_original_campaign | 18,578 | 527 | 1,054 | {} | {'forward': 1} |
| original_development_probes | 13 | 2 | 4 | {} | {} |
| original_memory_controls | 9 | 0 | 0 | {} | {} |
| matcher_pilot | 357 | 0 | 0 | {'forward': 1} | {} |
| stopped_lean_campaign | 55 | 0 | 0 | {} | {'forward': 1} |
| lean_memory_controls_v2 | 74 | 4 | 8 | {} | {} |
| lean_memory_controls_v3 | 12 | 0 | 0 | {} | {} |
| campaign_memory_solver_controls:memory-probes-v4 | 89 | 2 | 4 | {} | {} |
| discarded_timing_block:round-01/seed-51 | 5,587 | 200 | 398 | {} | {'derivative_batch': 1} |

Prior journal proofs match: **True**. All roots and physical attempt IDs are disjoint: **True**. Prior inventory SHA-256: `127205d0cdc7a44c5784a4be8b2894a83b48eecbd840685c9011548fd2ad0eb0`. These starts are paid research effort, excluded from canonical timing comparisons. Unknown exit causes and unfinished durations are never inferred.

Timing verification/recovery: `.venv/bin/python -m research.focused_wing.repair_resolved_serial_timing`. The controller can wait alongside the main worker, acquires its writer lock after completion, and repeats entire affected benchmark seed blocks using frozen models/settings with fresh private caches. All discarded work is retained and charged. It withholds elapsed-time savings if calibration, training or audit timing remains ambiguous; it never silently reuses those phase timings.

## Timing validity and recovery

The journal-based timing scan inspected every typed operation in all canonical phases: {'audit': 2218, 'benchmark': 62491, 'resolution': 2093, 'training': 2747}. No canonical clock discrepancy remained. The one archived recovery round repeated the entire **interrupted seed-51 block**, using unchanged source, models, schedules, seeds and budgets with fresh private caches. It was not triggered by a detected clock gap: that archive's `recovery.json` records an empty `clock_gaps` list. The earlier worker's exit cause is unknown. Discarded records and attempts remain under `timing-recovery/round-01/seed-51/`: 5,587 forward starts, 200 derivative-batch starts and 398 nested adjoint-RHS starts, including one unfinished derivative batch. These are paid supplemental work, excluded from canonical workload timings. Final journal-based timing checks passed: **True**.

Including discarded timing blocks, the matcher pilot and development probes, typed physical starts are {'forward': 88626, 'derivative_batch': 2634, 'adjoint_rhs': 5266}. Supplemental audit values are reused only for identical, already verified design/lift pairs; changed geometries are solved again.

Training data were generated in a fixed order (uniform then targeted). Setup, execution order and differing trim counts can affect measured training cost. These results cannot establish an intrinsic timing advantage of targeted acquisition. The larger-mesh audit covers the first optimiser seed only.
