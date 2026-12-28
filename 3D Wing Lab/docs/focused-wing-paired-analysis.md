# Paired cost and uncertainty analysis

This follow-on analyzes the completed frozen wing study without running solvers or refitting models. It verifies published completion/timing/accounting flags and all 270 unique workload summaries; it does not repeat the underlying full journal audit.

## Method

Independent resampling of optimiser-seed and training-dataset axes with replacement; shared direct outcomes remain paired by seed.

Arithmetic mean of paired ratios/differences, not a ratio of pooled totals.

There are 10,000 draws, fixed random seed 104729. Intervals are exploratory percentile intervals of mean cost statistics. Five optimiser seeds and three datasets provide limited resampling support; these are not significance tests, bounds on physical accuracy or 15 independent experiments.

Recorded upfront generation (including validation/test labels and acquisition), fitting/selection and loading are included in each model comparison. Final holdout scoring and bookkeeping outside recorded timers are excluded. Both calibration-inclusive and calibration-exclusive costs are reported. Audit, interrupted/recovery work, controls and historical bounds are separately disclosed, never arbitrarily allocated to individual models. Forward attempts, derivative batches and nested adjoint-RHS starts remain different units.

## Full 100-request comparisons

Ratios below one favor the surrogate. Each row contains 15 paired seed/dataset comparisons. Means are descriptive; gates and wins are reported separately.

| Family / comparator / scope | Mean time ratio [exploratory 95% interval] | Observed time range | Raw / qualifying time wins | Mean forward ratio [exploratory 95% interval] | Raw / qualifying forward wins | All-gate passes |
|---|---:|---:|---:|---:|---:|---:|
| uniform / direct_adjoint / without calibration | 0.3609 [0.3570, 0.3664] | 0.3521–0.3731 | 15 / 5 | 1.0394 [1.0135, 1.0738] | 0 / 0 | 5/15 |
| uniform / direct_adjoint / with calibration | 0.8222 [0.8155, 0.8288] | 0.8102–0.8327 | 15 / 5 | 1.0145 [1.0051, 1.0267] | 0 / 0 | 5/15 |
| uniform / direct_fd / without calibration | 0.5463 [0.4776, 0.6794] | 0.4729–0.8148 | 15 / 5 | 0.3054 [0.2377, 0.4381] | 15 / 5 | 5/15 |
| uniform / direct_fd / with calibration | 0.9023 [0.8820, 0.9366] | 0.8762–0.9704 | 15 / 5 | 0.5147 [0.4472, 0.6455] | 15 / 5 | 5/15 |
| targeted / direct_adjoint / without calibration | 0.3620 [0.3586, 0.3673] | 0.3551–0.3747 | 15 / 15 | 1.0313 [1.0048, 1.0664] | 2 / 2 | 15/15 |
| targeted / direct_adjoint / with calibration | 0.8225 [0.8159, 0.8290] | 0.8120–0.8318 | 15 / 15 | 1.0115 [1.0018, 1.0240] | 2 / 2 | 15/15 |
| targeted / direct_fd / without calibration | 0.5479 [0.4791, 0.6813] | 0.4731–0.8183 | 15 / 15 | 0.3031 [0.2355, 0.4352] | 15 / 15 | 15/15 |
| targeted / direct_fd / with calibration | 0.9027 [0.8824, 0.9370] | 0.8782–0.9710 | 15 / 15 | 0.5132 [0.4457, 0.6439] | 15 / 15 | 15/15 |

![Paired cost uncertainty](/Users/fadybartella/Documents/Ml Aero/3D Wing Lab/results/focused-wing-paired-analysis/paired-cost-uncertainty.png)

## Scope and interpretation

The original quality/resolution gates remain unchanged. The following tested time break-even values are derived by requiring all 15 paired comparisons to beat both directs with all gates passing; they are not thresholds inferred from bootstrap means or intervals.

- **Uniform**: qualifying elapsed-time break-even is **none of the tested prefixes**.
- **Targeted**: qualifying elapsed-time break-even is **50 requests**.

At 100 requests, qualifying forward savings against both directs are uniform: **0/15**; targeted: **2/15**. These counts are separate from elapsed-time wins. A lower elapsed time can coexist with more forward evaluations than analytic direct optimisation.

Primary verification covers all five seeds at 40×24. The 48×32 audit covers the first optimiser seed only; its gate supports the comparisons but is not independent fine verification of all five seeds. Shared direct outcomes and nested workload prefixes remain dependent. These results concern this rigid-wing, incompressible induced-drag implementation, not total drag, aircraft mission performance, physical accuracy or a global optimum.

## Separately disclosed research effort

Common calibration: 2,093 forward starts / 3057.8 recorded seconds. Supplemental audit: 2,218 forward starts / 3583.3 recorded seconds.

Canonical typed physical starts: `{'forward': 63852, 'derivative_batch': 1899, 'adjoint_rhs': 3798}`. Canonical plus documented supplemental starts: `{'forward': 88626, 'derivative_batch': 2634, 'adjoint_rhs': 5266}`. Disjoint prior/controls/interrupted-block counts and historical bounded accounting are retained in `analysis.json`; they are not summed as interchangeable calls or inserted into per-model timings.

## Reproduction

Run from the 3D Wing Lab folder:

```sh
.venv/bin/python -m research.focused_wing.analyze_resolved
```

Outputs: `analysis.json` (family intervals, separate individual-model statistics and input hashes), `paired-costs.csv` (every paired comparison), `family-statistics.csv` and `paired-cost-uncertainty.png`. The original experiment, Word report and installed application models are unchanged.
