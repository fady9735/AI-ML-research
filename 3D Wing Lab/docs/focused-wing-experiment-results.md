# Focused wing experiment — 2026-10-11

**Question:** When does ML pay off in fixed-area, fixed-span low-speed wing optimisation?

This first experiment compares numerical design quality and computational cost. It does not establish physical aircraft performance.

**Finding:** ML matched the original direct baseline with lower measured full costs. However, drag improvements were not resolved beyond mesh sensitivity, and an exploratory more efficient direct formulation substantially reduced its call count. A general ML advantage has not been established.

## What ran

- Fifty fresh NACA 2412 wing geometries, three prescribed-lift labels each, with frozen geometry-grouped splits.
- Ten frozen lift requests × five optimiser seeds × three methods: 150 timed search/verification runs.
- Fixed span 2.4 m, reference area 0.576 m², zero sweep/dihedral; vary taper and tip twist.
- Direct SLSQP, random search, and polynomial-surrogate differential evolution; verification at matched lift on two refined meshes.
- 465 upfront real VLM label evaluations, no failed label requests; degree 3 selected on validation only.
- Main final-test relative drag RMSE: 0.107%; alpha RMSE: 0.00092°.

## Full costs and verified quality

Values are means across the five complete ten-request sequences. All-in includes the common mesh screen, ML label generation/fitting/loading, search, failed attempts and refined verification. The training cost is fully charged in every replicate, not divided by five.

| Method | Verified requests | Mean all-in calls | Mean all-in time (s) |
| --- | ---: | ---: | ---: |
| direct_slsqp | 50/50 | 1100.0 | 348.55 |
| random_search | 50/50 | 1174.0 | 358.83 |
| surrogate_de | 50/50 | 839.0 | 297.99 |

ML used 23.7% fewer all-in calls and 14.5% less all-in time than this direct finite-difference baseline on the ten-request workload.
Paired mean time saved per ten-request sequence: 50.56 s; 95% seed-block bootstrap interval [40.33, 62.51] s.
This interval describes optimiser-seed variability for one training sample and fixed workload, not uncertainty over all wing designs or machines.
Every ML/direct pair met the declared 2% quality tolerance: **True**. All full call caps held: **True**.

Conditional timing break-even: approximately **6 repeated requests** for the measured algorithm/settings; this extrapolation still needs an actual workload-size sweep.

![Full costs and relative verified drag](assets/focused-wing-comparison.png)

## Does the optimisation improve the starting wing meaningfully?

As an additional diagnostic using the already recorded baseline, its chord-refined drag was within the same 2% direct-method quality tolerance in **50/50** comparisons.
This is not an additional timed competitor. If an unoptimised baseline already meets the quality tolerance, matching an optimiser does not by itself show useful design improvement.
Improvements remained below the measured mesh-change bound in 150/150 verified runs (50/50 for each method).
A mesh-stable feasible design can still have an improvement too small to distinguish from numerical sensitivity. Interpret computational savings separately from aerodynamic gains.

## Independent implementation and new training samples

AeroSandbox agreed within the predeclared 2% drag / 0.2° alpha criteria on **12/12** selected baseline/method cases. Lift was matched again using independently constructed coordinates at the same reference resolution.
Both solvers use VLM assumptions; agreement is numerical consistency, not wind-tunnel/CFD validation.

| Fresh sampling seed | Validation passed | Test relative drag RMSE | Verified ML proposals | Largest ML/direct drag ratio |
| ---: | --- | ---: | ---: | ---: |
| 61022 | True | 0.098% | 3/3 | 1.001911 |
| 61023 | True | 0.117% | 3/3 | 1.000008 |

Supplemental validation/exploration used 1349 additional attempted solver evaluations and 339.22 s. It is reported separately from the timed equal-cap experiment and is not hidden in its speedup calculation.
Fresh-model proposal checks are sensitivity experiments, not additional full-cost timing comparisons. The unchanged physical mesh screen was reused with its original provenance disclosed.

## Exploratory check of the direct parameterisation

After seeing early search-cap exhaustion, an additional SLSQP formulation optimised alpha explicitly under a lift-equality constraint, instead of nesting a root finder inside every shape evaluation. The main results were not changed. It used the same three representative requests, bounds, tolerances and call cap.

| Required CL | Explicit-alpha status | Calls | Time (s) | Original direct time (s) | ML online time (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.53084 | verified | 44 | 19.92 | 25.81 | 16.60 |
| 0.40267 | verified | 44 | 20.30 | 25.05 | 16.44 |
| 0.59079 | verified | 48 | 21.40 | 32.34 | 22.39 |

These are diagnostic online timings from different execution periods, not a new controlled timing experiment. Direct optimisation needs no surrogate training. If its reformulation removes the apparent ML advantage, the main break-even estimate is specific to the original nested-trim baseline and cannot be generalised.

On the original ten-request workload, ML additionally pays about 5.30 s and 46.5 upfront label calls per request. Comparing only the online-time columns would hide this cost.
The explicit-alpha checks converged with substantially fewer calls than the original direct formulation. A full repeated-seed, randomised-order comparison against that formulation is needed before claiming a general ML advantage.

## Research interpretation and next experiment

This is a narrow result for an isolated rigid low-speed wing, prescribed lift, fixed aspect ratio and these particular search budgets. SLSQP uses finite-difference gradients and may exhaust its cap; compare an analytic-gradient direct solver before claiming superiority over a strong direct method.
Methods ran in a fixed order within each request with one numerical thread. Hardware/thermal/cache effects and execution-order bias should be tested with randomised method order in a follow-up experiment.
The next useful refinement is to resolve aerodynamic differences below the current mesh sensitivity and include a baseline-only competitor. Then measure actual repeated-request workloads and uncertainty across more independent training samples. Keep failed outcomes and charge all work consistently.

The original application models and Word documents are preserved. The focused study model is separate and has not been installed in the web app.

## Reproduction and records

- Protocol and main commands: [focused study guide](../research/focused_wing/README.md).
- Predeclared supplemental checks: [robustness protocol](../research/focused_wing/robustness-protocol.md).
- Local main records: `results/focused-wing-study/`, including raw labels, per-run attempts, full budgets and figures.
- Local supplemental records: `results/focused-wing-study/robustness/`.
- Runners: `research/focused_wing/strengthen.py`, `direct_parameterization.py`, then `summarize.py`, after the main benchmark completes.
