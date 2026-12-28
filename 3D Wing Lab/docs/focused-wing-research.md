# When does machine learning pay off in low-speed wing optimisation?

The [strong-baseline follow-up results](focused-wing-followup-results.md) now
cover the more efficient direct formulation, targeted data collection, measured
workload prefixes and joint mesh checks. Its [separate prospective protocol](../research/focused_wing/followup/protocol.md)
preserves the initial experiment described below. Numerical quality rankings
remain mesh dependent; no physical or general ML advantage is claimed.

The first experiment has now run using this protocol. Read
[the measured results and limitations](focused-wing-experiment-results.md)
alongside this plan; the initial protocol and thresholds are retained.

## Research question and hypothesis

For a rigid isolated wing with fixed span and planform area, when can a surrogate
find taper/twist designs with induced drag comparable to direct VLM optimisation,
at prescribed lift, using less total computation?

The working hypothesis is that a surrogate may repay its upfront cost over
repeated design requests. A finding that the inexpensive direct solver wins is
also a valid result. Neither prediction accuracy nor fast inference alone answers
the question. The previous broad-wing model remains a useful prototype; this
study uses fresh data and does not tune against its inspected final tests.

## Scope and quantities

| Quantity | Starting setting |
| --- | --- |
| Full projected span | 2.4 m |
| Fixed nominal untwisted planform/reference area | 0.576 m² |
| Aspect ratio | 10 |
| Root and tip sections | NACA 2412 |
| Sweep / dihedral | 0° / 0° |
| Taper, tip/root chord | 0.3–1.0 |
| Tip twist | −4° to +2°, linear from zero at root |
| Alpha, matched to required lift | −2° to +10° |
| Training lift coefficients | 0.4, 0.5, 0.6 |
| Design requests | 10 frozen continuous CL values in 0.4–0.6 |
| Conditions | Incompressible VLM, speed 34.03 m/s, Mach setting 0.1 |

Optimise taper λ and tip twist τ. The root chord is
`c_root = 2 S / [b (1 + λ)]`, and `c_tip = λ c_root`, so area and span cannot
increase to obtain a trivial drag reduction. Lift is matched by changing alpha;
alpha is a constrained operating variable rather than an unconstrained way to
reduce drag. Minimise **CD_induced**, subject to `abs(CL - CL_required) ≤ 1e-5`.
The coefficient reference is **fixed S**, even though twisting the camber mesh
slightly changes its projected area. The implementation explicitly uses fixed
reference area for CL and rescales the solver's surface CDi consistently.

This is wing aerodynamic lift matching, not whole-aircraft pitch trim. Pitching
moment, stall, profile drag, transition, wave drag, structures, fuselage, tails
and aeroelastic effects are outside this first comparison. XFOIL remains in the
preserved section workflow; it cannot supply this 3D induced-drag objective.

## Numerical prerequisite

Compare the baseline and four domain corners at all three training lift levels
on 24×16, 48×16 and 24×32 meshes (panels per half-span × chord). Match lift afresh
on each mesh; a fixed-alpha comparison would confound discretisation with lift.
The provisional screen permits at most 2% change in induced drag relative to the
base mesh for each refinement. This is a declared starting criterion, not an
achieved accuracy claim. Sampled agreement does not prove convergence everywhere;
joint refinement and independently generated/solved geometry are later checks.

If this fails, stop the research run. Diagnose mesh/geometry behaviour and revise
the protocol into a new output folder. Do not retrain against unreliable labels
or silently relax the criterion. Explicit pilot mode can exercise the software
but cannot establish a research benefit.

## Data, model and interfaces

1. `Settings` validates the domain and constructs equal-area wings from taper/twist.
2. `ReusableVLM` builds one OpenMDAO problem per mesh; a mesh input is updated for
   successive geometries. Geometry and angle caches use exact floating-point
   keys, preserving the perturbations needed by numerical gradients.
3. `LiftEvaluator` uses bounded secant steps with a bracketed fallback, explicitly
   verifies the lift residual and limits per-design attempts. Unreachable or
   failed states remain failure records, never artificial aerodynamic labels.
4. Fifty fresh Latin-hypercube geometries are frozen into 35 train, 7 validation
   and 8 final test groups before labels are collected. Every lift condition of
   a geometry stays together. Generation resumes atomically saved groups.
5. A study-specific surrogate takes taper, twist and requested CL; it predicts
   matched alpha and `log(CDi / CL²)`. The latter is a physics-motivated scaling
   and positivity transform, not a source of synthetic labels. Degree-2 and
   degree-3 polynomial/Ridge candidates use regularisation 0.0001. Validation
   selects the degree before final test evaluation. No existing app model is replaced.
6. The validation screen requires relative drag RMSE ≤2% and alpha RMSE ≤0.2°.
   Final test errors are reported without changing the chosen model. These small
   pilot cohorts are a starting scaffold, not a statistically final dataset.
7. Optimisation methods propose a design; the real solver ranks feasible designs
   and both refined meshes check the returned best design and baseline.

The module interfaces are `Settings.wing(taper, twist)`,
`ReusableVLM.run(design, alpha)`, `LiftEvaluator.evaluate(design, target_CL)`,
`infer(model, settings, designs, targets)`, and
`search(settings, method, target, seed, allowance, model)`. Records have named
units, statuses, actual calls, timings, target lift and provenance.

## Comparison and cost policy

Compare direct SLSQP, seeded random search, and surrogate differential evolution
with fresh solver verification. All share the same design domain, lift constraint,
baseline and verification rules. SLSQP currently uses finite differences with
step 0.0001 in normalised variables; an analytic-gradient solver is a necessary
future competitor before claiming superiority over the best direct method.

The starting cap is 120 attempted solver evaluations per request. Four bounded
refined-mesh trims (baseline and candidate on each of two meshes) are reserved
inside that allowance. Search and failures count, including endpoint and fallback
lift-matching calls. Exact cached results require no new solve and are disclosed.
The ML allowance additionally deducts `ceil(all_label_calls / request_count)` per
request. **All train, validation and test label calls count**, including failures
and generation sessions on resume. If the remaining allowance cannot support
search plus verification, record `not_affordable`; do not silently waive training.

The common mesh screen is an equal additive setup cost for every method, included
in all-in totals outside the per-request cap. The full cap per method/replicate is
`mesh_setup_calls + request_count × calls_per_request`. Rounded ML allocation can
leave a few calls unused. Training is charged once per repeated-request sequence
and fully again in each seed replicate, never divided by the number of seeds.
The physical dataset is reused across optimiser seeds: these repeats test search
variability, not training-data variability. Repeat training seeds in a later study.

Times use one numerical thread and include solver setup, mesh construction,
optimisation and verification. Report online time separately from generation,
fitting, model loading and common mesh setup. There is no hidden retry or parallel
timing advantage. SLSQP can stop early; budgets are equal caps, not forced waste.

## What constitutes evidence?

For each request and seed record solver-verified drag, lift feasibility, alpha,
failures, actual attempts, elapsed time and numerical sensitivity. A verified
request requires complete refined checks and mesh changes within tolerance.
An improvement is supported only if it persists across all meshes and the base
drag difference exceeds the sum of the measured baseline/candidate mesh changes.
This bound is a conservative screen, not a confidence interval or certified error.

Pair ML with direct SLSQP on the same requests/seeds. Declare comparable quality
only when both are verified and ML drag is at most 2% above direct. This quality
tolerance is separate from the mesh and regression thresholds. Failed pairs
remain in denominators. If every pair is comparable, the full call caps hold and
the run is not a pilot, report a **conditional timing break-even extrapolation**:
`ceil(ML_upfront_seconds / mean_online_seconds_saved_per_request)` when savings
are positive. It applies to these fixed search settings; actual longer workloads
and uncertainty across seeds must be tested before generalising it.

The first comparison is not a global-optimum proof. Independent solver checks,
denser held-out geometry, repeated training seeds, confidence intervals and actual
request-count sweeps are publication milestones rather than invented results.

## Roadmap and completion criteria

- **Numerical reliability:** pass the declared sampled mesh screen; investigate
  remaining joint-refinement and implementation differences.
- **Focused surrogate:** fresh grouped data, retained failures, reproducible
  provenance, validation-only selection and reported untouched final tests.
- **Optimisation usefulness:** all three methods run on frozen requests, repeated
  seeds, counted costs and verified optima; unsuccessful runs are retained.
- **Economics:** paired quality and full-cost results, actual workload sweeps and
  uncertainty; a negative result is acceptable.
- **External checks:** independently verify promising geometries and compare
  stronger direct baselines before adding viscous/structural complexity.

Run instructions are in [research/focused_wing/README.md](../research/focused_wing/README.md).
The prior [wing validation report](wing-validation-report.md) motivates the mesh
prerequisite. Original Word documents remain preserved historical snapshots.

## Technical references

- [OpenAeroStruct aerodynamic optimisation](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/aero_walkthrough.html): fixed-lift drag objective and SLSQP baseline.
- [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html): numerical optimisation and stopping settings.
- [SciPy differential evolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html): global population-based search.
- [SciPy Brent root finder](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html): bracketed lift matching.
- [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data): keep dependent operating points within geometry groups.

Novelty has not been established; a systematic literature review remains necessary.
