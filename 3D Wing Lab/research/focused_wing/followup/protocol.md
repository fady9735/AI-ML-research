# Prospective follow-up protocol — 12 October 2026

Question: for repeated prescribed-lift wing design requests, when does a reusable
ML surrogate reduce full computational cost while matching a more efficient
direct optimiser's numerically verified design quality?

The previous study and application models remain unchanged. This protocol is
frozen before follow-up labels or benchmark results are generated. This is still
isolated-wing, incompressible, induced-drag-only VLM, not aircraft validation.
Span 2.4 m, nominal reference area 0.576 m², NACA 2412, taper 0.3–1.0,
tip twist −4–2°, alpha −2–10°, CL 0.4–0.6; all previous physical settings remain.

## Numerical resolution

Search/labels use 24×16 panels (half-span×chord). Every online result is freshly
lift matched on a **jointly refined 32×20** mesh, with both its candidate and the
starting wing evaluated. No fixed-alpha drag comparisons. Online absolute drag
mesh-change gate remains 2%; it is a sensitivity gate, not proof of accuracy.

A separate mesh screen evaluates the starting wing at three CLs and four domain
corners at CL=0.5 on 24×16, 32×20, 40×24 and 48×32. The predeclared tighter audit
gate is a maximum 0.5% absolute-drag change from 40×24 to 48×32. A failed gate
remains failed; tolerances will not be increased to manufacture a pass.

After the timing runs, independently re-match the lowest, middle and highest CL
among the first ten requests, first replicate only, for **all five methods** on
40×24 and 48×32. Thus higher-resolution candidate checks are a declared subset,
not a claim that all 100 requests were checked on the largest mesh. Record the
common baseline as well. Report both absolute CD sensitivity and sensitivity of
the paired reduction 1−CD(candidate)/CD(baseline). A subset gain is called
resolved by this screen only if all mesh gains are positive, the finest gain
exceeds the last-two-mesh gain change plus a fixed 0.05 percentage-point margin,
and both designs pass the 0.5% audit gate. This is an empirical mesh sensitivity
criterion, not a rigorous discretisation error bound or physical validation.

## Training: uniform versus targeted data

Two models get the same 520-attempt cap and 50-geometry allocation each: twenty
common initial training shapes, fifteen added training shapes, seven validation
shapes and eight final-test shapes. Three lift-matched labels per shape. Count
ALL splits, failed attempts, initial fits, committee fits and acquisition time.
Identical initial/held-out coordinates do not justify omitting their cost for
either method. Generate separately, with separate solver caches/costs.

Uniform uses fifteen pre-frozen additional Latin-hypercube shapes. Targeted adds
five shapes in each of three rounds. A five-member bootstrap polynomial committee
uses **training labels only**. Its acquisition pool is 1,024 pre-frozen candidate
shapes plus its surrogate's three predicted optima, one per training lift level.
Rank by maximum disagreement in log(CDi/CL²), adding an optimum-region weight;
greedily enforce separation from existing and new points. If separation excludes
all points, use deterministic max-distance fallback. Committee disagreement is
a heuristic, not calibrated predictive uncertainty.

Final degree 2 or 3/Ridge alpha 1e−4 is chosen using validation only. Freeze both
models before unsealing final tests. No selection, acquisition or retuning uses
test labels. Keep all operating points of a geometry in the same split. A failed
label/gate is recorded and cannot be silently replaced or waived. Because trim
effort can vary, equal allocated caps need not mean identical calls used.

## Strong baseline and measured workloads

Methods: unchanged starting wing; random search; SLSQP directly optimising
taper, twist and alpha with a CL equality constraint; uniform-trained surrogate;
targeted-trained surrogate. Direct variables are normalised, finite-difference
step 1e−4, ftol 1e−8, maxiter 60. It may warm-start from the previous verified
design within its own sequence, just as a reusable surrogate spans requests.
Objective/constraint share exact cached solver results. Analytic gradients are
not implemented, so this is a stronger baseline, not the strongest possible one.

All methods run the same first ten requests in five seed replicates. Only the
first replicate continues the three optimisation methods (direct, uniform ML,
targeted ML) through 100 **fresh continuous** CL requests. Prefixes 1,5,10,25,50,100
give actual measured workload sizes, not multiplication of one mean timing.
Long-workload results have one replicate; no five-seed confidence interval will
be attached to sizes 25–100. Baseline and random-search comparisons are limited
to the ten-request core, explicitly shown as unavailable for longer workloads.

Randomise method order independently per request using frozen order_seed. One
numerical thread, serial execution. Persistent per-method solver objects and
exact caches are allowed within a sequence, never shared between competitors or
replicates. Time solver setup, warm-up, failed attempts, search, and online
verification; retain exact attempt logs and per-request seeds. On resume restore
trusted exact cached solver values from provenance-checked attempt logs, restore
the previous verified design, and charge cache-loading/setup overhead to the next
new request. No predicted aerodynamic value may enter the solver cache.

Each method has the same 120-attempt online ceiling per request. Compare measured
full cost and additionally flag whether upfront+online fits a **120×N** full
workload cap. ML whose initial training alone exceeds that cap is unaffordable at
that workload; do not silently raise the cap or report it as an eligible win.
Train once, fully charge its cost to every replicate. The common mesh screen is
included equally as additive setup. Post-timing high-resolution audits are
reported separately and also shown as a conservative full-campaign cost column;
they are never hidden inside an online-only headline.

The quality threshold is **0.2%** relative to that request/replicate's verified
direct drag, stricter than the earlier 2%. Report all failures, lift residuals,
solver calls, elapsed time, numerical gains and baseline equivalence. A measured
break-even requires every preceding comparison at that tested workload to pass
quality and budget gates. Distinguish call break-even from time break-even; do
not extrapolate between measured sizes or claim benefits for physical aircraft.

## Completion and integrity

Freeze protocol, requests, grouped splits, pool, source/runtime hashes in a new
manifest. Atomic per-geometry/per-request records support resuming; one writer
lock. Run budget/leakage/provenance/accounting tests and real numerical checks.
Publish a readable results report and static scientific plots in docs. If a
gate fails, complete diagnostic comparisons with an explicit failed-gate status
and suppress a research advantage claim. Original Word files/models are preserved.
