# Focused wing optimisation research

## Resolution and solver-derivative study

The [completed protocol](resolved_serial/protocol.md) addresses the mesh-dependent
quality classifications in the previous follow-up. It checks every prior
condition on jointly refined meshes, compares exact solver derivatives with
finite-difference direct optimisation, and repeats the complete 100-request
workload for five optimiser seeds and three fresh training datasets.

All 4,500 comparisons and the first-seed, 100-condition finer-mesh audit are
complete. Read the [five-page Word findings report](../../docs/focused-wing-research-findings.docx)
and [detailed results](../../docs/focused-wing-resolved-serial-results.md).
Targeted training first passes every elapsed-time and numerical gate at 50
requests across all 15 seed/dataset comparisons. Uniform training has no
qualifying workload; two models narrowly miss the strict mesh-sensitivity
limit. Neither family consistently uses fewer forward evaluations than both
direct alternatives. This conclusion is restricted to the stated induced-drag
model and audit scope.

The earlier `resolved` and `resolved_lean` runs stopped unexpectedly. Their
causes remain unknown; their source, results and unfinished attempts are
preserved and counted. The current `resolved_serial` replay keeps one numerical
problem active at a time and bounds forward-only velocity-matrix temporary
arrays to 64 evaluation rows. It repeats every phase with identical physics,
seeds, budgets and gates. Prior observations did not guide tuning. Resolution
releases each mesh before the next; search releases the coarse solver before
fine verification. Private mathematical caches and warm-start hints survive.
Allocation, release and collection are timed, and any extra forward solve needed
to restore analytic state stays within the unchanged request budget.

Run from **Documents → Ml Aero → 3D Wing Lab**:

```bash
.venv/bin/python -m research.focused_wing.resolved_serial.run all
.venv/bin/python research/focused_wing/repair_resolved_serial_timing.py
```

Separate stages are `resolution`, `train`, `benchmark`, `audit` and `report`.
They write to `results/focused-wing-resolved-serial/`; the final report is
`docs/focused-wing-resolved-serial-results.md`. Before the first stage, preserve the
prior-run inventory in that folder's `prior-campaign-accounting.json`; the
campaign checks its explicit journal roots, counts and content checksums, rejects
overlapping inventories, freezes the proof and includes those costs in its disclosure.
The run stops with diagnostic results if
neither predeclared refinement pair passes. It never relaxes its tolerances.
Keep the computer awake for this substantial serial experiment: five seeds run
all 100 requests for nine methods, producing 4,500 records. All six models and
selection reports are hashed together before final test scoring. Benchmarking
requires those hashes to match, and no model is installed into the app.

Every forward evaluation, derivative batch and implicit adjoint RHS solve has a
durable attempt-start record written before execution. These are different,
nested units of computation; measured time includes them all. The full cost of
training is charged separately to each model/seed comparison. A valid ML time
saving must beat both direct alternatives while satisfying the quality gates.

Completed checkpoints require unchanged source/runtime provenance. The operating
system releases the campaign writer lock on exit. If execution is interrupted
mid-operation, keep its journals, archive and repeat the affected fixed timing
block; do not treat an unfinished attempt as free or reuse it as a label. The
campaign checks every canonical journal before an operational phase or checkpoint
skip and refuses continuation after any unfinished attempt.

The [serial research tests](../../tests/test_wing_resolved_serial.py) independently check exact geometry/total derivatives, both
real direct optimisers, bounded lift matching, durable crash accounting and the
full-cost decision rule, forward-only numerical equivalence and derivative
storage reduction. Search uses 24×16 panels; fresh quality verification
uses the selected larger mesh. This remains an induced-drag-only wing study,
not physical validation of a whole aircraft.

The timing controller checks host UTC timestamps against operation timers in
every phase. A discrepancy outside benchmarking withholds time claims and
requires that phase to be restarted cleanly.
It can wait alongside an active campaign without running numerical work, then
archive and repeat any affected full optimiser-seed block with the unchanged
models, source, requests, method order and budgets. It retains and counts all
discarded attempts. A control fixture verifies that ordinary logging delay is
not confused with a clock gap. After three unsuccessful replacement rounds it
withholds elapsed-time claims. Exact, paid supplemental-audit truth may be
reused for an identical design/lift pair; changed geometries are solved afresh.
The recovery source is included in the replay's frozen source proof. All aborted
earlier work and replay preparation
remain supplemental research cost in the final report.

## Completed analysis and fresh request pilot

The [paired analysis](../../docs/focused-wing-paired-analysis.md) resamples
optimiser seeds and training datasets as crossed factors, retaining the shared
direct outcomes. Its exploratory intervals do not replace the original
all-comparison quality rule. Regenerate its separate tables and figure with:

```bash
.venv/bin/python -m research.focused_wing.analyze_resolved
```

The [fresh-request results](../../docs/focused-wing-fresh-request-results.md)
cover 12 new continuous lift requirements and optimiser seed 101. All six models
pass primary and finer-mesh checks. Including full inherited training costs,
ML takes 88.19–91.41 seconds versus 76.99 seconds for the faster direct method.
This small workload has no ML time advantage. The pilot reuses the frozen
models without fitting and adds 1,557 actual forward starts, separate from the
allocated training bill. It does not erase the original uniform-model mesh
failures or establish a new break-even threshold.

Recheck the completed pilot without running new solver work:

```bash
.venv/bin/python -m research.focused_wing.request_pilot.run report
```

To reproduce the numerical pilot, choose a **new** output folder and keep the
computer awake. The whole run has a 4,000-forward hard limit, private competitor
caches, durable attempt journals and a 48×32 audit for every fresh request:

```bash
.venv/bin/python -m research.focused_wing.request_pilot.run freeze --output results/focused-wing-request-pilot-reproduction
.venv/bin/python -m research.focused_wing.request_pilot.run all --output results/focused-wing-request-pilot-reproduction
```

The source, models, request list and method order freeze before any solver work.
Preserve an interrupted pilot in full and use a new output; do not resume its
timing block or discard its paid attempts. The completed primary study and
installed application models remain unchanged. The five-page
[Word findings report](../../docs/focused-wing-research-findings.docx) summarises
both the primary experiment and these follow-ups.

## Strong-baseline follow-up

The new [prospective follow-up protocol](followup/protocol.md) tests explicit-alpha
SLSQP with warm starts, an unchanged-wing competitor, jointly refined meshes,
training-only targeted sampling, and measured workload sizes up to 100 requests.
It preserves the original study and all installed application models.

Run the complete experiment from this folder's project root:

```bash
.venv/bin/python research/focused_wing/followup/run.py all
.venv/bin/python research/focused_wing/interpret_followup.py
```

Stages can also be run sequentially: `init`, `mesh`, `train`, `benchmark`, `audit`,
`report`. Use `--output PATH` for a separate campaign. The source and protocol are
frozen: changing them requires a new output folder. Outputs are written to
`results/focused-wing-followup/`; the final readable report is
`docs/focused-wing-followup-results.md`, with the scientific cost plot in
`docs/assets/focused-wing-followup-workloads.png`.

This is a substantial serial experiment. Keep the computer awake. The first ten
requests have five optimiser-seed replicates; larger workloads have one replicate,
explicitly disclosed. All online designs are checked at 32×20; the 40×24/48×32
candidate audit covers three frozen requests and all five methods. Failed
numerical/quality/budget gates suppress an ML advantage claim. Do not interpret
fast inference as a demonstrated aerodynamic or full-cost advantage.

Each completed geometry and request is saved atomically. A restart restores
trusted exact cached solver results and private warm starts; loading/setup
overhead is charged. A stale `.study.lock` must only be removed after verifying
the prior job has stopped. No application model is installed by these commands.

The completed follow-up also has a post-hoc check of the two medium-grid quality
misses. Reproduce that diagnostic, then refresh its interpretation:

```bash
.venv/bin/python research/focused_wing/check_followup_borderline.py
.venv/bin/python research/focused_wing/interpret_followup.py
```

Both misses pass the finest-grid check, so the report keeps the predeclared
medium-grid results and qualifies their interpretation. This is not retraining
or a change to a threshold after looking at results.

If a timing replicate is interrupted, finish the campaign first and use
`rerun_followup_seed.py` for the same-seed continuous replacement. It requires
the recorded `resume-event.json`, archives replaced data, and records extra
physical costs. The completed campaign includes this recovery disclosure and a
0–120-call uncertainty bound for the unfinished request lost at termination.
The 100-request sequence completed before the interruption.

## Original focused study

**Question:** For an isolated low-speed wing with fixed span and area, when does
ML-assisted optimisation reach comparable solver-verified design quality with
less total computation than direct optimisation?

Read [the study protocol](../../docs/focused-wing-research.md). This scaffold is
separate from the existing application, its trained models, the archived 2D
project and the completed broad-wing training campaign. It does not establish a
speedup merely by running successfully.

The default research mesh screen and a separate real-solver execution pilot have
been run. Read [the measured scaffold checks](../../docs/focused-wing-scaffold-checks.md)
before interpreting these as research results.

## Run the stages

In Terminal, go to **Documents → Ml Aero → 3D Wing Lab**. Its existing virtual
environment includes the required dependencies. On a fresh installation, install
the project plus `requirements-wing.txt` (Python 3.12+).

```bash
cd "$HOME/Documents/Ml Aero/3D Wing Lab"
.venv/bin/python -m airfoil_ml.wing.study init
.venv/bin/python -m airfoil_ml.wing.study mesh
```

Open `results/focused-wing-study/report.md`. **If the mesh screen fails, stop the
research run and investigate discretisation.** Do not increase the tolerance
after seeing results merely to get a pass. For a defensible mesh/domain revision,
edit a copy of `protocol.json` and use a new output folder.

After the mesh screen passes:

```bash
.venv/bin/python -m airfoil_ml.wing.study train
.venv/bin/python -m airfoil_ml.wing.study benchmark
.venv/bin/python -m airfoil_ml.wing.study report
```

Every stage accepts `--config PATH --output FOLDER`. Output folders freeze source
hashes, dependency versions, settings, split assignments and requested lift
conditions. Changes require a new output folder. Label generation and searches
resume completed records; an existing final training report is reused, never
refitted after inspecting its tests. Only one writer is permitted. After a hard
crash, verify no study process is running before removing `.study.lock`.

For a short **execution smoke test**, use the provided small config and an
independent output folder:

```bash
.venv/bin/python -m airfoil_ml.wing.study mesh --config research/focused_wing/smoke.json --output results/focused-wing-smoke
.venv/bin/python -m airfoil_ml.wing.study train --pilot --config research/focused_wing/smoke.json --output results/focused-wing-smoke
.venv/bin/python -m airfoil_ml.wing.study benchmark --pilot --config research/focused_wing/smoke.json --output results/focused-wing-smoke
```

`--pilot` explicitly allows missing/failed gates, labels the output exploratory,
and suppresses any break-even research claim. Never present smoke-test settings
or results as the final research comparison.

## Outputs

- `manifest.json`: fixed protocol, source/runtime hashes, grouped splits, continuous lift requests.
- `mesh-check.json`: three meshes, baseline/corners, all lift levels, raw attempts and failures.
- `labels/wing-*.json`: real lift-matched VLM labels, group membership and every attempted solve.
- `generation-sessions.json`: actual generation time and attempt costs across resumes.
- `model.joblib`: trusted local study model, never installed in the application.
- `training-report.json`: validation-only selection, final test predictions, errors and upfront costs.
- `searches/`: each method/request/seed, candidate history, budget and refined-mesh verification.
- `benchmark.json`, `paired-assessment.json`: full-cost comparison and paired quality checks.
- `report.md`, `comparison.png`: readable measured results and a scientific figure.

Generated outputs remain under the already ignored `results/` directory. Commit
the protocol/source/documentation; explicitly curate research data for publication
later. Do not publish an unchecked pickle artifact.

## Supplemental robustness and interpretation

After the timed main benchmark completes, run these sequentially so the
additional work does not compete with its timing measurements:

```bash
.venv/bin/python research/focused_wing/strengthen.py
.venv/bin/python research/focused_wing/direct_parameterization.py
.venv/bin/python research/focused_wing/summarize.py
```

`strengthen.py` needs the optional AeroSandbox environment recorded in
`requirements-wing-validation.txt`. It independently constructs/solves selected
wings and trains two fresh grouped datasets; see the prospective
[robustness protocol](robustness-protocol.md). The new models remain separate from
the app and the main model. Supplemental costs are reported separately; its
proposal checks are not new equal-budget timing experiments.

`direct_parameterization.py` is an exploratory check added after early runs hit
their search caps. It optimises alpha directly under a lift constraint on the
same three representative requests. It does not replace the main baseline or
establish a controlled new timing comparison; its costs and results are separate.

`summarize.py` writes `docs/focused-wing-experiment-results.md`, a scientific
comparison figure, and `results/focused-wing-study/interpreted-results.json`. It
also checks whether the original unoptimised baseline already falls within the
same design-quality tolerance. That diagnostic helps distinguish a faster
optimisation method from a meaningful improvement to the wing.
