# Resolution and derivative study — prospective protocol, 12 October 2026

Question: when does a reusable surrogate repay its full cost while matching
solver-verified direct optimisation, after controlling numerical resolution and
testing solver derivatives and repeated training samples?

Preserve the previous experiments and application models. The isolated rigid
wing, NACA 2412, fixed 2.4 m span / 0.576 m² nominal area, taper 0.3–1.0, tip twist
−4–2°, alpha −2–10°, CL 0.4–0.6 and induced-drag-only incompressible physics remain.
No aircraft, CFD, stall, structural or experimental validation is claimed.

## Prospective software continuation and complete replay

Two earlier campaigns stopped unexpectedly. `resolved` stopped during the
second optimiser seed after completing the mesh screen, six selected models and
the first seed; `resolved_lean` stopped during its third mesh-screen condition
after two completed cases and 55 durable forward starts. Each has one unfinished
forward reservation. Their exit causes remain unknown. Preserve all their
source, protocols, results, models and journals unchanged. These observations do
not select, tune or relax physics, seeds, budgets, sampling rules, gates or
workload.

This separate `resolved_serial` namespace carries forward the derivative-disabled
setup and reduced unused derivative metadata for forward-only solver instances.
It additionally evaluates the same installed velocity-matrix forward arithmetic
in blocks of at most 64 evaluation rows, limiting temporary storage without
changing the full matrix, geometry, meshes or aerodynamic equations. The analytic
direct solver retains the original forward and derivative implementation.
Independent interface, value and derivative checks precede execution. These
storage corrections do not establish what killed either prior job.

Forward-only problems use OpenMDAO's public forward setup mode with derivative
allocation disabled. Instance-local setup adapters omit unused derivative-index
construction for the velocity matrices and geometry-to-evaluation vectors;
the installed vector arithmetic is retained. Load the numerical backend before
constructing any problem so a retained optional-import frame cannot keep the
first problem alive. Verify graph release after suspension and charge the
measured backend import once in the common resolution/setup cost.

Keep at most one physical numerical problem active throughout each phase.
Resolution wrappers are lazy: evaluate the four designs on one mesh in their
original order, then release that mesh and collect its arrays before the next
mesh. Preserve condition order, each mesh's exact cache and slope hints, and the
original paired sensitivity calculations. Release the coarse search problem
before allocating fine verification, and release each competitor's remaining
arrays after its request. Training uses one solver per method; the audit uses
one lazy solver. Collect released arrays before another problem is allocated.

Private exact-value and gradient caches, attempt histories, warm designs and
lift-slope hints survive only within their method/replicate or resolution mesh.
The same lifecycle policy applies to every competitor. Charge allocation,
release and collection within the enclosing request, mesh-screen or training
timing block. A recreated analytic problem may require a fresh forward solve to
establish its live state; reserve and charge it under the unchanged 120-forward
cap. A cached scalar is not a live analytic state. Derivative arithmetic and the
40-batch cap remain unchanged; typed attempt counts may differ because lifecycle
restoration is actual work.
Load the numerical backend before constructing any problem so optional-import
frames cannot retain the first problem. Persist the measured process-wide
backend import time once within common resolution setup cost, outside individual
request timings; report supervisor wall time separately.

Run all phases afresh in `results/focused-wing-resolved-serial/`: all 100 mesh
conditions, six newly generated model artifacts, all five seeds × 100 requests ×
nine methods (4,500 method records), and the larger-mesh audit. Reuse no prior
timed record, trained model, label, solver cache or audit result in this replay.
The prior continuous lift requests remain the predeclared request source.

Before freezing the replay, save `prior-campaign-accounting.json`, including
counts and a content inventory of both aborted campaigns, diagnostic probes,
memory controls and earlier matcher pilot. Freeze its checksum with the replay's
numerical source, unchanged JSON settings, physics and runtime proof. Retain the
old source, protocols, results, models and journals unchanged and hash their
preserved artifacts, including the lean manifest, resolution proof and two
completed mesh cases. Each inventory item explicitly identifies its journal
root, typed counts, failures, unfinished starts, file count and content checksum.
Validate the roots and actual contents before freeze and final reporting;
reject missing, mutated, overlapping or duplicate inventories. Exclude canonical
serial journals from prior inventories. Report every prior attempt, including
both unfinished reservations,
and all preparatory controls as supplemental research cost; none becomes free
because the main timed comparison starts again.

## Phase A: choose a reference resolution on all 100 conditions

Re-evaluate ALL 100 prior first-seed direct/uniform/targeted designs at matched
lift on 40×24 and 48×32 meshes. Also evaluate the starting wing. These are jointly
refined half-span×chord panel counts. Require maximum change in the ratio
CD(candidate)/CD(direct) ≤0.0005 (0.05 percentage points), one quarter of the
predeclared 0.2% quality tolerance. Separately require each absolute drag change
≤0.5%. These are sampled sensitivity gates, not rigorous error estimates.

If all conditions pass, use 40×24 as the reference verification mesh and 48×32
as its audit. Otherwise compare 48×32 with 64×40 on the same 100 conditions.
Use 48×32 only if those gates pass. If neither pair passes, finish diagnostics
and suppress a mesh-independent optimisation claim; never relax a tolerance.
Store every case and all attempts before progressing to the next condition.

The search/training mesh remains 24×16 for **every** competing method. This is
explicitly a multi-fidelity search comparison, not a claim that coarse-mesh
optima are fine-mesh optima. The selected larger reference evaluates achieved
quality independently. Training and direct optimisation have the same search
fidelity; their verification matches lift again on the larger mesh.

## Phase B: exact derivatives and several fresh datasets

Direct SLSQP optimises normalised taper, twist and incidence with a lift equality
constraint. Supply OpenAeroStruct/OpenMDAO total derivatives, propagating exact
geometry derivatives and the fixed-reference-area drag conversion. Verify values
against the preserved solver and gradients against independent central numerical
differences before benchmarking. Track forward evaluations, derivative batches
and implicit adjoint RHS solves separately. They are not equivalent units of
work: wall time includes all of them and is the primary cost metric.

Keep finite-difference SLSQP as a second direct competitor. Analytic derivatives
can cost more wall time in this solver implementation; a surrogate cannot claim
an advantage merely by beating a slower derivative implementation. A qualifying
ML time saving must beat BOTH feasible direct alternatives at comparable quality.

Train uniform and targeted models on three fresh sampling seeds: 81021, 81022,
81023. Each gets 20 common initial shapes, 15 added shapes, 7 validation and 8
test shapes; three CL labels per shape, 520-attempt training cap. Targeted sampling
uses the previous training-only five-member polynomial bootstrap acquisition,
three batches of five, 1,024 candidate shapes plus predicted optima. Degree 2/3
and Ridge alpha 1e−4 are selected with validation only. Freeze all six models
before final tests; no test-driven tuning. Charge all label splits, acquisition,
fits, failures and loads separately to each method. Equal allocated caps need
not mean identical trim calls consumed.

Write an all-six-model selection freeze containing each model and selection
report checksum before publishing any final holdout score. Require the same
checksums when loading the models for benchmarking. Any post-holdout model or
selection change invalidates continuation in this output folder.

Warm secant matching may use previous lift slope/alpha as hints for all methods.
It checks real CL after every evaluation, respects −2–10° and an eight-evaluation
trim bound, and falls back to a bracketed root solve. Never use a model prediction
as an aerodynamic label or silently accept a lift residual over 1e−5.

## Phase C: all five seeds run the full 100-request workload

Use the same frozen 100 continuous CL requests as the previous follow-up, so its
numerical ambiguity can be revisited. Optimiser seeds 11,23,37,51,73 each run all
100 requests for analytic direct, finite-difference direct, and all six models.
The starting wing is also a separate competitor. Randomise method order for each
request before solving. One numerical thread, serial execution, private solver
caches and warm starts per method/replicate. Direct results are independent of
training data and computed once, then fully charged in each dataset comparison.

Report actual prefixes 1,5,10,25,50,100 for EVERY seed and training dataset. Count
all upfront training cost once in each method/replicate, not divided over seeds.
The common resolution study is additive setup, charged equally. Each request
has at most 120 forward evaluations including fine verification; analytic direct
also has a separate cap of 40 derivative batches. Report these typed counts and
actual adjoint RHS counts, not a fictitious interchangeable solver-call budget.

Check CL on the selected reference for every candidate. Reference quality is
within 0.2% of the lower verified drag of the two direct methods. Keep all failed,
budget-limited and quality-missing cases. No advantage if any required numerical,
quality or validation gate fails. Break-even is a passing TESTED prefix across
all relevant seed/data replicates; no interpolation or mean-only threshold.

After timing, audit all 100 conditions for the first optimiser seed and each
fresh model on the next larger mesh. Require paired ratio changes ≤0.05 percentage
points and finest-mesh quality before interpreting a resolution-robust benefit.
Report the audit as additional research cost and provide conservative full
campaign totals. Repeat across seeds/data; never manufacture results or hide
outcomes by dropping a difficult model or seed.

## Phase D: crash-safe accounting

Before every forward, derivative batch and adjoint RHS operation, write/fsync an
immutable attempt-start file and its directory. Complete outcomes are separate
atomic/fsynced files. A fatal exit can lose its result, never its attempt count.
Unfinished operations remain counted and cannot become training labels or cached
truth. Budget checks precede reservation. No wall-time advantage claim for a
timing block interrupted mid-operation; re-run that fixed block, archive original
attempts and disclose all extra physical work. A durable process lock protects
single-writer state. Record original-file hashes, source/runtime provenance,
geometry splits, request/method schedule and journal IDs in each final record.

Before any operational phase, check every canonical journal, including when a
saved checkpoint would otherwise skip execution. Refuse continuation if any
physical start lacks its completed outcome; preserve it and replay its fixed
timing block cleanly. Report-only diagnostics may disclose the interruption
with advantage claims withheld.

The separate `repair_resolved_serial_timing.py` controller may monitor host UTC
timing, archive and replay an interrupted or clock-gap-affected whole optimiser
seed block with the identical frozen models, requests, method order and budgets.
Include the controller in the frozen source proof and retain all discarded
physical attempts as supplemental cost. Inspect typed operation timing in every
phase; a discrepancy outside benchmarking withholds time claims and requires a
clean restart of that phase. An ordinary logging delay is not a clock gap. After three
unsuccessful replacement rounds, withhold elapsed-time advantage claims. Any
identical-design/lift audit reuse must retain its paid original truth and proof;
changed designs require fresh solves.

Deliver reproducible Python code, validity tests, raw journals and a readable
results report with static scientific figures. Previous Word files, results and
application models remain unchanged.
