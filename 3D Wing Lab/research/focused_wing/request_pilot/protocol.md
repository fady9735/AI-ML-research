# Fresh lift-request pilot

Question: do the six already trained surrogates retain verified design quality
on twelve new, continuous lift requirements, rather than the original 100
requirements used in the completed campaign?

One uniform-random point is drawn from each of twelve equal-width strata in
CL=0.4–0.6, using request seed 104743. Reject any point within 1e-8 of an original
request or a training lift level (0.4, 0.5, 0.6). Shuffle requests and each request's
nine competitors deterministically. The optimiser seed is 101, distinct from the
parent five seeds. This is a bounded generalisation pilot, not a new 100-request
benchmark or a multi-seed claim.

Use the unchanged rigid NACA 2412 wing, Settings, optimisation algorithms, private
competitor caches, and existing six models. Search uses 24×16 panels, fresh lift
verification 40×24, supplemental audit 48×32. Individual budgets are 120 forward
starts and 40 derivative batches; all pilot phases together have a hard 4,000
forward-start limit. Derivative batches and nested adjoint RHS starts are separate
units. Failures and budget exhaustion remain in the records.

Before any solver execution, freeze source/protocol/tests, all parent 28 source
and 165 preserved-artifact hashes, parent manifest/summary/completion/verification,
resolution, all six model-selection and model hashes, and environment versions.
Require parent numerical and timing verification to have passed. No model is
refitted. Freeze the full request list and 108 ordered competitor slots.

Each surrogate's standalone 12-request cost includes its full recorded parent
training generation/selection time and calls plus new loading/online costs.
Those inherited calls are an economic allocation, not new physical starts.
Report actual newly executed journal starts independently; audit is separate
common research work. Parent validation gates do not establish performance on
the fresh requests: recompute primary quality and fine-mesh sensitivity/quality
for every method. Quality means induced drag within 0.2% of the better direct
alternative at each mesh, with CL residual ≤1e-5, ratio change ≤0.0005 and absolute
drag change ≤0.005. No total-drag, physical-validation, or global-optimum claim.

Every physical start is durably recorded before execution. A nonempty incomplete
pilot cannot resume numerical timings: preserve/archive the whole pilot, then
start a new independent output. A completed pilot may regenerate its report
after source/model hashes are rechecked. A single writer lock protects output.
Clock discontinuities or unfinished reservations withhold elapsed-time claims.

CLI: `.venv/bin/python -m research.focused_wing.request_pilot.run freeze`
then `... run all`. Use `... run report` only for a completed pilot. Numerical
execution must be launched serially, without other training or solver workers.
