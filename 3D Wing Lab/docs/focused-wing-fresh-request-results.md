# Fresh lift-request pilot: findings

The existing six surrogate models produced acceptable wing designs for **all 12 new lift requirements**, including independent verification on a finer mesh. Once each model is charged its full original training cost, none was faster than both direct optimisation methods over this short workload. The pilot therefore supports transfer to these fresh conditions, while reinforcing that an ML surrogate needs enough repeated use to repay training.

## Research question and experiment

Can the already trained models retain verified design quality for previously unused continuous lift requirements, without further training? We drew one lift target from each of 12 equal-width strata over CL = 0.4–0.6, using request seed 104743. Every target is more than 1e-8 from every original request and from the training lift levels 0.4, 0.5 and 0.6. Optimiser seed 101 is distinct from the five primary-study seeds.

Each request compared the baseline, exact-derivative direct optimisation, finite-difference direct optimisation, and all six frozen surrogates in a deterministic random order: **108 primary records**, followed by an audit of all nine methods at every request. Competitors retained private caches. Search used 24×16 panels, independent lift verification 40×24, and the supplemental audit 48×32. Budgets remained 120 forward starts and 40 derivative batches per request, with an additional 4,000-forward cap across the whole pilot.

The quality criterion was induced drag within 0.2% of the better direct result at each mesh, lift residual at most 1e-5, paired drag-ratio change at most 0.0005, and absolute drag change at most 0.005. These checks were recomputed on the new requests; the parent study's validation did not grant automatic success.

## Results

All six surrogates and both direct methods passed **12/12** primary quality, finer-mesh quality, mesh-sensitivity and lift checks. The unchanged baseline met lift and mesh checks but passed **0/12** optimisation-quality checks. No physical operation failed or remained unfinished.

| Method | New online seconds | Full allocated seconds | New online forward starts | Full allocated forward starts |
|---|---:|---:|---:|---:|
| Exact-derivative direct | 138.98 | 138.98 | 164 | 164 |
| Finite-difference direct | 76.99 | 76.99 | 505 | 505 |
| Uniform, dataset 81021 | 39.22 | 90.99 | 100 | 566 |
| Targeted, dataset 81021 | 37.91 | 88.19 | 98 | 547 |
| Uniform, dataset 81022 | 38.83 | 90.40 | 100 | 567 |
| Targeted, dataset 81022 | 39.14 | 90.34 | 100 | 555 |
| Uniform, dataset 81023 | 39.99 | 90.51 | 102 | 563 |
| Targeted, dataset 81023 | 40.24 | 91.41 | 102 | 551 |

The surrogate online stage took 37.91–40.24 seconds, but its full allocated cost was 88.19–91.41 seconds, compared with 76.99 seconds for the faster direct method. Full allocated forward counts also exceeded both direct alternatives. Exact-derivative optimisation additionally used 53 derivative batches containing 106 separately counted adjoint RHS starts. These nested costs must not be added together as interchangeable forward evaluations.

**Training allocation is an economic comparison, not newly executed training.** Each standalone surrogate comparison is charged its entire recorded parent training generation/selection cost, plus new model loading and online work. The models were reused without fitting. The six alternative training bills are not six new physical expenses in this pilot and must not be added to its actual journal starts.

Actual new work across all competitors was **1,557 forward starts, 53 derivative batches and 106 adjoint RHS starts**. Of the forwards, 1,294 were primary online work and 263 were supplemental audit work. The audit took 422.99 seconds and is disclosed separately from per-method online comparisons. The managed process completed with return code 0 in **903.07 seconds** overall. This supervisor duration includes process startup, all nine competitors, the audit, verification and reporting; it is not a single method's optimisation time. Clock checks passed for all 1,716 typed starts. Every physical attempt ID was unique, and each primary attempt belonged to its saved request.

## Meaning for the main study

This finding adds evidence that the trained models work on these 12 previously unused lift requirements. It does **not** establish a 12-request ML time advantage, a new break-even threshold, or broad robustness from one optimiser seed. It also does not overturn the primary study: the targeted family qualified at the tested 50-request workload, while the uniform family did not qualify because two models narrowly exceeded the separate mesh-sensitivity gate on the original 100-condition audit. Passing a smaller, different audit cannot erase those original failures.

Both studies concern an isolated rigid NACA 2412 wing and incompressible induced drag. Numerical agreement does not establish physical accuracy, total drag, stall behaviour, transonic performance, structural feasibility or a globally optimal design.

## Reproducibility

The pilot froze 225 artifact hashes, including its own code/protocol/tests, the parent's 28 source and 165 preserved-artifact hashes, the completed core-result seal, six models and selections, and their dataset manifests. A final read-only check found every frozen artifact unchanged. The pilot's provenance SHA-256 is `88daebce973d2cbba4654bcf331d0f12395b7c3502fcbea609b39a4928a4d4ef`.

- [Frozen pilot protocol](../research/focused_wing/request_pilot/protocol.md)
- [Machine-readable verification and costs](../results/focused-wing-request-pilot/verification.json)
- [Frozen manifest and full request schedule](../results/focused-wing-request-pilot/manifest.json)
- [All primary outcomes](../results/focused-wing-request-pilot/benchmark.json) and [finer-mesh audit](../results/focused-wing-request-pilot/audit.json)
- [Supervisor measurements](../results/focused-wing-request-pilot/diagnostics/supervisor-result.json)
- [Primary-study findings](focused-wing-resolved-serial-results.md)

From the project folder, `.venv/bin/python -m research.focused_wing.request_pilot.run report` rechecks the completed pilot and regenerates its detailed results. To reproduce numerical work independently, use a **new** output such as `results/focused-wing-request-pilot-reproduction`: run the same module with `freeze --output results/focused-wing-request-pilot-reproduction`, then `all --output results/focused-wing-request-pilot-reproduction`. An interrupted output must be preserved in full rather than resumed as free computation. Fifteen targeted contract tests passed before the pilot was frozen.
