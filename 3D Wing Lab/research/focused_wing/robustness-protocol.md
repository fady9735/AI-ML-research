# Prospective robustness checks for the focused experiment

These checks are defined while the main five-seed comparison is running, before
reading its aggregate results. They supplement, rather than change, the frozen
comparison. No thresholds, training size, selected model or main search budgets
are changed in response to outcomes.

1. Select the original frozen lift requests with the lowest, middle and highest
   CL (middle index `len(requests)//2` in sorted order). Use the first declared
   optimiser seed, 11. Include the baseline and the returned best designs from
   all three methods, including unsuccessful outcomes; no selection by drag gain.
2. Independently construct the same NACA 2412 cosine-spaced camber mesh and run
   AeroSandbox's full-wing VLM at the 24×16 half-wing reference resolution.
   Match lift again in that solver; use the same fixed nominal reference area.
   Compare with freshly lift-matched OpenAeroStruct. Declare agreement only if
   relative CDi difference is ≤2% and alpha difference is ≤0.2°. Record every
   attempt, failure, numerical-thread setting and elapsed time. This checks VLM
   implementation/geometry consistency, not experimental physics or CFD fidelity.
3. Collect two additional 50-geometry grouped datasets with sampling seeds 61022
   and 61023. Keep every aerodynamic/model/mesh setting unchanged. Reuse the
   baseline/corner mesh screen only after verifying that all physical settings
   match; disclose its original provenance and cost. Do not rerun or reinterpret
   the main comparison. Fit using validation-only selection and report each fresh
   final test split without adjusting the method.
4. For each additional model, run one ML proposal/verification at the same three
   representative original requests and search seeds. These are robustness checks,
   **not additional equal-budget timing comparisons**: retain their separate label,
   prediction, solver and mesh verification costs. Compare verified CDi with the
   original direct reference for each selected request; retain all failures.

The main break-even estimate remains conditional on the original timed workload.
Additional validation time is reported separately and must not be silently added
only to one competitor or omitted from the research effort total. Three training
samples and three checked request levels provide a first sensitivity study, not
a population-wide uncertainty estimate or a general aircraft-design speedup.
