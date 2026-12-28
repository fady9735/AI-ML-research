# Focused study scaffold — checks on 11 October 2026

These checks establish that the research workflow executes and enforces its
numerical/budget rules. They do **not** establish an ML optimisation speedup.

This is the scaffold checkpoint before the full study. The subsequent training,
five-seed comparison and supplemental checks are recorded in
[the completed experiment report](focused-wing-experiment-results.md).

## Research mesh screen

The default `research/focused_wing/protocol.json` passed its declared sampled
two-axis screen: baseline plus four taper/twist corners at CL 0.4, 0.5 and 0.6.

- Meshes: 24×16, 48×16 and 24×32, half-span × chord panels.
- 15 prescribed-lift cases; 134 real VLM attempts; no failed attempts.
- Largest relative induced-drag change: **1.314%**, below the predeclared 2% threshold.
- This is sampled numerical agreement, not proof of domain-wide convergence or physical validation.
- Local complete records: `results/focused-wing-study/mesh-check.json` and `report.md`.

## Real end-to-end execution pilot

The separate `smoke.json` exercises much coarser 8×2, 16×2 and 8×4 meshes.
Its screen correctly **failed** (largest sampled change **3.917%**). Explicit
`--pilot` mode permitted testing later stages without presenting the result as
research evidence.

- 12 fresh geometries, all three lift levels per geometry; 114 actual label solves.
- Eight train, two validation and two final test geometry groups.
- Degree 3 selected on validation; the pilot validation regression screen passed.
- Two frozen design requests × three methods × one seed: six search records.
- All methods remained within the cap after charging labels and refined checks.
- **Zero of six searches passed refined-mesh verification.** The report therefore
  refuses a verified-quality or break-even benefit claim, despite small prediction errors.
- Local complete records and inspected plot: `results/focused-wing-smoke/`.

## Software and preservation

**62 Python tests passed**, including the six new study tests. They check fixed
area, grouped splits, immutable provenance, real solver equivalence, exact cache
keys for finite differences, counting failed attempts, hard budgets, full upfront
costs, exploratory mode and rejection of mesh-sensitive apparent gains.

The reusable VLM agrees with the existing solver after normalising both to the
same fixed reference area; this is an implementation consistency check, not an
independent physical reference.

Original research, engineer-use-case and technical-code Word documents are
byte-identical to their preserved originals. Installed model SHA-256 hashes are
unchanged:

- Section model: `3b152a289dacf389d4ef4578bb5ca209afc9c1c0d7d27adb4fdf388b2e72f7af`.
- Broad wing model: `12b92d6728820c9986695923c5e17d548a57b6f0fb344fa08b84a3e8b69d8223`.

## Next experiment

The default research mesh screen is ready for its own focused label collection
and repeated-seed comparison. Run the documented `train` then `benchmark` stages;
the small coarse execution pilot is not a substitute. Assess final test errors,
verified feasibility and paired design quality before interpreting timing.
