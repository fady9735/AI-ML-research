# 3D Wing Lab: geometry, solver and trained wing surrogate

This is an independent copy of the trained 2D project. The original folder and its
Word documents remain preserved. The archived original is identified in
`SNAPSHOT.json`; the relocation details are in `COPY-NOTES.md`.

## Start on this Mac

In Finder, open **Documents → Ml Aero → 3D Wing Lab** and double-click
**Launch 3D Wing Lab.command**. The website opens at
**http://127.0.0.1:3001/wing**. Keep its Terminal window open; Ctrl+C stops the
website, API and 2D job worker. The original project's launcher still uses ports
3000/8000; this copy uses 3001/8001 and its own data, model and job database.

The existing 2D design lab, aircraft profiles, jobs and reference page are still
available. The new **3D wing lab** is a separate page. The original Streamlit
launcher is also retained, but its default port 8501 cannot run alongside another
Streamlit instance on that port.

### First experiment

1. Keep the default compact wing and select **Analyse wing**.
2. Read wing CL, induced CD, section-model profile CD and combined estimated L/D.
   Expand the spanwise table to see local Reynolds number and sectional Cl.
3. Change span, taper or washout and analyse again. Changing an input clears the
   previous result; flight settings and section shapes have their own tabs.
4. To compare designs fairly, set target wing CL and choose a small candidate
   budget, then select **Run design search**. It holds span and planform area
   constant, varies taper and tip twist and trims alpha with the real VLM solver.
   Candidate 1 is the current wing, also trimmed to the lift target.
5. Use **Estimate wing with ML** for a quick inviscid coefficient estimate; the separate **Analyse wing** button runs the real solver and section-drag lookup. Read the held-out errors and training envelope beside the ML button.
6. Inspect every candidate, download the JSON and optionally apply the best shape.
   Results are saved in `site-data/results/wing/` independently of the 2D job queue.

The viewer uses the actual three-dimensional NACA section skin; it does not
exaggerate thickness. Drag or use arrow keys to rotate, use the zoom controls or
mouse wheel to zoom, and use Top/Section/Perspective to reset the camera.
The display axes are x aft, y starboard and z up. The flow annotation is schematic;
the wing is not rotated to display angle of attack.

## Implemented stages and remaining research

| Stage | Working now | Still to validate or extend |
| --- | --- | --- |
| 1: 3D geometry | Symmetric trapezoidal wing, root/tip NACA airfoils, sweep, dihedral, linear twist; interactive solid viewer | Export CAD/STL, arbitrary multi-section planforms and winglets |
| 2: wing solver | Real OpenAeroStruct/OpenMDAO vortex-lattice calculation of lift, induced drag, span loading and inviscid wing moment | Two-axis mesh and independent-solver comparisons completed on selected cases; full-domain convergence and experimental data remain outstanding |
| 3: section coupling | Existing trained 2D ML polar queried at each local Re and matched to VLM strip Cl; area-weighted profile drag; CLI fresh XFOIL checks | 40-wing fresh section checks and five-case sensitivity study completed; broad uncertainty and 3D viscous corrections remain outstanding |
| 4: first optimisation | Seeded, bounded direct-solver random search over taper and twist at fixed span, area and target CL | A geometry-grouped wing dataset and surrogate are now separate features; equal-total-budget optimisation, structure and trim remain future work |

A dedicated wing ML model is trained on real OpenAeroStruct outputs for lift, induced drag and inviscid pitching moment. It is separate from the preserved XFOIL section model, which supplies profile drag. The design search still runs the real wing solver. See the [training and validation report](wing-validation-report.md) for exact counts, model selection, independent tests and numerical limitations. The narrower ML training envelope does not certify mesh convergence.

## Geometry, conventions and units

All lengths are metres and angles are degrees. Span `b` is the full projected
span. With root chord `cr`, tip chord `ct`, taper `λ=ct/cr` and a straight
trapezoidal planform:

- Nominal planform area: `S=b(cr+ct)/2`, in m².
- Aspect ratio: `AR=b²/S`, dimensionless.
- Mean aerodynamic chord: `MAC=(2cr/3)(1+λ+λ²)/(1+λ)`.
- Quarter-chord sweep translates x by `|y| tan(sweep)`.
- Dihedral is represented as a spanwise vertical shear: `z=|y| tan(dihedral)`.
- Twist varies linearly from zero at the root to the selected tip twist. Positive
  twist raises the leading edge about the quarter chord; negative twist is washout.
- NACA maximum camber, camber position and thickness vary linearly between root
  and tip. Section area remains a normalised cross-sectional area, distinct from
  planform area and wetted surface area.

The solid viewer is separate from the aerodynamic mesh. VLM uses the NACA camber
surface with cosine-spaced chord and span stations; it is a thin lifting surface.
Thickness influences the displayed skin and section drag lookup, but not VLM
circulation. Surface-volume or structural calculations are not implemented.

The UI starts at 2.4 m span, 0.30/0.18 m root/tip chord, 5° quarter-chord sweep,
3° dihedral, −2° tip twist and identical NACA 2412 sections. Geometry bounds are
full span 0.4–12 m, chords 0.08–1 m, taper 0.25–1, aspect ratio 3–30, sweep 0–20°,
dihedral 0–10° and tip twist −6° to +4°. UI ranges are deliberately smaller. The
existing NACA bounds remain m=0–0.06, p=0.2–0.7 and t=0.08–0.18. Shapes outside
these bounds are rejected instead of silently clipped.

## Flight point and aerodynamic calculation

The starting atmosphere is density `ρ=1.225 kg/m³`, dynamic viscosity
`μ=1.789e−5 Pa·s` and sound speed `a=340.3 m/s`. Mach is fixed at 0.1, giving
`V=34.03 m/s`; alpha is constrained to −2° to 10°. The API/CLI retain the
provisional, low-speed scope of the original research plan.

OpenAeroStruct solves an incompressible symmetric half-wing with no built-in
viscous correction, no wave drag and zero empirical CL/CD offsets. It returns
forces and coefficients based on the **projected twisted mesh area**. That area
can differ slightly from the nominal untwisted trapezoid area, so both are saved.
Dynamic pressure is `q=ρV²/2`; lift is `L=q Sref CL`. The reported pitching moment
is the inviscid wing coefficient about the root quarter chord, using the solver's
moment convention. It excludes the 2D viscous section Cm contribution.

### Profile drag coupling

Each half-wing strip has VLM sectional Cl, chord `ci` and spanwise width `wi`.
Local Reynolds number is `Rei=ρVci/μ`. The model is queried across 65 alpha points
within the intersection of −2° to 10° and its trained alpha bounds at the interpolated local section geometry and Reynolds number.
The first upward Cl crossing is linearly interpolated to match the VLM strip Cl.
This is an approximate attached-flow **lift-matched effective incidence**, not a
resolved downwash measurement. Multiple crossings are reported.

The total profile-drag estimate is:

`CDprofile = 2 Σ(Cdi ci wi) / Sref`

The factor 2 mirrors the analysed half-wing. OAS strip widths and chords are used
consistently with its sectional Cl definition. The combined estimate is
`CDtotal=CDinduced+CDprofile`, then `L/D=CL/CDtotal`. OAS viscous drag is disabled,
so section profile drag is added only once.

All surrogate feature bounds are checked. If local Re exceeds 100,000–1,000,000,
a section lies outside trained feature limits, or Cl cannot be matched inside the
polar, combined CD and L/D remain unavailable. No extrapolation, zero-drag fill
or fabricated labels are used. The model's SHA-256 is saved in each report.

XFOIL verification samples near-root, middle and near-tip strips at the matched
angles using the training model's recorded solver settings and the same solver
binary hash. These are fresh, forced 2D evaluations stored separately. They test
the section approximation, **not the 3D wing**; failures remain failures.

## Python use

From this folder with its prepared virtual environment:

```bash
.venv/bin/python -m airfoil_ml.wing predict --alpha 4
.venv/bin/python -m airfoil_ml.wing geometry --output results/wing/geometry.json
.venv/bin/python -m airfoil_ml.wing analyse --output results/wing/analyse.json
.venv/bin/python -m airfoil_ml.wing optimise --candidates 8 --target-cl 0.5 --seed 42 --output results/wing/search.json
.venv/bin/python -m airfoil_ml.wing check-sections --input results/wing/analyse.json --output results/wing/check-sections.json
.venv/bin/python scripts/check_wing_mesh.py
```

Use `--help` for geometry and mesh options. Root/tip section changes are available
through the Python `Wing` API and website controls; the starter CLI exposes
planform controls and uses NACA 2412 sections. The fresh section checks have
separate output filenames so they do not overwrite the input analysis.

```python
from airfoil_ml.geometry import Airfoil
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.analysis import Flight, analyse

wing = Wing(span=3.0, root_chord=.30, tip_chord=.16,
            tip_twist=-2.5, root_airfoil=Airfoil(.02,.4,.12),
            tip_airfoil=Airfoil(.01,.4,.10))
report = analyse(wing, Flight(alpha=4), model_path="results/model.joblib",
                 span_panels=24, chord_panels=16)
print(report["coefficients"])
```

For a new machine, use Python 3.12 or newer and create a virtual environment, install the existing package
with its website dependencies, then `pip install -r requirements-wing.txt`.
Install frontend packages with the preserved lockfile and provide an XFOIL
executable. The trained model and research datasets are local, excluded from GitHub;
copy trusted artifacts or generate/train your own. Do not load untrusted joblib
files. On this Mac the new environment and website dependencies are independent
copies; original `.venv` and `node_modules` were not changed.

Docker recipes now include the solver dependencies and use a separate Compose
project name, image and data volume. Docker builds are **not verified on this Mac**,
which has no Docker runtime. The copied production setup still requires the
original documented access keys. No site has been publicly deployed.

## Code and interface structure

- `src/airfoil_ml/wing/geometry.py`: immutable, validated Wing data class, section
  interpolation, solid viewer mesh and separate VLM camber mesh. NumPy handles
  coordinates, rotations, arrays and area calculations.
- `analysis.py`: immutable SI Flight data, reusable WingSolver wrapping an
  OpenMDAO problem, bounded batched section polar lookup, coefficient integration
  and the direct search. The solver is always cleaned up. Training artifacts are
  cached by trusted path, modification time and size.
- `validation.py`: fresh XFOIL section checks, executable/model provenance guard,
  solver settings and error reporting. It reuses the existing subprocess runner,
  timeouts, isolated directories and convergence parser.
- `surrogate.py`: dimensionless geometry grouping, thin-airfoil engineered features, trusted artifact loading, bounds checks and dedicated wing predictions. Wing ML does not return total drag or lift/drag.
- `research/wing_campaign/`: reproducible solver dataset generation, frozen grouped splits, model comparison, independent checks and report generation.
- `__main__.py`: JSON-exporting CLI. SciPy Brent root finding trims angle of attack
  to target CL; seeded NumPy sampling selects taper and twist.
- `website/wing.py`: finite Pydantic inputs, existing owner/viewer authorization,
  geometry/analysis/search endpoints, one wing calculation at a time, bounded mesh
  and candidate counts, JSON research records. It does not train models or append
  generated estimates to the 2D training CSV.
- `web/app/wing/page.tsx`: React client state for controls, results and search;
  debounced geometry requests, stale-response guard and invalidation of old results.
- `web/components/WingViewer.tsx`: local Canvas projection, depth-sorted triangles,
  surface shading, resize/device-pixel handling and accessible camera controls.
  No remote 3D service or external viewer is involved.
- `web/lib/wing.ts`: typed request/result interfaces.
- `tests/test_wing.py`: symmetry, dimensions and twist sign, real-solver zero lift
  and lift/drag trends, aspect-ratio behaviour, model bounds, equal-area/lift search,
  persisted API reports and authorization checks.

New endpoints are `POST /api/v1/wing/geometry`, `/analyse` and `/optimise`.
Geometry is available to authenticated viewers; computation requires the owner
role. Requests cannot specify arbitrary model or filesystem paths. Saved reports
use server-generated UUID filenames under this copy's configured state directory.
Analysis/search are bounded synchronous prototype requests, separate from the
existing queued 2D jobs; progress/resume/cancellation is future work.

## Verification performed on 11 October 2026

The complete Python suite passed **51 tests**, TypeScript checking passed and the
Next.js production build succeeded. Browser checks covered real analysis/search,
section controls, clearing stale results and a 390-pixel mobile layout with no
horizontal page overflow. No browser warnings/errors were captured.
The real solver was checked on a symmetric rectangular wing: zero alpha gives
zero lift, lift/induced drag increase with alpha, and a higher aspect ratio
increases lift slope. These sanity checks do not establish physical accuracy.

A real mesh sensitivity run on the default NACA 2412 wing at alpha 4° produced:

| Half-span × chord panels | Wing CL | Induced CD | Profile CD estimate | Combined CD estimate |
| --- | ---: | ---: | ---: | ---: |
| 8 × 2 | 0.37731 | 0.004374 | 0.006376 | 0.010750 |
| 16 × 4 | 0.41439 | 0.005419 | 0.006547 | 0.011966 |
| 32 × 8 | 0.43514 | 0.006048 | 0.006634 | 0.012682 |

**This mesh is not demonstrated converged.** The change from 16×4 to 32×8 is
about 5.0% in CL and 11.6% in induced CD. Refinement and independent comparisons
must precede any accuracy claims or reliance on small predicted design gains.
These are historical pre-campaign measurements. The UI now defaults to 24 × 16, with 8 × 4 fast preview and 48 × 16 span refinement; use the CLI or Python API for chord refinement. The full [new validation report](wing-validation-report.md) records residual sensitivity and numerical instabilities. Full reports are saved locally in
`results/wing/mesh-check.json`.

Three fresh XFOIL checks on the default analysis converged. XFOIL-minus-model
section Cd differences were approximately +0.0000241, +0.0001018 and +0.00000447;
XFOIL-minus-VLM target Cl differences were −0.02745, −0.00954 and −0.00276.
These are three section spot checks, not a broad validation dataset. Raw solver
records and `results/wing/default-section-checks.json` retain the exact inputs,
settings and results. No 3D experimental results are claimed.

## Remaining research gates

1. Refine both mesh axes, compare lift distributions and fixed-lift drag rankings
   with an independent low-speed solver; set a numerical convergence criterion.
2. Compare denser lift-matched section polars against fresh XFOIL at repeated
   seeds and conditions. Quantify failure rates and transition sensitivity.
3. Add physically meaningful feasibility limits: section lift/stall margin,
   bending/loading estimates, required lift, tail and trim as separate extensions.
4. The grouped 3D dataset and held-out wing surrogate are now implemented. Compare that surrogate against
   random/direct optimisation under equal total solver/time budgets, including
   training-data generation, trimming, failures and verification calls.
5. Validate promising wings with higher fidelity CFD or experimental data before
   drawing aircraft design conclusions. Cargo/airliner/fighter labels do not make
   this low-Re/Mach-0.1 model suitable for their full-scale flight regimes.

## Technical references

- [OpenAeroStruct aerodynamic walkthrough](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/aero_walkthrough.html):
  OpenMDAO/Geometry/AeroPoint coupling, symmetry, aerodynamic outputs and optimisation.
- [OpenAeroStruct geometry manipulation](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/advanced_features/geometry_manipulation.html):
  mesh, sweep, taper, dihedral and twist conventions.
- [OpenAeroStruct installation](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/installation.html):
  supported setup and dependencies.
- [MIT XFOIL](https://web.mit.edu/drela/Public/web/xfoil/):
  viscous 2D airfoil analysis and original solver documentation.
- [MIT AVL primer](https://web.mit.edu/drela/Public/web/avl/AVL_User_Primer.pdf):
  vortex-lattice assumptions and limits; AVL is a possible independent comparison,
  not the implemented solver in this branch.

The original Word research plan and technical guide are retained unchanged as
historical documents. This Markdown guide describes the additional 3D code;
it does not silently rewrite the preserved planning documents.
