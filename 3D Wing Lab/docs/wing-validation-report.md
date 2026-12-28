# Wing validation and training — 11 October 2026

The new wing surrogate **passed the declared numerical-fidelity gates**. This is a surrogate of an attached-flow vortex-lattice solver, not an experimentally validated aircraft model. The original 2D model and all three Word documents remain unchanged; this work is in the separate 3D Wing Lab copy.

## What actually ran

- 9,100 real OpenAeroStruct evaluations on 1,300 mean-line wing geometries. No synthetic or ML-predicted labels were used.
- 840 training wings / 5,880 rows; 180 validation wings / 1,260 rows; 180 test wings / 1,260 rows; 100 fresh independent wings / 700 rows.
- Development wings have seven angles: −2°, 0°, 2°, 4°, 6°, 8°, 10°. Independent wings have seven seeded continuous angles, testing interpolation away from the training grid.
- Latin-hypercube geometry sampling, plus symmetric and identical-root/tip special cases. The split assignment was saved **before** collecting labels. Every angle from a wing stays in one split. Scale/thickness variants share the same dimensionless mean-line group, preventing inviscid-geometry leakage.
- 24 regression candidates. Extra-trees and gradient boosting each ran with seeds 41, 42 and 43. Selected model: **polynomial-3-ridge-0.1-physics-True**, using validation errors only.
- 0 failed/nonphysical training rows; failures were excluded from aerodynamic labels and retained in raw records.
- 20 additional random-wing numerical comparisons, each with the training mesh, a span-refined mesh and a chord-refined mesh; an independent AeroSandbox calculation used exactly the same full camber mesh, area, moment reference and wake alignment.
- 111 fresh matched-section XFOIL attempts on 40 wings; 110 converged and 1 failed. An additional 15 separate XFOIL runs checked panel count and transition sensitivity on five cases. Those settings were not mixed into training.

## Held-out surrogate fidelity

Each table cell shows **RMSE / R²** against OpenAeroStruct at the fixed training mesh. Coefficients are dimensionless; RMSE is an absolute coefficient error. R² is not a percentage of predictions that are correct.

| Split | Lift CL | Induced CD | Inviscid pitching CM |
| --- | --- | --- | --- |
| validation | 0.002500 / 0.999960 | 0.000168 / 0.999635 | 0.004082 / 0.999858 |
| test | 0.002396 / 0.999963 | 0.000138 / 0.999761 | 0.003907 / 0.999888 |
| independent | 0.001879 / 0.999971 | 0.000139 / 0.999718 | 0.002958 / 0.999900 |

The declared nRMSE limits were 0.05 for CL, 0.10 for induced CD and 0.05 for CM on both validation and independent data. Here nRMSE means RMSE divided by the reference target’s standard deviation. Predictions below induced CD −0.0001 are refused, with at most a 1% refusal rate permitted by the gate; smaller negative regression values are floored at zero. Validation refused 8 of 1,260 points; the independent cohort refused 1 of 700. Four additional independent predictions received the small-negative drag floor. The reported errors include every held-out point with nonnegative drag postprocessing, including points the app would refuse, so difficult cases were not removed from the error statistics. The full metrics file records those counts. Any returned estimate is still unverified by the solver.

The independent RMSE 95% intervals from 500 bootstraps of whole wing geometries are:

- CL: 0.001493–0.002276.
- CD_induced: 0.000088–0.000199.
- CM_pitch_inviscid: 0.002385–0.003388.

## Does more training help?

The chosen estimator was fitted again on 25%, 50%, 75% and 100% of the training wing groups, using a fixed seeded order and the same untouched validation wings. These curves were not used to change the final tests.

| Training wing geometries | Validation CL RMSE | Induced CD RMSE | CM RMSE |
| --- | --- | --- | --- |
| 210 | 0.006578 | 0.000258 | 0.009657 |
| 420 | 0.003364 | 0.000183 | 0.004721 |
| 630 | 0.002919 | 0.000171 | 0.004407 |
| 840 | 0.002500 | 0.000168 | 0.004082 |

## Numerical verification and its limits

The training mesh is **24 panels per half span × 16 chordwise panels**. App/CLI research defaults now use this mesh; fast preview retains 8 × 4. The low-level Python solver’s legacy defaults are retained, so research scripts should pass the mesh explicitly.

The following are RMSE differences on the 20 fresh numerical-check wings at α = 4°. These differences measure implementation or mesh sensitivity, not real-flight accuracy.

| Comparison against training mesh | CL | Induced CD | CM |
| --- | --- | --- | --- |
| independent solver | 0.001885 | 0.000094 | 0.001470 |
| span refined | 0.001668 | 0.000040 | 0.001656 |
| chord refined | 0.007401 | 0.000206 | 0.004697 |

The broad-domain stress case (aspect ratio about 3.2, sweep 20°, dihedral 10°, tip twist −6°, camber up to 6%) produced induced CD 0.036405 at 24 × 16 versus 0.011733 at 48 × 16 and 0.018624 from the independent solver. It is excluded from the wing-model envelope. A tested boundary inside the narrower envelope also showed induced CD increasing from 0.011692 to 0.015531 with span refinement. **The narrower envelope is a training domain, not a certification of mesh convergence.** The chord-refinement differences remain material for cambered sections. Do not use small predicted gains as engineering evidence without additional refinement and higher-fidelity checks.

A numerical similarity-scaling experiment did not resolve the stress-case instability; that change was not adopted. The raw preflight records remain separate from the training dataset. A real geometry bug was fixed: equal maximum NACA parameters could round just outside their permitted bounds during interpolation. Endpoint-difference interpolation now preserves those boundaries.

The independent comparison matches the input mesh rather than independently validating NACA geometry construction. Unit tests cover geometry symmetry, area, twist conventions, scale/thickness grouping, zero lift for symmetric wings and finite-wing trends. There is no wind-tunnel, flight or CFD validation in this delivery.

## Fresh section coupling checks

Matched-section CL RMSE: **0.016586**; profile CD RMSE: **0.000229**. These compare fresh XFOIL outputs with the VLM strip CL and lift-matched section-model drag estimate. They include polar interpolation/matching error, not just regression error. Nine of the 120 selected strip positions had no matched angle and were not sent to XFOIL; missing sections keep total drag unavailable. All failed runs remain failures.

Direct predictions of the preserved 2D model at the 110 converged XFOIL input points gave CL RMSE **0.016635**, CD RMSE **0.000229**, and CM RMSE **0.004047**. These avoid the strip-polar interpolation error and were not used for retraining or selecting models.

At the five panel-sensitivity points, 160-to-240-panel drag differences were at most 0.00001. Changing Ncrit from 9 to 5 increased converged CD by 0.00072–0.00153, and one of those five runs failed. These are small sensitivity samples, not universal error bounds. Fourteen of the 15 sensitivity runs converged.

The existing 58,059-row converged 2D model was retained. Fresh section checks supported keeping it; this campaign did not retrain it or combine different transition settings. Panel and transition sensitivity results are stored separately under `data/wing-section-sensitivity/`. These 2D checks cannot validate 3D induced drag or total-wing performance.

## Training domain and methods

| Input | Wing-model bounds |
| --- | --- |
| Aspect ratio | 8–30 |
| Tip/root chord ratio | 0.3–1 |
| Quarter-chord sweep | 0–15° |
| Dihedral | 0–6° |
| Tip twist | −4° to +2° |
| Root and tip maximum camber | 0–4% chord |
| Root and tip camber position | 20–70% chord |
| Angle of attack | −2° to +10° |

The solver runs at incompressible flow and the fixed Mach-0.1 app speed. Its dimensionless inviscid coefficients omit Reynolds number, thickness, density and absolute wing scale from the fitted inputs. Those quantities still matter for forces and viscous section drag. The generator uses 0.32 m root chord and 12% section thickness; other absolute scales are aerodynamic similarity assumptions, covered by a separate solver test rather than a broad physical training claim.

NumPy generates geometry and features. Thin-airfoil camber integrals provide root/tip zero-lift incidence and quarter-chord moment features. Polynomial/Ridge models are compared with and without physically motivated target scaling: induced CD × πAR and pitching CM / AR. These transformations are reversed before computing errors. Extra-trees and histogram gradient boosting provide nonlinear comparison models; gradient boosting uses log induced drag with a disclosed numerical floor for zero-lift cases. All labels are real VLM outputs.

| Validation candidate | CL RMSE | Induced CD RMSE | CM RMSE |
| --- | --- | --- | --- |
| polynomial-2-ridge-0.001-physics-False | 0.003529 | 0.000738 | 0.056708 |
| polynomial-2-ridge-0.1-physics-False | 0.003526 | 0.000738 | 0.056716 |
| polynomial-2-ridge-10-physics-False | 0.003911 | 0.000739 | 0.056695 |
| polynomial-3-ridge-0.001-physics-False | 0.002535 | 0.000112 | 0.018309 |
| polynomial-3-ridge-0.1-physics-False | 0.002500 | 0.000112 | 0.018192 |
| polynomial-3-ridge-10-physics-False | 0.004466 | 0.000134 | 0.018529 |
| polynomial-4-ridge-0.001-physics-False | 0.006223 | 0.000131 | 0.013318 |
| polynomial-4-ridge-0.1-physics-False | 0.005671 | 0.000108 | 0.010602 |
| polynomial-4-ridge-10-physics-False | 0.006885 | 0.000162 | 0.010980 |
| polynomial-2-ridge-0.001-physics-True | 0.003529 | 0.000623 | 0.012172 |
| polynomial-2-ridge-0.1-physics-True | 0.003526 | 0.000623 | 0.012174 |
| polynomial-2-ridge-10-physics-True | 0.003911 | 0.000621 | 0.012214 |
| polynomial-3-ridge-0.001-physics-True | 0.002535 | 0.000170 | 0.004139 |
| polynomial-3-ridge-0.1-physics-True | 0.002500 | 0.000168 | 0.004082 |
| polynomial-3-ridge-10-physics-True | 0.004466 | 0.000177 | 0.004982 |
| polynomial-4-ridge-0.001-physics-True | 0.006223 | 0.000192 | 0.006573 |
| polynomial-4-ridge-0.1-physics-True | 0.005671 | 0.000165 | 0.005252 |
| polynomial-4-ridge-10-physics-True | 0.006885 | 0.000189 | 0.007485 |
| extra-trees-400-seed-41 | 0.036149 | 0.001740 | 0.048658 |
| extra-trees-400-seed-42 | 0.036347 | 0.001741 | 0.049184 |
| extra-trees-400-seed-43 | 0.036164 | 0.001743 | 0.048648 |
| hist-gradient-800-seed-41 | 0.013654 | 0.000669 | 0.037422 |
| hist-gradient-800-seed-42 | 0.013654 | 0.000669 | 0.037422 |
| hist-gradient-800-seed-43 | 0.013654 | 0.000669 | 0.037422 |

## Cost, saved artifacts and repeatability

Recorded parallel generation wall time: **1539.8 s**. Summed generation worker time: **4607.1 s**; fitting/comparison time: **13.6 s**. These are separate from the wall time of parallel generation and from the validation campaigns. Cached solver setup is reused across angles within a wing.

Measured surrogate time: **0.166 ms** per single prediction and **1.273 ms** for 700 points, on this computer with one numerical thread. These timings exclude model loading and web transport. They are not a claim that ML saved work in this first campaign: generating its training labels cost 9,100 solver evaluations. Any future equal-budget optimisation comparison must include that cost, verification calls and failed attempts. Repeated-seed optimisation gains have not been established here.

- Raw training rows and strips: `data/wing-training/`, one atomic JSON file per wing, with split, geometry, angles, mesh and elapsed time.
- Frozen design manifest, source hashes, candidate model, per-split predictions and detailed reports: `results/wing-campaign-20261011/`.
- Installed wing model, if the declared gates pass: `results/wing-model/model.joblib` and `site-data/results/wing-model/model.joblib`, with adjacent `metrics.json`.
- Reusable campaign code: `research/wing_campaign/`. These scripts refuse solver-source changes against an existing campaign; start a new manifest/output location for a revised solver or domain. Existing output folders are resumable, not silently overwritten.
- Original 2D model paths remain `results/model.joblib` and `site-data/results/model.joblib`; they are not wing artifacts.

To repeat the completed campaign from this folder:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mplconfig" OPENMDAO_REPORTS=0 .venv/bin/python research/wing_campaign/generate.py --workers 3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mplconfig" OPENMDAO_REPORTS=0 .venv/bin/python research/wing_campaign/fit.py
.venv/bin/python -m airfoil_ml.wing predict --alpha 4
```

In Finder, open **Documents → Ml Aero → 3D Wing Lab**, then double-click **Launch 3D Wing Lab.command**. The **3D wing lab** page has **Estimate wing with ML**, held-out errors and **Analyse wing** for solver checks. Geometry changes clear stale estimates; unsupported input values are named in the error. The current design search continues using real VLM calculations and separate section-model profile drag. It has not been converted into an unverified ML search.

## Delivery checks

The complete Python suite passed: **56 tests**. TypeScript checking and the Next.js production build passed. The local API and browser were checked for prediction, out-of-domain refusal, research-mesh analysis, stale-result clearing and report download. Research/site wing-model files have matching SHA-256 hashes. The previous 2D artifacts and all three Word documents remain byte-identical. Docker and public hosting were not exercised.

## Remaining validation

Resolve induced-drag instability for extreme/boundary geometries; establish convergence across both mesh directions throughout the domain; compare with higher-fidelity or experimental data; validate off-design/stall behaviour with appropriate physics; quantify coupled profile-drag uncertainty across transition settings; and run fair repeated-seed optimisation comparisons that include all label-generation costs. A larger dataset alone cannot remove solver model error.

## Technical references

- [OpenAeroStruct aerodynamic setup and reference quantities](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/aero_walkthrough.html).
- [OpenAeroStruct mesh and surface configuration](https://mdolab-openaerostruct.readthedocs-hosted.com/en/latest/user_reference/mesh_surface_dict.html).
- [AeroSandbox vortex-lattice implementation](https://aerosandbox.readthedocs.io/en/master/_modules/aerosandbox/aerodynamics/aero_3D/vortex_lattice_method.html). Installed validation version: 4.2.10; the hosted documentation currently identifies itself as 4.2.6.
- [MIT XFOIL user documentation](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt).

![Fresh independent wing predictions versus real solver outputs](assets/wing-independent-predictions.png)
