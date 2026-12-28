"""Write a readable report and real-data diagnostic figure after the frozen campaign."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'results/wing-campaign-20261011'

def main():
 r=json.loads((HERE/'training-report.json').read_text());section=json.loads((HERE/'section-check-summary.json').read_text());direct=json.loads((HERE/'section-direct-model-check.json').read_text());random=json.loads((HERE/'random-validation.json').read_text());domain=json.loads((HERE/'domain-validation.json').read_text());keys=['CL','CD_induced','CM_pitch_inviscid']
 comparative={}
 for label in ['independent_solver','span_refined','chord_refined']:
  delta=np.array([[row[label][k]-row['training_mesh'][k] for k in keys] for row in random]);comparative[label]={'rmse':dict(zip(keys,np.sqrt(np.mean(delta**2,axis=0)).tolist())),'max_absolute_difference':dict(zip(keys,np.max(abs(delta),axis=0).tolist()))}
 (HERE/'numerical-summary.json').write_text(json.dumps(comparative,indent=2))
 def row(name,m):return '| '+name+' | '+' | '.join(f"{m[k]['rmse']:.6f} / {m[k]['r2']:.6f}" for k in keys)+' |'
 table='\n'.join(row(name,r['metrics'][name]) for name in ['validation','test','independent'])
 comp='\n'.join('| '+name.replace('_',' ')+' | '+' | '.join(f"{comparative[name]['rmse'][k]:.6f}" for k in keys)+' |' for name in comparative)
 learning='\n'.join('| '+str(c['training_geometries'])+' | '+' | '.join(f"{c['validation'][k]['rmse']:.6f}" for k in keys)+' |' for c in r['learning_curve'])
 alternatives='\n'.join('| '+c['name']+' | '+' | '.join(f"{c['validation'][k]['rmse']:.6f}" for k in keys)+' |' for c in r['candidates'])
 text=f'''# Wing validation and training — 11 October 2026

The new wing surrogate **{'passed' if r['gate']['passed'] else 'did not pass'} the declared numerical-fidelity gates**. This is a surrogate of an attached-flow vortex-lattice solver, not an experimentally validated aircraft model. The original 2D model and all three Word documents remain unchanged; this work is in the separate 3D Wing Lab copy.

## What actually ran

- {r['real_solver_calls']:,} real OpenAeroStruct evaluations on 1,300 mean-line wing geometries. No synthetic or ML-predicted labels were used.
- 840 training wings / {r['counts']['train']:,} rows; 180 validation wings / {r['counts']['validation']:,} rows; 180 test wings / {r['counts']['test']:,} rows; 100 fresh independent wings / {r['counts']['independent']:,} rows.
- Development wings have seven angles: −2°, 0°, 2°, 4°, 6°, 8°, 10°. Independent wings have seven seeded continuous angles, testing interpolation away from the training grid.
- Latin-hypercube geometry sampling, plus symmetric and identical-root/tip special cases. The split assignment was saved **before** collecting labels. Every angle from a wing stays in one split. Scale/thickness variants share the same dimensionless mean-line group, preventing inviscid-geometry leakage.
- {len(r['candidates'])} regression candidates. Extra-trees and gradient boosting each ran with seeds 41, 42 and 43. Selected model: **{r['selected']}**, using validation errors only.
- {r['failed_or_nonphysical_rows']} failed/nonphysical training rows; failures were excluded from aerodynamic labels and retained in raw records.
- {len(random)} additional random-wing numerical comparisons, each with the training mesh, a span-refined mesh and a chord-refined mesh; an independent AeroSandbox calculation used exactly the same full camber mesh, area, moment reference and wake alignment.
- {section['xfoil_calls']} fresh matched-section XFOIL attempts on 40 wings; {section['converged']} converged and {section['failed']} failed. An additional 15 separate XFOIL runs checked panel count and transition sensitivity on five cases. Those settings were not mixed into training.

## Held-out surrogate fidelity

Each table cell shows **RMSE / R²** against OpenAeroStruct at the fixed training mesh. Coefficients are dimensionless; RMSE is an absolute coefficient error. R² is not a percentage of predictions that are correct.

| Split | Lift CL | Induced CD | Inviscid pitching CM |
| --- | --- | --- | --- |
{table}

The declared nRMSE limits were 0.05 for CL, 0.10 for induced CD and 0.05 for CM on both validation and independent data. Here nRMSE means RMSE divided by the reference target’s standard deviation. Predictions below induced CD −0.0001 are refused, with at most a 1% refusal rate permitted by the gate; smaller negative regression values are floored at zero. Validation refused 8 of 1,260 points; the independent cohort refused 1 of 700. Four additional independent predictions received the small-negative drag floor. The reported errors include every held-out point with nonnegative drag postprocessing, including points the app would refuse, so difficult cases were not removed from the error statistics. The full metrics file records those counts. Any returned estimate is still unverified by the solver.

The independent RMSE 95% intervals from 500 bootstraps of whole wing geometries are:

'''
 for k in keys:text+=f"- {k}: {r['independent_rmse_95pct_geometry_bootstrap'][k][0]:.6f}–{r['independent_rmse_95pct_geometry_bootstrap'][k][1]:.6f}.\n"
 text+=f'''
## Does more training help?

The chosen estimator was fitted again on 25%, 50%, 75% and 100% of the training wing groups, using a fixed seeded order and the same untouched validation wings. These curves were not used to change the final tests.

| Training wing geometries | Validation CL RMSE | Induced CD RMSE | CM RMSE |
| --- | --- | --- | --- |
{learning}

## Numerical verification and its limits

The training mesh is **24 panels per half span × 16 chordwise panels**. App/CLI research defaults now use this mesh; fast preview retains 8 × 4. The low-level Python solver’s legacy defaults are retained, so research scripts should pass the mesh explicitly.

The following are RMSE differences on the {len(random)} fresh numerical-check wings at α = 4°. These differences measure implementation or mesh sensitivity, not real-flight accuracy.

| Comparison against training mesh | CL | Induced CD | CM |
| --- | --- | --- | --- |
{comp}

The broad-domain stress case (aspect ratio about 3.2, sweep 20°, dihedral 10°, tip twist −6°, camber up to 6%) produced induced CD 0.036405 at 24 × 16 versus 0.011733 at 48 × 16 and 0.018624 from the independent solver. It is excluded from the wing-model envelope. A tested boundary inside the narrower envelope also showed induced CD increasing from 0.011692 to 0.015531 with span refinement. **The narrower envelope is a training domain, not a certification of mesh convergence.** The chord-refinement differences remain material for cambered sections. Do not use small predicted gains as engineering evidence without additional refinement and higher-fidelity checks.

A numerical similarity-scaling experiment did not resolve the stress-case instability; that change was not adopted. The raw preflight records remain separate from the training dataset. A real geometry bug was fixed: equal maximum NACA parameters could round just outside their permitted bounds during interpolation. Endpoint-difference interpolation now preserves those boundaries.

The independent comparison matches the input mesh rather than independently validating NACA geometry construction. Unit tests cover geometry symmetry, area, twist conventions, scale/thickness grouping, zero lift for symmetric wings and finite-wing trends. There is no wind-tunnel, flight or CFD validation in this delivery.

## Fresh section coupling checks

Matched-section CL RMSE: **{section['matched_section_rmse']['CL']:.6f}**; profile CD RMSE: **{section['matched_section_rmse']['CD']:.6f}**. These compare fresh XFOIL outputs with the VLM strip CL and lift-matched section-model drag estimate. They include polar interpolation/matching error, not just regression error. Nine of the 120 selected strip positions had no matched angle and were not sent to XFOIL; missing sections keep total drag unavailable. All failed runs remain failures.

Direct predictions of the preserved 2D model at the 110 converged XFOIL input points gave CL RMSE **{direct['rmse']['CL']:.6f}**, CD RMSE **{direct['rmse']['CD']:.6f}**, and CM RMSE **{direct['rmse']['CM']:.6f}**. These avoid the strip-polar interpolation error and were not used for retraining or selecting models.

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
{alternatives}

## Cost, saved artifacts and repeatability

Recorded parallel generation wall time: **{json.loads((HERE/'generation-progress.json').read_text())['elapsed_seconds']:.1f} s**. Summed generation worker time: **{r['worker_seconds_sum']:.1f} s**; fitting/comparison time: **{r['training_seconds']:.1f} s**. These are separate from the wall time of parallel generation and from the validation campaigns. Cached solver setup is reused across angles within a wing.

Measured surrogate time: **{r['prediction_timing']['single_seconds']*1000:.3f} ms** per single prediction and **{r['prediction_timing']['batch_seconds']*1000:.3f} ms** for {r['prediction_timing']['batch_rows']} points, on this computer with one numerical thread. These timings exclude model loading and web transport. They are not a claim that ML saved work in this first campaign: generating its training labels cost {r['real_solver_calls']:,} solver evaluations. Any future equal-budget optimisation comparison must include that cost, verification calls and failed attempts. Repeated-seed optimisation gains have not been established here.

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
'''
 (ROOT/'docs/wing-validation-report.md').write_text(text)
 data=np.load(HERE/'independent-predictions.npz');truth=data['truth'];pred=data['predictions'];fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for i,(ax,key) in enumerate(zip(axes,keys)):
  ax.scatter(truth[:,i],pred[:,i],s=8,alpha=.4,color='#137c8b');lo=min(truth[:,i].min(),pred[:,i].min());hi=max(truth[:,i].max(),pred[:,i].max());ax.plot([lo,hi],[lo,hi],color='black',lw=1);ax.set(xlabel='OpenAeroStruct reference',ylabel='Surrogate prediction',title=f"{key}\nRMSE {r['metrics']['independent'][key]['rmse']:.5f}");ax.grid(alpha=.2)
 fig.suptitle('Fresh unseen wing geometries / off-grid angles • numerical fidelity only');folder=ROOT/'docs/assets';folder.mkdir(exist_ok=True);fig.savefig(folder/'wing-independent-predictions.png',dpi=160);plt.close(fig)
 print('Saved docs/wing-validation-report.md and diagnostic plot')
if __name__=='__main__':main()
