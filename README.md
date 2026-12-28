# Airfoil ML Optimisation

A Python research starter for generating two-dimensional NACA airfoil data with **MIT XFOIL** and training a machine-learning surrogate for lift, drag and pitching moment.

**Status:** geometry generation, on-demand XFOIL evaluation, resumable dataset collection and baseline model training are implemented. Constrained surrogate search with fresh XFOIL verification, aircraft-inspired section profiles, a mission requirements calculator and a beginner-friendly browser interface are implemented. The full research comparison experiments remain future work. The [original Word research plan](docs/research-plan.docx) is preserved as the original planning snapshot (its “not implemented” status describes that earlier delivery); this project implements the foundation of M1–M3 and the candidate-search/verification portion of M4, not the completed research study.

## New website and preserved baseline

A new multi-page website now lives in `web/`, backed by the Python API and persistent job worker in `website/`. It offers a responsive design lab, durable XFOIL and training jobs, saved results, protected downloads and the searchable field guide. See the [website setup and Docker deployment guide](docs/website.md). This Mac has been tested at `http://127.0.0.1:3000`; the original Streamlit app remains at `http://127.0.0.1:8501`.

For the quickest local start on this Mac, double-click **Launch Airfoil Website.command**. It opens `http://127.0.0.1:3000/` and runs the website, API and XFOIL worker together. Leave its Terminal window open; press Ctrl+C there to stop all three. If a freshly downloaded copy is not executable, run `chmod +x "Launch Airfoil Website.command"` once. The older **Launch Airfoil Lab.command** opens the original Streamlit app instead.

The exact pre-website Streamlit source and all research documents are preserved in [the baseline ZIP](archive/streamlit-baseline-2026-09-23.zip). The [analysis and user guide](ML%20Aero%20Analysis%20and%20User%20Guide.docx) is also included as a separate Word file. Generated data and trained models remain local and are not part of GitHub. The website is prepared for a portable Docker deployment; no public domain has been deployed yet.

## Aircraft profiles and technical documentation

Open **Aircraft profiles** to compare cargo, commercial airliner, fighter, glider and light-aircraft study assumptions and calculate wing lift demand, Reynolds number and Mach number from SI mission inputs. In **Design lab**, select a profile to apply a starting shape and flow point. In **Runs & data**, select a profile, edit minimum section CL, minimum thickness and the optional absolute CM limit, then search and verify. Quick datasets now use the selected study Reynolds number; the full pilot grid still spans three Reynolds numbers. The legacy Streamlit sidebar also supports profiles.

These are **provisional low-speed 2D section studies**, not validated production-aircraft models. Every profile maximises section CL/CD at Mach 0.1 within the existing geometry and Reynolds envelope. The mission calculator reports unsupported conditions without clipping them or sending them to XFOIL. Wing CL is not local section CL, and section lift/drag is not aircraft glide ratio. High-Re transport cruise, transonic/supersonic fighter flight, induced drag, sweep, stability, payload performance and structural strength need additional models. A thickness minimum is a geometry constraint only.

```bash
airfoil-ml profiles
airfoil-ml optimise --profile cargo --budget 34
# Explicit requirements override the profile defaults (thickness as a chord fraction)
airfoil-ml optimise --profile glider --min-cl 0.6 --min-thickness 0.12 --max-abs-cm 0.08
# Flight requirement arithmetic only; this does not run an aircraft solver
airfoil-ml mission --mass-kg 70000 --wing-area-m2 122 --speed-m-s 230 --chord-m 4
```

For CLI optimisation, omitted Reynolds defaults to the selected profile study point. Aircraft labels are not surrogate features: the same geometry and flow inputs have the same predictions. The constraints change which designs qualify. Search and solver verification use the same requirements, recorded in each report. NACA 2412 may be infeasible for a profile; in that case a reference gain is unavailable rather than reported as zero.

The [technical code guide](docs/technical-code-guide.docx) explains every project source module, coding paradigms, geometry equations, XFOIL integration, data provenance, ML methods, optimisation, aircraft profiles, mission calculations, web interfaces, job storage, deployment and tests. It is also downloadable from the web app’s Field guide. Earlier research documents and the archived baseline remain preserved.

## Start with the browser interface

On this Mac, double-click **Launch Airfoil Lab.command** in the project folder. Alternatively:

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Open **http://127.0.0.1:8501**. Four numbered tabs guide you through exploring a shape, generating data, training a model and finding a better shape. Inputs use percentages and degrees, with explanations beside the controls. The airfoil drawing updates as you move the sliders. Results explicitly separate model estimates from XFOIL evaluations. You can download the best checked airfoil's coordinates and the full search report.

Training checks the raw XFOIL provenance for every successful row and accepts numerically equal solver settings such as a 30-second timeout recorded as either `30` or `30.0`. It rejects genuinely different panel, transition, solver or wrapper settings. Keep the `data/runs/` records alongside the CSV so training can verify its labels. Repeating data generation reuses saved solver results, including older runs with an integer timeout. Completed optimisation reports are shown only for the model that produced them. A new model is written only after training and plotting finish, so a failed run does not replace the previous model.

For a fresh installation, use `python -m pip install -e '.[dev,ui]'`. If a downloaded macOS launcher is not executable, run `chmod +x "Launch Airfoil Lab.command"` once, or use the command above. The interface binds to your own computer, not a public server. Keep one active data-generation/training session per project. Stop the server with Ctrl+C in its terminal.

The interface uses a dark navy and mint theme, with bundled Space Grotesk headings and DM Sans text, dark scientific charts and a matching reference page. Fonts load locally and include their SIL Open Font Licenses in `assets/fonts/`.

## Learn the terminology

Open **Coefficients & data explained** in the app sidebar for the searchable reference page. It covers geometry, flow conditions, CL/CD/CM, solver settings, every CSV field, model errors and optimisation reports, with equations, units and worked examples. You can also read or download the [full guide](docs/variables-guide.md).

## Search and verify a design

```bash
export XFOIL_BIN="$PWD/.tools/Xfoil/bin/xfoil"
airfoil-ml optimise --seed 11
```

With the general research profile, this maximises predicted CL/CD at Re 500,000 and Mach 0.1, requiring CL ≥ 0.5 and thickness ≥ 10% chord. It follows the plan's `best1bin` differential evolution, population multiplier 15, at most 200 generations and no polishing. It retains up to 20 predicted-feasible candidates from the search history, separated by at least 0.02 in normalised design-space distance to avoid near-duplicate verification calls.

Search bounds are the intersection of the study bounds and the model's training ranges. For example, a model trained only at angles 0°, 4°, 8° searches within 0°–8°, not −2°–10°. It rejects Reynolds extrapolation and a mismatched solver configuration. Older models need retraining with their raw solver records present. Full training-range coverage does not guarantee reliable surrogate predictions.

The command first evaluates NACA 2412 at the seven reference angles from the plan, then checks the shortlisted candidates. Every verification bypasses the cache. A failed check receives at most one fresh-process retry with 400 iterations. `--budget 54` caps all new reference, candidate and retry attempts; it is checked before every call. A smaller budget may leave candidates unverified. Feasible checked candidates are ranked by **XFOIL** CL/CD. A run can explicitly return no verified feasible candidate.

Each run gets a new folder in `results/optimisation/` containing `report.json`, raw solver attempts, and—when a candidate passes—`best-airfoil.dat` and `comparison.png`. Reports retain predicted and checked coefficients, feasibility, prediction gaps, reference performance, model/data hashes, search bounds, runtime and attempt costs. They identify unsuccessful or budget-limited verification. The GUI displays the latest completed run on reopening.

This is an exploratory design workflow. It is **not** the full five-seed equal-budget comparison. Training dataset row count is reported separately and is not treated as an exact historical solver-attempt count; earlier retries/reruns may add cost. Panel and transition sensitivity, direct-XFOIL/random-search comparators and independent physical validation remain outstanding. No global-optimum or experimentally validated gain is claimed.

## Command-line quick start

Python 3.11+ and a separate XFOIL executable are required. From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export XFOIL_BIN="/absolute/path/to/xfoil"

# One real solver evaluation: NACA 2412, alpha 4 degrees, Re 500,000
airfoil-ml evaluate --m 0.02 --p 0.4 --t 0.12 --alpha 4 --reynolds 500000

# Small starter dataset: 20 geometries x 3 angles = 60 requested points
airfoil-ml generate --count 20 --seed 42 --alphas 0 4 8 --reynolds 500000
airfoil-ml train
airfoil-ml predict --m 0.02 --p 0.4 --t 0.12 --alpha 4 --reynolds 500000
```

On this project's Mac, the virtual environment and local solver have already been set up. Use `export XFOIL_BIN="$PWD/.tools/Xfoil/bin/xfoil"` after activating `.venv`.

To reproduce the local macOS build, install GNU Fortran, the Apple command-line tools and [XQuartz](https://www.xquartz.org/), then run `sh scripts/build_xfoil_macos.sh`. This downloads official MIT XFOIL 6.996 and builds inside `.tools`; it does not install system-wide. On other platforms, supply a working XFOIL executable from your package manager or build the [official source](https://web.mit.edu/drela/Public/web/xfoil/). The wrapper uses subprocess, not a third-party Python XFOIL extension. Linux/Windows setup has not been tested here.

The tested environment is recorded in `requirements-tested.txt` (Python 3.14 on Apple Silicon); use `python -m pip install -r requirements-tested.txt` to reproduce those dependency versions when supported by your platform, then install this package. `pyproject.toml` allows a broader compatible environment.

## Generate data from Python

```python
from airfoil_ml import Airfoil, Conditions, XFoilRunner
from airfoil_ml.dataset import collect

runner = XFoilRunner()  # reads XFOIL_BIN, or finds xfoil on PATH
shape = Airfoil(m=0.02, p=0.4, t=0.12)

# Immediate result; failure records contain an error instead of coefficients.
result = runner.evaluate(shape, Conditions(alpha=4, reynolds=500_000))
print(result)

# Generate arbitrary requested conditions and save them for later training.
conditions = [Conditions(alpha=a, reynolds=500_000) for a in (0, 2, 4, 6)]
for result in collect(runner, [shape], conditions, "data/custom.csv"):
    print(result["status"], result["CL"], result["CD"], result["CM"])
```

See [examples/on_demand.py](examples/on_demand.py). Collection runs sequentially and saves after every requested point. Use one writer per CSV. Training needs at least 10 distinct successful geometries; a single shape's polar is insufficient for a geometry-held-out test.

Repeat a generation command to reuse cached results. Sampling includes NACA 0012 and 2412, with the remaining shapes drawn by seeded Latin hypercube sampling. Use a new seed to add a new batch. Changing `--count` changes the Latin hypercube sample; it does not preserve the previous sample prefix. Existing CSV rows are retained and identical requests are deduplicated. Use `--force` to run again and replace matching rows, including failures. Every fresh call is **one solver attempt**; there are no hidden retries. All attempt folders remain available.

For the planned pilot:

```bash
airfoil-ml generate --count 100 --seed 42 \
  --alphas -2 0 2 4 6 8 10 --reynolds 100000 500000 1000000 \
  --output data/pilot.csv
airfoil-ml train --data data/pilot.csv --output results/pilot
```

This requests 2,100 conditions before any explicitly requested reruns. It can take time; interrupting and repeating reuses completed cached points. The full pilot has **not** been run.

## Inputs and safeguards

| Variable | Starter envelope / setting |
|---|---|
| Maximum camber `m` | 0–0.06 of chord |
| Camber position `p` | 0.20–0.70 of chord; canonical 0.40 for symmetric shapes |
| Thickness `t` | 0.08–0.18 of chord |
| Angle of attack `alpha` | −2° to 10°, degrees |
| Reynolds number | 100,000–1,000,000, dimensionless |
| Mach number | Fixed 0.1 |
| Solver | 160 panels, 200 iterations, 30-second timeout |
| Transition | Ncrit 9; upper/lower trip locations x/c = 1.0 |

These follow the plan's provisional assumptions. The starter enforces this envelope; it does not imply that every point is physically reliable or will converge. Adjust solver settings through `SolverSettings` in Python, and keep sensitivity datasets in separate CSVs. A retry with 400 iterations, as proposed in the plan, is a separate explicit evaluation using `SolverSettings(iterations=400)`.

Each solver attempt gets an isolated folder with coordinates, input commands, stdout/stderr, polar output and JSON metadata. Metadata includes settings, executable SHA-256 and elapsed time. Cache keys include geometry, conditions, settings, solver binary and wrapper/geometry versions. A result requires a successful process exit and a finite polar row at the requested angle with positive drag. Timeouts, crashes and missing/nonconverged rows remain failures, never zero-valued training labels.

`m`, `p` and `t` describe geometry; angle of attack describes orientation to the flow. `section_area()` computes normalised cross-sectional area, **not whole-wing surface area**. Three-dimensional wing effects and induced drag are outside this study.

## Model and outputs

`airfoil-ml train` follows the plan: degree-2 polynomial ridge regression with regularisation in `{0.01, 0.1, 1, 10}`, versus 300-tree extra-trees regressors with minimum leaf size in `{1, 2, 5}`. Each target has its own regressor; trees use all features and one worker. Inputs are `[m, p, t, alpha, log10(Re)]`; targets are `[CL, log(CD), CM]`, with drag transformed back for reporting. Mach and transition settings remain fixed metadata.

Approximately 70% / 15% / 15% of geometries go to training / validation / test. All operating points of the same shape stay together. Preprocessing fits only training data. Validation selects the configuration using mean target RMSE normalised by training standard deviation in physical CL/CD/CM units; zero-variance training targets are rejected; the selected model is evaluated once on the held-out test set, without refitting. Failed points are excluded, and the dataset failure rate is reported. These errors measure XFOIL emulation, not experimental aerodynamic validity.

Generated artifacts are kept local and gitignored:

- `data/airfoils.csv`: successful points and failures.
- `data/runs/`: cached records and individual solver attempts, including reruns.
- `data/manifests/`: CLI generation settings, seeds, geometry IDs and completion counts.
- `results/model.joblib`: selected trained model; load only trusted model files.
- `results/metrics.json`: validation/test MAE and RMSE, split geometry IDs, seed and dataset hash.
- `results/test-predictions.png`: Matplotlib test parity plots.

Predictions are marked unverified. Requests outside the training feature ranges are rejected unless `--allow-extrapolation` is explicitly supplied. Being inside those ranges does not guarantee accuracy: re-evaluate candidates with XFOIL. Adding rows requires running `train` again; this is batch retraining, not online learning.

An initial local smoke run generated 60 requested points (20 shapes at 0°, 4°, 8°, Re 500,000): **59 converged and 1 failed**. This historical check demonstrates the pipeline; it does not establish a superior model or an optimisation benefit. Later local datasets may be larger and remain outside the repository.

## Project structure and next milestones

```text
src/airfoil_ml/
  aircraft.py       # profiles, section requirements and SI mission calculator
  geometry.py       # continuous NACA coordinates and section area
  xfoil.py          # subprocess runner, parsing, provenance, cache
  dataset.py        # sampling, operating grids and resumable CSV collection
  model.py          # grouped training, model selection, predictions and plots
  cli.py            # evaluate / generate / train / predict / optimise
  optimise.py       # constrained search, budgeted fresh verification
  interface.py      # shared dark interface and charts
app.py              # beginner-friendly local browser interface
pages/1_Reference.py
assets/fonts/       # bundled fonts and licences
examples/on_demand.py
scripts/build_xfoil_macos.sh
tests/
docs/research-plan.docx
```

Run `python -m pytest -q` for geometry, polar parsing, failure/timeout, cache, data-resume and grouped-model workflow checks. Solver unit tests use explicitly synthetic fixtures; the local smoke dataset above used the actual XFOIL executable.

Next, following the Word plan: complete the 2,100-point pilot; assess panel and transition sensitivity; then use the implemented SciPy differential evolution search to maximise `CL/CD` at Re 500,000 with `CL >= 0.5` and `t >= 0.10`. Verify proposed optima with fresh XFOIL runs. Compare against random search and direct XFOIL optimisation across repeated seeds, counting training generation, failures, reruns and final verification in equal solver-attempt budgets. The single-run surrogate search and fresh verification are implemented; the full comparison and sensitivity experiments have not been run.

## References

- [MIT XFOIL and source](https://web.mit.edu/drela/Public/web/xfoil/) · [user primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt)
- [ExtraTreesRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html) · [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
- [SciPy differential evolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html), constrained search implementation

XFOIL has limitations near strong separation, stall and transonic flow. Convergence does not establish physical accuracy; independent experimental or higher-fidelity validation remains necessary for physical claims.
