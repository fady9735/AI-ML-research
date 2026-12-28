# Coefficients, variables and data explained

This guide describes the quantities used by **this project**, from the shape sliders to the saved CSV and optimisation report. A *variable* is a quantity that can change. A *coefficient* is a normalised measure of aerodynamic behaviour. A *data point* is one airfoil evaluated at one operating condition—not one coordinate on its outline.

## 1. Start here: what the model learns

The workflow is **shape + flow conditions → XFOIL coefficients → training examples → model predictions → search → fresh XFOIL checks**.

One geometry can produce many aerodynamic data points. Twenty geometries evaluated at five angles and one Reynolds number request **20 × 5 × 1 = 100 points**. Some may fail to converge. The successful points become supervised-learning examples: inputs are the geometry and operating conditions; labels are XFOIL's CL, CD and CM.

A coordinate point, by contrast, is a pair `(x/c, y/c)` describing the outline. Many coordinate points define one geometry. A *polar* is a collection of aerodynamic results for a shape, typically over several angles at fixed Reynolds number, Mach number and transition settings.

**Three levels of evidence:** a model estimate approximates the training solver; an XFOIL result comes from the aerodynamic solver; a physical measurement comes from an experiment. Agreement between the first two is not experimental validation. “Best checked candidate” means best among this run's successfully verified candidates, not a proven global optimum.

## 2. Geometry: chord, camber, position and thickness

**Chord `c` (metres)** is the reference straight-line distance from the leading edge to the trailing edge. The leading edge meets the incoming flow; the trailing edge is the rear edge. The project uses a unit reference chord, so coordinates and shape parameters are dimensionless fractions. Changing physical chord while holding flow speed fixed also changes Reynolds number.

**Coordinates `x/c`, `y/c` (dimensionless)** locate points along and above/below the reference chord. `x/c = 0.4` means 40% along it. They are geometric coordinates, not lift or drag values. The export runs from the upper trailing edge through the leading edge to the lower trailing edge. It uses 101 cosine-spaced stations per side, sharing the leading-edge point: 201 outline points. Cosine spacing concentrates points near the edges. These geometry stations are distinct from XFOIL's solver panels.

**Mean camber line** lies halfway between the upper and lower surfaces in the NACA construction. It describes the airfoil's mean bend. It is not the upper surface itself.

| Symbol / code | Meaning | App units and code units | Current bounds |
|---|---|---|---|
| `m` | Maximum mean-line camber divided by chord | App: percent; code: fraction. 2% becomes `0.02`. | 0–6% |
| `p` | Chordwise location of maximum camber divided by chord | 40% becomes `0.4`. It is a location, not a height. | 20–70% |
| `t` | NACA nominal maximum thickness divided by chord | 12% becomes `0.12`. | 8–18% for data; optimisation minimum comes from the selected requirements |

**NACA 2412** encodes 2% camber, maximum camber at 40% chord, and 12% thickness. NACA 0012 is symmetric: camber is zero. For symmetric shapes the code always stores `p = 0.4`, because there is no unique maximum-camber location. The search uses continuous values, so an optimised shape need not correspond to a conventional four-digit integer name.

Camber and thickness affect loading and flow behaviour, but increasing either does not guarantee a better airfoil. Their effects depend on the operating point. The generated thickness distribution has a small finite trailing-edge gap; it is not a closed sharp-tip convention.

**Normalised section area `section_area = A_section/c²`** measures the enclosed cross-sectional area. For a fixed normalised shape, actual section area is this value times `c²`, in m². It is not wing planform area or wetted surface area. Wing span, total wing area, aspect ratio, induced drag and structural strength are not modelled here.

## 3. Flow conditions: angle, Reynolds number and Mach number

**Angle of attack `alpha` (degrees)** is the angle between the chord line and the incoming freestream direction. It describes orientation, not shape. The supported study range is −2° to 10°. The drawing stays unrotated for readability; XFOIL receives the selected angle. Lift often increases with angle in attached flow, but separation and stall can change that relationship. The app does not guarantee reliable stall prediction.

**Reynolds number `Re` / `reynolds` (dimensionless)** expresses the ratio of inertial to viscous effects:

`Re = rho × U × c / mu = U × c / nu`

Here `rho` is density (kg/m³), `U` is freestream speed (m/s), `mu` is dynamic viscosity (Pa·s), and `nu = mu/rho` is kinematic viscosity (m²/s). Current bounds are 100,000–1,000,000; the initial design point is 500,000. Reynolds number influences boundary-layer behaviour and drag. It is not a speed by itself: several combinations of fluid properties, speed and chord can give the same value. See [NASA's Reynolds-number explanation](https://www.grc.nasa.gov/www/k-12/airplane/reynolds.html).

**Mach number `M` / `mach` (dimensionless)** is `M = U/a`, where `a` is the local speed of sound (m/s). It describes compressibility effects. The project fixes it at **0.1**. Reynolds and Mach must be physically consistent with the chosen chord and fluid state for a real application. They are not independent knobs for a fixed aircraft and fixed atmosphere.

**`log10_reynolds`** is the base-10 logarithm of Reynolds number used as a model input. For example, `log10(500000) ≈ 5.699`. This numerical transformation is not a new flow property. The CSV stores the original Reynolds number.

## 4. Aerodynamic coefficients: CL, CD, CM and lift/drag

A coefficient removes the size of the reference dimensions and dynamic pressure from a force or moment. **Dimensionless does not mean independent of flow conditions.** The same airfoil has different coefficients at different angles, Reynolds numbers and Mach numbers.

Dynamic pressure is `q = 0.5 × rho × U²`, in pascals (N/m²). For the project's two-dimensional section, use forces and moment **per unit span**:

| Quantity | Definition | Interpretation |
|---|---|---|
| Lift coefficient `CL` | `CL = L′ / (q c)` | Lift acts perpendicular to the incoming freestream. Positive CL denotes positive lift under the solver's convention. |
| Drag coefficient `CD` | `CD = D′ / (q c)` | Drag acts along the freestream direction. Accepted labels must have `CD > 0`. Smaller drag is useful only alongside adequate lift and other requirements. |
| Pitching-moment coefficient `CM` | `CM = M′ / (q c²)` | Moment about the quarter-chord reference for this setup. Positive is nose-up; negative is nose-down. It is reported, but is not an optimisation constraint yet. |
| Lift-to-drag ratio `CL/CD` | `CL ÷ CD = L′/D′` | Aerodynamic efficiency at that operating point. A larger feasible positive value is the current search objective. |

`L′` and `D′` have units N/m of span. `M′` is moment per span, with units N·m/m. For a complete wing, force formulas instead use a wing reference area; the section coefficients alone do not determine whole-wing loads. [NASA's lift equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/) explains the force-normalisation principle.

**Illustrative arithmetic—not an experiment:** if `CL = 0.7` and `CD = 0.01`, lift/drag is 70. If density is 1.2 kg/m³, speed 30 m/s and chord 0.5 m, then `q = 540 Pa`, `L′ = 189 N/m`, and `D′ = 2.7 N/m`. With `CM = −0.05`, `M′ = −6.75 N·m/m`. These assumed coefficients are not claimed to be valid at those physical conditions.

A favourable CL/CD can hide inadequate lift, a large nose-down moment or an impractically thin section. The general research profile requires `CL ≥ 0.5` and `t ≥ 0.10`. Aircraft-inspired profiles now supply editable lift and thickness requirements and an optional maximum absolute pitching-moment coefficient. These geometric and coefficient limits do not establish structural strength or aircraft trim. CL is not a percentage, CD is not a force in newtons, and CM is not an angle in degrees.

**`log(CD)`** means natural logarithm of drag in model training. The model learns this transformed target and applies `exp()` to recover CD. All displayed drag errors and output coefficients use original CD units. This differs from `log10(Re)`.

## 5. Solver controls and convergence

These controls affect how XFOIL computes a result; they are not airfoil geometry or learned input features.

| Setting | Current default | Meaning |
|---|---|---|
| `panels` | 160 | Numerical surface discretisation. Changing it can change computed coefficients. More panels do not automatically guarantee a better answer. |
| `iterations` | 200 | Maximum solver iterations for one operating point; not the number of training epochs or search generations. |
| `timeout` | 30 seconds | Wall-clock limit on one external solver attempt. A timed-out attempt is a failure. |
| `ncrit` | 9 | Transition-model amplification threshold; it is not a turbulence percentage. Lower values generally represent earlier transition under a more disturbed environment within this model. |
| `trip_upper`, `trip_lower` | 1.0 | Forced-transition locations as chord fractions. Natural transition may occur before them; setting 1.0 does not force the entire surface to remain laminar. |

These solver-specific definitions and limitations are described in the [MIT XFOIL primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt). Solver convergence does not establish physical accuracy; separation, stall and transonic conditions require particular care.

**Converged result:** the process exited successfully and produced a finite matching polar row with positive drag. An exit code alone is insufficient. Missing rows, invalid coefficients, process failures and timeouts are recorded as failures rather than invented labels. Optimisation verification permits one additional attempt at 400 iterations; ordinary dataset generation does not silently retry.

Raw polar files may also contain **`CDp`**, the pressure contribution to drag, and **`Top_Xtr` / `Bot_Xtr`**, the computed upper/lower transition locations expressed as chord fractions. These are not extra ML targets in this project. Surface pressure coefficient **`Cp = (p_static − p_freestream)/q`** describes local surface pressure; it is different from camber-position `p` and from drag `CDp`. The current app does not collect or predict Cp distributions.

## 6. Read one dataset row and its metadata

Each CSV row represents a requested geometry and operating condition under a particular solver configuration. Identical requests overwrite the same CSV row, while raw attempt folders preserve the underlying runs. Therefore **CSV row count is not necessarily the historical solver-attempt count**.

| CSV field | Meaning and units |
|---|---|
| `m`, `p`, `t` | Shape fractions of chord; not percentages in the file. |
| `alpha` | Requested angle, degrees. |
| `reynolds`, `mach` | Dimensionless flow conditions. |
| `CL`, `CD`, `CM` | Accepted aerodynamic labels; blank for failed runs. |
| `geometry_id` | Hash identifier for canonical geometry parameters. Shared by operating points of the same shape; used to group dataset splits. |
| `key` | Hash identifying the complete solver request, including geometry, conditions and solver settings. |
| `status` | `ok` or `failed`; training uses only `ok` rows. |
| `error` | Failure explanation, such as a timeout or missing converged polar row. Blank on success. |
| `elapsed_seconds` | Wall-clock solver-attempt duration in seconds. A cache hit retains the original duration; it is not a new attempt. |
| `solver_sha256` | Fingerprint of the executable used to compute the result. |
| `settings_id` | Fingerprint of the solver/generator configuration. Training rejects mixed configurations. |
| `run_directory` | Local folder containing the commands, coordinates, solver log and result record. |

A **hash** is an identifier computed from content, not a physical measurement or quality score. Hashes help detect changed inputs or software. A **cache hit** reuses an identical saved request. Fresh optimisation verification deliberately bypasses the cache.

The JSON run record additionally contains `request` (nested geometry, conditions, settings and version fields), `executable`, `started_at` (UTC timestamp), `returncode` (process exit status when available), `cached`, `section_area`, and `coordinates_sha256`. The latter fingerprints the written geometry file. `commands.in`, `solver.log` and `polar.txt` preserve the exact instructions and raw output for investigation. Older cached records may predate some metadata fields.

Generation manifests record the sample seed, requested geometry batch or grid, completion status and counts of successful, failed, reused and newly attempted points. A seed makes a specified sampling procedure repeatable; it is not a physical property. Changing the Latin-hypercube batch size changes the sampled shapes. NACA 0012 and 2412 serve as anchor geometries.

## 7. Understand the model and its error metrics

A **feature** is an input; a **target** is an output being learned. Current features are `[m, p, t, alpha, log10(Re)]`; training targets are `[CL, log(CD), CM]`. Mach, transition and solver settings are fixed metadata, not extra varying features.

The data is divided by **geometry**, approximately 70% training, 15% validation and 15% testing. Training fits the model; validation selects its configuration; the test partition measures performance after selection. A 100-geometry dataset uses 70/15/15 shapes. Small datasets require rounding. Every operating point of one shape stays in the same partition to prevent leakage.

**Polynomial ridge regression** fits degree-2 combinations of input features, with a regularisation penalty to discourage unstable coefficients. Its regularisation `alpha` is a model hyperparameter—not aerodynamic angle of attack. The candidate values are 0.01, 0.1, 1 and 10. **Extra-trees regression** averages many randomised decision trees; this project uses 300 trees and tests minimum leaf sizes 1, 2 and 5. Neither method is guaranteed to be best for every dataset.

| Metric / field | Meaning |
|---|---|
| MAE | Mean absolute error: average `abs(prediction − XFOIL)`. If CL MAE is 0.02, the average absolute CL difference is 0.02—not automatically 2%. |
| RMSE | Root mean square error: `sqrt(mean((prediction − XFOIL)²))`. Large errors receive more weight than in MAE. |
| `mean_normalised_rmse` | Validation selection score: each target's physical-unit RMSE divided by that target's training standard deviation, then averaged over CL, CD and CM. Lower is better. A zero-variance training target is rejected. |
| `validation` | Scores for the candidate model configurations; used for model selection. |
| `test` | Physical-unit coefficient errors for the selected configuration on held-out geometries. |
| `selected_model` | Name of the chosen configuration; not an aerodynamic result. |
| `split_geometry_ids`, `split_rows` | Which shapes and how many successful rows belong to each partition. |
| `total_rows`, `successful_rows`, `failure_rate` | Dataset counts and fraction of CSV rows that failed. Failure fraction does not count overwritten historical attempts. |
| `dataset_sha256`, `sklearn_version`, `seed` | Data fingerprint, library version and split/randomness seed for reproducibility. |
| `outside_training_bounds` | Whether an input lies outside the training feature ranges. The default predictor rejects such requests. |
| `verified_by_xfoil` | False for a model prediction. This flag prevents presenting an estimate as a direct solver calculation. |

In a parity plot, each dot pairs an XFOIL test label with its model prediction. The diagonal represents perfect agreement. A small average error can still hide poor accuracy around an optimum or constraint. Being inside the input bounds does not ensure local training coverage. The current app does not provide calibrated confidence intervals.

## 8. Understand optimisation settings and results

A **design** is the ordered vector `[m, p, t, alpha]`. Reynolds number and Mach number are held fixed during a search. The objective is to maximise `CL/CD`, implemented by minimising its negative. **Feasible** means the required constraints are met; **converged** describes a numerical calculation. They are different: a converged result below the selected minimum CL is infeasible.

| Setting / report field | Meaning |
|---|---|
| `bounds` | Permitted design-variable intervals: the intersection of study limits and training ranges. Thickness has the selected additional minimum (10% for general research). |
| Search `seed` | Controls the stochastic differential-evolution search. Different seeds may find different candidates. |
| `maxiter` / generations | At most 200 population-update generations. A generation is not an XFOIL iteration. |
| Population multiplier | 15 times the number of free design variables: normally 60 candidate vectors for four variables. |
| `shortlist` / `candidates` | At most 20 distinct predicted-feasible designs retained for real checks; near-duplicates are filtered in normalised design space. |
| `surrogate_evaluations` | Number of unique design vectors evaluated by the model in the search. These do not run XFOIL. |
| Search `converged`, `termination` | Whether the search met its numerical stopping criterion and why it stopped. Neither proves a global optimum. |
| `budget`, `solver_attempts` | Maximum allowed and actual fresh XFOIL attempts for this run, including reference points and retries. Default budget: 54. |
| `attempts` | Ledger of fresh calls. `role` distinguishes reference/candidate checks; `parent_attempt` links a retry; `iterations` records its solver limit. |
| `predicted` | Surrogate coefficients and efficiency before solver verification. |
| `result`, `feasible`, `CL/CD` | Solver outcome, constraint decision and verified efficiency. The reported feasible efficiency is null if the check fails or violates constraints. |
| `prediction_gap` | Verified CL/CD minus predicted CL/CD for a feasible candidate. Positive means the model underestimated efficiency. It is an absolute ratio difference, not a percentage. |
| `winner` | Best feasible checked candidate, or null when none was verified. It may still be worse than the reference. |
| `reference`, `best_reference` | NACA 2412 at the seven prescribed angles and its best feasible converged result. |
| `gain_percent` | `100 × (winner_ratio / reference_ratio − 1)`. Negative means worse than the reference. Null means the required comparison is unavailable. |
| `candidate_rejection_rate` | Fraction of checked candidates that failed or were infeasible. Null when no candidates were checked. |
| Run `failure_rate` | Fraction of attempted solver calls that failed, including retries. This differs from the dataset's row-based failure rate. |
| `verification_complete`, `reference_complete` | Whether every shortlisted candidate / prescribed reference point received a check. Completion does not mean every check converged. |
| `budget_exhausted` | The attempt cap was reached. Read the completion fields to see whether work remains unverified. |
| `status` | Run stage or outcome, including `no_verified_feasible_candidate`. This is different from each individual attempt's `ok`/`failed` status. |
| `elapsed_seconds` | End-to-end duration of this optimisation invocation, including search and verification; excludes earlier data generation and training. |
| `model_sha256`, `training_dataset_sha256`, `solver_configuration` | Model/data fingerprints and solver setup used for traceability. |
| `training_dataset_rows`, `training_cost_note` | Context for the model's existing dataset, not a complete historical solver-cost ledger. |
| `output_directory` | Folder holding the report, raw runs and, when feasible, coordinate export and comparison plot. |

`best-airfoil.dat` contains normalised coordinates, not CAD geometry for a complete wing. `comparison.png` contrasts reference/candidate shapes and predicted/verified efficiency. A large gain from one small-data run is exploratory: panel sensitivity, transition sensitivity, repeated seeds and independent physical validation are still needed. The full plan's equal-budget comparison must also count training-data generation and earlier failures/retries; this single-run budget does not establish that ML is cheaper than direct optimisation.

## 9. Aircraft profiles and mission calculations

**Aircraft profile** (`profile`) names a provisional section-design use case: general research, cargo, commercial airliner, fighter, glider or light aircraft/trainer. It selects an initial `[m,p,t,alpha,Re]` and default search constraints. It is not a new geometry family or categorical ML feature. These presets represent aircraft-inspired low-speed studies at Mach 0.1, not validated aircraft specifications.

**`min_cl`** is the minimum acceptable *section* lift coefficient. **`min_thickness`** is a chord fraction, shown as a percentage in the interface. **`max_abs_cm`** bounds `abs(CM)` and may be disabled. Search maximises section CL/CD while satisfying these constraints, and fresh XFOIL verification checks them again. A pitching-moment bound does not calculate aircraft trim or stability. Profile and effective requirements are included in saved job inputs and optimisation reports.

The **mission calculator** uses mass `mass_kg` (kg), wing planform area `wing_area_m2` (m²), true speed `speed_m_s` (m/s), representative chord `chord_m` (m), density `density_kg_m3` (kg/m³), dynamic viscosity `dynamic_viscosity_pa_s` (Pa·s), local speed of sound `speed_of_sound_m_s` (m/s) and positive load factor `load_factor`. Load factor 1 represents steady level flight; larger values increase the required lift.

It computes `q = 0.5 rho U²`, `required_wing_cl = n mass g / (q S)` with `g = 9.80665 m/s²`, `Re = rho U chord / mu` and `Mach = U / a`. These are requirement calculations, not predicted aerodynamic results. The model does not calculate the atmosphere from altitude. Enter air properties for your chosen conditions.

**Wing CL is not local section CL.** Spanwise loading, sweep, induced drag, fuselage and tail effects are absent. You may deliberately use the wing value as a preliminary section target, but must verify that assumption with a wing model. The calculator reports Reynolds outside 100,000–1,000,000, Mach different from 0.1, or CL outside the editable target range (0,2]. It never clips or substitutes conditions. Engine compatibility does not guarantee training-data coverage or convergence.

The cargo preset emphasises higher minimum lift and thickness; the airliner preset is a low-speed transport-inspired study; the fighter preset is a thin subsonic section study; the glider preset emphasises section efficiency; and the trainer preset uses moderate lift and thickness. Values are research starting assumptions. The [MIT XFOIL primer](https://web.mit.edu/drela/Public/web/xfoil/xfoil_doc.txt) describes the solver’s isolated-airfoil scope and high-speed limitations. See [NASA’s lift equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/) and [similarity parameters](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/similarity-parameters/) for the mission arithmetic.
