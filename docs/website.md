# Airfoil Lab website

The original Streamlit application is still runnable from `app.py`. A complete frozen copy of its source, tests, fonts and documents is in [`archive/streamlit-baseline-2026-09-23.zip`](../archive/streamlit-baseline-2026-09-23.zip). The original Word [research plan](research-plan.docx), [variables guide](variables-guide.md), and [analysis and user guide](../ML%20Aero%20Analysis%20and%20User%20Guide.docx) remain available separately. Generated datasets, solver runs and trained models stay off GitHub.

The website consists of:

| Part | Location | Purpose |
| --- | --- | --- |
| Next.js site | `web/` | Home, interactive design lab, run history, searchable guide |
| FastAPI service | `website/api.py` | Input validation, model predictions, jobs, downloads, access key |
| Single worker | `website/worker.py` | XFOIL evaluations, resumable data collection, training, verification |
| Persistent state | `site-data/` locally or Docker volume | SQLite queue, raw XFOIL records, CSV, models, reports |
| Docker deployment | `compose.yaml`, `docker/` | XFOIL build, API, worker, site, reverse proxy |

The geometry, solver, surrogate and optimiser are the same `airfoil_ml` Python package used by Streamlit. Aircraft-inspired section profiles and a mission calculator are now available. Profiles apply editable lift, thickness and optional moment requirements; they do not model a whole aircraft. The engine retains the study assumptions: continuous NACA four-digit geometry, fixed Mach 0.1, 2D section analysis, and XFOIL verification of proposed optima. Neither interface supplies experimental flight validation.

## Local development

On this project Mac, double-click `Launch Airfoil Website.command` in Finder. It starts the three local services, opens `http://127.0.0.1:3000/` and keeps them running while its Terminal window is open. Press Ctrl+C in that window to stop them. If a downloaded launcher lacks executable permission, run `chmod +x "Launch Airfoil Website.command"` once. The launcher uses the existing `.venv`, local XFOIL executable, installed `web/node_modules` and separate `site-data/` storage. `Launch Airfoil Lab.command` starts the older Streamlit interface on port 8501.

On the project Mac, the existing `.venv`, MIT XFOIL and the bundled Codex Node runtime were used to verify the implementation. For a new machine, install Python 3.11+, Node 20.9+ and pnpm, provide a working XFOIL executable, then run:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[website,dev]'
cd web
pnpm install --frozen-lockfile
cd ..
# Set XFOIL_BIN if the executable is not at .tools/Xfoil/bin/xfoil.
python -m uvicorn website.api:app --host 127.0.0.1 --port 8000
```

In another terminal run `python -m website.worker`. In a third run `cd web && pnpm dev`. Open `http://127.0.0.1:3000`. Next.js proxies `/api/` to the local Python service. Only one worker should process the shared dataset and model. If a worker exits while running a job, the next worker marks it interrupted; submitting the job again reuses completed XFOIL records.

To **copy** the existing local Streamlit research data into the website's separate storage, run `python -m website.migrate` before starting new website jobs. This copies the CSV, raw solver records and model without changing their originals. It refuses to overwrite existing website data. This migration was tested on the project's 2,920-row dataset. The copied model can be used for local prediction with the same Mac XFOIL binary. A model trained against a different solver binary will be rejected for optimisation; generate and train a new dataset on the deployment's XFOIL build instead of mixing solvers.

## Portable Docker deployment

On a machine with Docker Engine and Compose, copy `.env.example` to `.env`, replace `SITE_API_TOKEN` with a unique random owner secret of at least 24 characters, and optionally set a different `SITE_VIEWER_TOKEN` of at least 24 characters for friends. Then run:

```bash
cp .env.example .env
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
# Put the printed value into SITE_API_TOKEN in .env.
docker compose up --build -d
```

The default `SITE_DOMAIN=:80` serves `http://localhost` for local testing. For a public server, point your domain's DNS to the host and set `SITE_DOMAIN` to that domain. Caddy will serve the site and API on the same origin and manage HTTPS. Open only ports 80 and 443 on the host. Docker builds MIT XFOIL 6.996 from its official source and checks the downloaded archive's SHA-256 before compiling. The site starts with an empty persistent volume; generate a dataset and train a model through **Runs & data**. Keep the `airfoil_state` volume when rebuilding or updating containers. Back it up alongside `.env` before maintenance.

The website is a **single research workspace** protected by server-side access keys. The owner key can run and cancel jobs and download generated research artifacts. The optional visitor key can view the workspace, inspect job status, read the guide and documents, and request model estimates; it cannot run XFOIL jobs, train or optimise, cancel jobs, or download generated datasets and reports. Anyone with a visitor key can see the shared research history, so share it only with people who should see that information. Keys are entered in the browser and kept in that browser's session storage; they are never committed to the repository. Separate user accounts and private per-user projects would require a further access-control and data-isolation layer. Production mode refuses to start with the example owner key. The API limits job inputs, active jobs and hourly submissions, runs a single worker, and gives each XFOIL call a timeout. The HTTP process never executes long solver jobs itself.

Docker Compose files and the Linux XFOIL build are supplied for deployment, but this Mac does not have Docker installed, so the image build has not been verified here. The Python API, actual macOS MIT XFOIL binary, migrated dataset, Next.js production build and browser workflows were verified locally. A public domain has not been deployed.

## Workflow and saved results

- **Design lab:** adjust camber, camber position, thickness, angle of attack and Reynolds number. Predictions are labelled unverified. XFOIL checks are queued and saved.
- **Runs & data:** generate up to 100 shapes per job on either 3 starter points per shape or the 21-point research pilot grid. Train the polynomial/extra-trees surrogate with geometry-grouped splits. Search up to 200 generations, shortlist up to 20 candidates and spend at most 54 new solver calls on reference and candidate verification.
- **Field guide:** search the complete variables guide and download the two Word documents.
- **Artifacts:** authenticated downloads provide dataset CSV, test metrics, optimisation reports and verified airfoil coordinates. Job progress and results persist in SQLite; raw solver attempts, metadata and model files live in the persistent state directory.

The website shares the existing project's scientific limitations: no three-dimensional wing model, no independent physical validation, and no completed repeated-seed equal-budget comparison. The [research plan](research-plan.docx) describes those later experiments.

## Aircraft workflow

Use Aircraft profiles to understand provisional defaults and calculate mission requirements. Apply a preset separately in Design lab or Runs & data. The latter allows requirement overrides and records them in queued jobs. Quick generation uses that page’s selected study Reynolds; full generation uses the original 21-point pilot grid. Unsupported mission conditions are displayed without generating aerodynamic predictions. Field guide includes the new definitions and downloads the technical code guide.

New protected endpoints are `GET /api/v1/aircraft-profiles` and `POST /api/v1/mission`. Owner and viewer keys can read presets and calculate mission requirements. Job submissions remain owner-only. `POST /api/v1/jobs` accepts `profile`, `min_cl`, `min_thickness`, `max_abs_cm`, and `disable_moment_limit`; omitted design values use profile defaults. Effective requirements are saved when a job is queued.
