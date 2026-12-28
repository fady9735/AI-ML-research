# Reproducible wing campaign

Run from the 3D Wing Lab root with its virtual environment. See `docs/wing-validation-report.md` for measured results and physical limits.

- `generate.py --workers 3`: frozen Latin-hypercube wing designs and geometry-grouped splits; real VLM labels, atomic resumable files. Existing source hashes must match.
- `fit.py`: compare polynomial/Ridge, extra-trees and gradient-boosted models; select on validation, then evaluate final tests and install only if the declared gates pass. Never tune against the reported final tests.
- `validate.py`, `domain_check.py`, `random_validation.py`: mesh and independent AeroSandbox comparisons. The last three use the optional `requirements-wing-validation.txt` environment. The independent implementation receives the exact full OAS camber mesh and matched references; it does not validate geometry construction.
- `check_sections.py`: forced fresh XFOIL checks, with separate panel/transition sensitivity. Needs the preserved 2D model and the matching local XFOIL binary.
- `report.py`: readable Markdown report and a real-data Matplotlib figure after the campaign.

Outputs remain in `results/wing-campaign-20261011/` and `data/wing-training/`. Those folders and trained artifacts are local, excluded by the existing `.gitignore`. To change the solver, domain or split, choose new output/campaign locations and preserve the old manifest; do not mix provenance or reuse final tests for selection.

The model emulates inviscid VLM coefficients at one mesh, not total aircraft drag or experimentally established performance. Every future optimisation comparison must count training-label generation, failures and verification in the ML budget.
