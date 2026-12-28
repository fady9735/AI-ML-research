# 3D branch changes

- Preserved current trained 2D source, documents, datasets/models and raw records
  in the verified archive identified by SNAPSHOT.json. Original remains unchanged.
- Created a full independent working copy; relocated copied run paths and prepared
  separate Python/website dependencies, solver, data and job state.
- Added a 3D wing page with orbitable NACA skin, planform/section/flight controls,
  real OpenAeroStruct VLM calculations, bounded 2D ML profile-drag coupling and
  JSON reports. Added navigation and an overview link.
- Added seeded direct wing design search at fixed area/span/lift, recording all
  actual VLM solves and failed/unsupported candidates. No wing ML model is trained.
- Added CLI commands, fresh XFOIL section spot checks and a mesh refinement script.
- Added 3d-wing-lab.md with equations, interfaces, actual checks and research gates.
  Original Word documents are byte-identical copies, retained as historical guides.
- Added pinned 3D dependencies; updated this copy's Docker recipe and separated its
  Compose project/image/data-volume names. Docker remains untested on this Mac.
- Added a one-click launcher using ports 3001/8001. The original uses 3000/8000.

Validation: 51-test Python suite passed; targeted wing checks passed after final
solver changes; TypeScript and production website builds passed; browser tests
covered analysis/search and desktop/mobile controls. Three fresh XFOIL section
checks converged. Mesh refinement materially changes results, so gains remain
preliminary. Detailed records live in results/wing and site-data/results/wing.

## 11 October 2026 — numerical validation and wing-model campaign

- Added real VLM data generation with frozen geometry-grouped train/validation/test splits and a separate fresh off-grid cohort. The previous 2D models and Word documents are unchanged.
- Compared two-axis mesh refinement and an independent AeroSandbox implementation. Recorded unstable boundary/stress cases; limited the wing model to a narrower explicit domain. Mesh convergence is not certified.
- Compared polynomial/Ridge regression, physics-based target scaling, extra-trees and gradient boosting. Extra-trees/boosting use three seeds. Selected on validation and checked held-out wings before installing an artifact.
- Added dedicated wing CLI prediction, protected API status/prediction/report endpoints and a beginner-friendly ML estimate panel with held-out errors. Full VLM analysis and section drag remain separate.
- Added fresh XFOIL section checks and separately stored panel/transition sensitivity.
- Fixed endpoint interpolation rounding at equal maximum NACA parameters, and enabled bounded higher-resolution mesh checks.
- See docs/wing-validation-report.md and results/wing-campaign-20261011/ for exact measured counts, errors, timings and remaining limitations.
