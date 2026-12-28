"""Run after installation, with XFOIL_BIN set. Re-run to reuse cached results."""

from airfoil_ml import Airfoil, Conditions, XFoilRunner
from airfoil_ml.dataset import collect

runner = XFoilRunner()
shape = Airfoil(m=0.02, p=0.4, t=0.12)  # NACA 2412
conditions = [Conditions(alpha=angle, reynolds=500_000) for angle in (0, 2, 4, 6)]

for result in collect(runner, [shape], conditions, output="data/custom.csv"):
    if result["status"] == "ok":
        print(result["alpha"], result["CL"], result["CD"], result["CM"])
    else:
        print("Failed:", result["error"], "See:", result["run_directory"])

# Build at least 10 distinct successful geometries before training a model.
