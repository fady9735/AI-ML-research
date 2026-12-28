"""Post-hoc joint-mesh checks of medium-grid quality misses, without retuning."""
import hashlib
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from threadpoolctl import threadpool_limits
from research.focused_wing.followup.run import freeze, read
from airfoil_ml.wing.study.protocol import atomic_json, locked
from airfoil_ml.wing.study.solver import Budget, LiftEvaluator, ReusableVLM


def main():
    folder = ROOT/"results/focused-wing-followup"
    config = read(ROOT/"research/focused_wing/followup/protocol.json")
    with locked(folder), threadpool_limits(limits=1):
        settings, frozen = freeze(folder, config)
        path = folder/"borderline-mesh-check.json"
        if path.exists():
            return
        records = [r for r in read(folder/"benchmark.json")["records"] if r["replicate_seed"] == config["replicate_seeds"][0]]
        direct = {r["request_index"]:r for r in records if r["method"] == "direct"}
        indices = [r["request_index"] for r in records if r["method"] == "uniform_ml" and
                   r["verification"]["candidate"]["CD_induced"] / direct[r["request_index"]]["verification"]["candidate"]["CD_induced"]
                   > 1+config["quality_tolerance_relative"]]
        start, budget, solvers, evaluators, rows = time.perf_counter(), Budget(10000), [], [], []
        try:
            for mesh in config["audit_meshes"]:
                solver = ReusableVLM(settings, mesh, budget)
                solvers.append(solver)
                evaluators.append(LiftEvaluator(settings, solver))
            for index in indices:
                target = frozen["requests"][index]
                selected = {r["method"]:r for r in records if r["request_index"] == index}
                data = []
                for evaluator, solver in zip(evaluators, solvers):
                    values = {"baseline": evaluator.evaluate(settings.baseline, target)}
                    for method in ("direct", "uniform_ml", "targeted_ml"):
                        values[method] = evaluator.evaluate(selected[method]["best"]["design"], target)
                    ratios = {m: values[m]["CD_induced"]/values["direct"]["CD_induced"] for m in ("uniform_ml", "targeted_ml")}
                    data.append({"mesh": list(solver.mesh), "values": values, "ratios_to_direct": ratios,
                                 "quality_passed": {m:r <= 1+config["quality_tolerance_relative"] for m, r in ratios.items()}})
                medium_ratios = {m:selected[m]["verification"]["candidate"]["CD_induced"] /
                                  direct[index]["verification"]["candidate"]["CD_induced"] for m in ("uniform_ml", "targeted_ml")}
                rows.append({"request_index": index, "target_CL": target, "medium_ratios": medium_ratios, "refined": data})
                print("Borderline quality", index, data[-1]["quality_passed"], flush=True)
        finally:
            attempts = [a for s in solvers for a in s.history]
            for solver in solvers:
                solver.close()
        atomic_json(path, {"classification": "Post-hoc diagnostic after inspecting quality plots; no changes to predeclared results, thresholds or trained models.",
                    "rows": rows, "attempts": attempts, "solver_calls": budget.calls,
                    "elapsed_seconds": time.perf_counter()-start,
                    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "parent_provenance_sha256": frozen["provenance_sha256"]})


if __name__ == "__main__":
    main()
