"""Prospective, resumable follow-up. Run from the project root, not the app.

All aerodynamic labels come from real OpenAeroStruct evaluations. No generated
analytic/test labels enter research outputs. The older frozen study is untouched.
"""
from dataclasses import replace
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("OPENMDAO_REPORTS", "0")

import joblib
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from threadpoolctl import threadpool_limits

from airfoil_ml.wing.study.protocol import Settings, atomic_json, digest, locked, provenance
from airfoil_ml.wing.study.solver import Budget, BudgetExceeded, LiftEvaluator, ReusableVLM
from airfoil_ml.wing.study.training import errors, infer, inputs

HERE = Path(__file__).resolve().parent
METHODS = ("baseline", "random_search", "direct", "uniform_ml", "targeted_ml")
LONG_METHODS = ("direct", "uniform_ml", "targeted_ml")


def read(path):
    return json.loads(Path(path).read_text())


def settings_for(config):
    return replace(Settings(), sampling_seed=config["sampling_seed"],
                   lift_levels=tuple(config["lift_levels"]),
                   base_mesh=tuple(config["base_mesh"]))


def freeze(folder, config):
    settings = settings_for(config)
    if config["additional_training_geometries"] % config["adaptive_batch_size"]:
        raise ValueError("Additional geometries must divide into full acquisition batches")
    if config["core_requests"] > max(config["workload_sizes"]):
        raise ValueError("Core requests must fit inside the largest workload")
    files = sorted(HERE.glob("*.py")) + [HERE / "protocol.json", HERE / "protocol.md"]
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    proof = {"config": config, "source": source, "solver": provenance(settings),
             "runtime": {"python": platform.python_version(),
                         **{p: version(p) for p in ("numpy", "scipy", "scikit-learn", "joblib")}}}
    proof = json.loads(json.dumps(proof))
    path = folder / "manifest.json"
    if path.exists():
        result = read(path)
        if result["provenance_sha256"] != digest(proof):
            raise ValueError("Frozen follow-up source/settings changed; preserve outputs and use a new folder.")
        return settings, result
    count = sum(config[k] for k in ("initial_training_geometries", "additional_training_geometries",
                                   "validation_geometries", "test_geometries"))
    unit = qmc.LatinHypercube(2, seed=config["sampling_seed"]).random(count)
    unit = unit[np.random.default_rng(config["sampling_seed"] + 1).permutation(count)]
    groups = []
    initial_n = config["initial_training_geometries"]
    train_n = initial_n+config["additional_training_geometries"]
    validation_end = train_n+config["validation_geometries"]
    for i, x in enumerate(unit):
        split = ("initial" if i < initial_n else "additional" if i < train_n else
                 "validation" if i < validation_end else "test")
        groups.append({"id": f"wing-{i:04d}", "design": list(settings.design(x)), "split": split})
    requests = np.random.default_rng(config["request_seed"]).uniform(
        min(config["lift_levels"]), max(config["lift_levels"]), max(config["workload_sizes"])).tolist()
    core_order = sorted(range(config["core_requests"]), key=lambda i: requests[i])
    audits = sorted({core_order[0], core_order[len(core_order)//2], core_order[-1]})
    # Seeds and method order are generated before any solver result is visible.
    schedule = []
    for seed in config["replicate_seeds"]:
        limit = max(config["workload_sizes"]) if seed == config["replicate_seeds"][0] else config["core_requests"]
        rng = np.random.default_rng(config["order_seed"] + seed)
        for i in range(limit):
            methods = METHODS if i < config["core_requests"] else LONG_METHODS
            schedule.append({"replicate_seed": seed, "request_index": i,
                             "methods": rng.permutation(methods).tolist()})
    result = {"schema_version": 1, "provenance": proof, "provenance_sha256": digest(proof),
              "geometries": groups, "requests": requests, "schedule": schedule,
              "audit_request_indices": audits,
              "acquisition_pool": qmc.LatinHypercube(2, seed=config["sampling_seed"] + 3).random(
                  config["adaptive_pool_size"]).tolist(),
              "physical_validation": False}
    preserved = ["docs/research-plan.docx", "docs/engineer-use-cases.docx", "docs/technical-code-guide.docx",
                 "docs/focused-wing-experiment-results.md", "results/model.joblib",
                 "results/wing-model/model.joblib", "results/focused-wing-study/model.joblib",
                 "results/focused-wing-study/manifest.json", "results/focused-wing-study/benchmark.json"]
    result["preserved_artifacts"] = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                                      for p in preserved if (ROOT/p).exists()}
    atomic_json(path, result)
    return settings, result


def mesh_screen(folder, config, settings, factory=ReusableVLM):
    path = folder / "mesh-screen.json"
    if path.exists():
        return read(path)
    start, budget = time.perf_counter(), Budget(100000)
    meshes = [config["base_mesh"], config["online_check_mesh"], *config["audit_meshes"]]
    solvers, rows, attempts = [], [], []
    cases = [(settings.baseline, cl) for cl in settings.lift_levels]
    cases += [((taper, twist), .5) for taper in settings.taper_bounds for twist in settings.twist_bounds_deg]
    try:
        for mesh in meshes:
            solver = factory(settings, mesh, budget)
            solvers.append((solver, LiftEvaluator(settings, solver)))
        for design, cl in cases:
            values, failures = [], []
            for solver, evaluator in solvers:
                try:
                    values.append({"mesh": list(solver.mesh), **evaluator.evaluate(design, cl)})
                except Exception as exc:
                    failures.append(f"{type(exc).__name__}: {exc}")
            change = abs(values[-1]["CD_induced"] / values[-2]["CD_induced"] - 1) if len(values) == 4 else None
            rows.append({"design": list(design), "target_CL": cl, "results": values,
                         "failures": failures, "last_joint_relative_change": change,
                         "passed": not failures and change <= config["audit_relative_drag_tolerance"]})
            atomic_json(folder / "mesh-screen-progress.json", {"rows": rows, "solver_calls": budget.calls})
            print("Mesh screen", len(rows), "/", len(cases), "passed", rows[-1]["passed"], flush=True)
    finally:
        for solver, _ in solvers:
            attempts.extend(solver.history)
            solver.close()
    result = {"rows": rows, "passed": all(r["passed"] for r in rows), "attempts": attempts,
              "solver_calls": budget.calls, "elapsed_seconds": time.perf_counter() - start,
              "classification": "Finite sampled joint-mesh sensitivity screen, not physical validation."}
    atomic_json(path, result)
    return result


def fit_polynomial(settings, rows, degree=3):
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), Ridge(alpha=1e-4))
    x = np.array([inputs(settings, r["design"], r["target_CL"]) for r in rows])
    y = np.array([[r["alpha_deg"], np.log(r["CD_induced"] / r["target_CL"]**2)] for r in rows])
    model.fit(x, y)
    return model


def predicted_optimum(settings, model, target, seed):
    def objective(unit):
        alpha, cd = infer(model, settings, [settings.design(unit)], [target])[0]
        return float(cd * 1e4) if (np.isfinite([alpha, cd]).all() and cd > 0 and
            settings.alpha_bounds_deg[0] <= alpha <= settings.alpha_bounds_deg[1]) else 1e6
    solution = differential_evolution(objective, [(0, 1)] * 2, seed=seed, popsize=10,
                                      maxiter=80, tol=1e-8, polish=True)
    return solution


def acquire(settings, config, frozen, training_groups, round_index):
    """Only training groups enter this function, including bootstrap selection."""
    start = time.perf_counter()
    if any(g["group"]["split"] not in ("initial", "additional", "targeted") for g in training_groups):
        raise ValueError("Acquisition may access training labels only")
    train_rows = [r["raw"] for g in training_groups for r in g["rows"] if r["status"] == "success"]
    central = fit_polynomial(settings, train_rows)
    optima = np.array([predicted_optimum(settings, central, cl,
                      config["sampling_seed"] + 100*round_index + i).x for i, cl in enumerate(settings.lift_levels)])
    pool = np.vstack([np.asarray(frozen["acquisition_pool"]), optima])
    rng = np.random.default_rng(config["sampling_seed"] + 400 + round_index)
    predictions = []
    pool_x = np.array([inputs(settings, settings.design(x), cl) for x in pool for cl in settings.lift_levels])
    for _ in range(config["committee_size"]):
        indices = rng.choice(len(training_groups), len(training_groups), replace=True)
        rows = [r["raw"] for i in indices for r in training_groups[i]["rows"] if r["status"] == "success"]
        committee = fit_polynomial(settings, rows)
        predictions.append(committee.predict(pool_x)[:, 1].reshape(len(pool), -1))
    disagreement = np.max(np.std(predictions, axis=0), axis=1)
    distance_to_optimum = np.min(np.sum((pool[:, None] - optima[None])**2, axis=2), axis=1)
    scores = disagreement * (1 + 2*np.exp(-distance_to_optimum / .04))
    existing = np.array([settings.normalise(g["group"]["design"]) for g in training_groups])
    heldout = np.array([settings.normalise(g["design"]) for g in frozen["geometries"]
                       if g["split"] in ("validation", "test")])
    selected, chosen = [], []
    for _ in range(config["adaptive_batch_size"]):
        distance = np.min(np.sum((pool[:, None] - existing[None])**2, axis=2), axis=1)
        valid = distance >= .05**2
        valid &= np.min(np.sum((pool[:, None] - heldout[None])**2, axis=2), axis=1) > 1e-16
        if not valid.any():
            valid = distance > 1e-16
            valid &= np.min(np.sum((pool[:, None] - heldout[None])**2, axis=2), axis=1) > 1e-16
            order = np.where(valid, distance, -np.inf)
        else:
            order = np.where(valid, scores, -np.inf)
        index = int(np.argmax(order))
        if not np.isfinite(order[index]):
            raise ValueError("No distinct training candidate remains")
        selected.append(index)
        chosen.append(pool[index])
        existing = np.vstack([existing, pool[index]])
    return {"round": round_index, "selected_units": np.array(chosen).tolist(), "pool_indices": selected,
            "scores": scores[selected].tolist(), "predicted_optima_units": optima.tolist(),
            "training_ids": [g["group"]["id"] for g in training_groups],
            "elapsed_seconds": time.perf_counter() - start, "uses_heldout_labels": False}


def labels(folder, config, settings, frozen, method, factory=ReusableVLM):
    output = folder / "training" / method
    output.mkdir(parents=True, exist_ok=True)
    if (output / "model-selection.json").exists():
        return read(output / "model-selection.json")
    start = time.perf_counter()
    saved = sorted((output / "labels").glob("*.json")) if (output / "labels").exists() else []
    already = [read(p) for p in saved]
    budget = Budget(config["training_call_cap"], sum(len(g["attempts"]) for g in already))
    solver = factory(settings, settings.base_mesh, budget)
    evaluator = LiftEvaluator(settings, solver)
    # Resume restores trusted exact numerical cache entries, never model guesses.
    for record in already:
        if record["provenance_sha256"] != frozen["provenance_sha256"]:
            raise ValueError("Label provenance changed")
        for row in record["rows"]:
            if row["status"] == "success":
                raw = row["raw"]
                solver.cache[(*raw["design"], raw["alpha_deg"])] = raw
    def generate(group):
        path = output / "labels" / (group["id"] + ".json")
        if path.exists():
            result = read(path)
            if result["group"] != group:
                raise ValueError("A saved geometry has changed")
            return result
        begin, tick = len(solver.history), time.perf_counter()
        rows = []
        for cl in settings.lift_levels:
            try:
                rows.append({"status": "success", "raw": evaluator.evaluate(group["design"], cl)})
            except Exception as exc:
                rows.append({"status": "failure", "target_CL": cl, "error": f"{type(exc).__name__}: {exc}"})
        result = {"group": group, "rows": rows, "attempts": solver.history[begin:],
                  "provenance_sha256": frozen["provenance_sha256"], "elapsed_seconds": time.perf_counter()-tick}
        atomic_json(path, result)
        return result
    try:
        groups = [g for g in frozen["geometries"] if g["split"] == "initial"]
        training_groups = [generate(g) for g in groups]
        if method == "uniform":
            training_groups.extend(generate(g) for g in frozen["geometries"] if g["split"] == "additional")
        elif method == "targeted":
            rounds = config["additional_training_geometries"] // config["adaptive_batch_size"]
            for index in range(rounds):
                path = output / "acquisition" / f"{index}.json"
                selection = read(path) if path.exists() else acquire(settings, config, frozen, training_groups, index)
                if selection["training_ids"] != [g["group"]["id"] for g in training_groups]:
                    raise ValueError("Acquisition history changed")
                atomic_json(path, selection)
                for i, unit in enumerate(selection["selected_units"]):
                    training_groups.append(generate({"id": f"targeted-{index:02d}-{i:02d}",
                                                     "design": list(settings.design(unit)), "split": "targeted"}))
                print("Targeted training round", index+1, "training geometries", len(training_groups), flush=True)
        else:
            raise ValueError(method)
        for g in frozen["geometries"]:
            if g["split"] in ("validation", "test"):
                generate(g)
    finally:
        solver.close()
        path = output / "generation-sessions.json"
        sessions = read(path) if path.exists() else []
        sessions.append({"elapsed_seconds": time.perf_counter()-start,
                         "new_solver_calls": len(solver.history)})
        atomic_json(path, sessions)
    records = [read(p) for p in sorted((output / "labels").glob("*.json"))]
    train_rows = [row["raw"] for g in training_groups for row in g["rows"] if row["status"] == "success"]
    validation = [row["raw"] for g in records if g["group"]["split"] == "validation"
                  for row in g["rows"] if row["status"] == "success"]
    if not train_rows or not validation:
        raise ValueError("No successful training/validation labels")
    fit_start, candidates = time.perf_counter(), []
    for degree in (2, 3):
        model = fit_polynomial(settings, train_rows, degree)
        metrics = errors(np.array([[r["alpha_deg"], r["CD_induced"]] for r in validation]),
                         infer(model, settings, [r["design"] for r in validation], [r["target_CL"] for r in validation]))
        candidates.append((metrics["drag_relative_rmse"] + metrics["alpha_rmse_deg"]/10, degree, model, metrics))
    _, degree, model, metrics = min(candidates, key=lambda c: c[0])
    passed = (metrics["drag_relative_rmse"] <= settings.validation_drag_relative_rmse and
              metrics["alpha_rmse_deg"] <= settings.validation_alpha_rmse_deg)
    failed = sum(r["status"] != "success" for g in records for r in g["rows"])
    artifact = {"model": model, "provenance_sha256": frozen["provenance_sha256"],
                "kind": "followup_prescribed_lift", "method": method}
    temporary = output / "model.joblib.tmp"
    joblib.dump(artifact, temporary)
    temporary.replace(output / "model.joblib")
    report = {"method": method, "degree": degree, "validation": metrics,
              "validation_gate_passed": passed and failed == 0,
              "solver_calls": sum(len(g["attempts"]) for g in records),
              "failed_labels": failed, "failed_solver_attempts": sum(a["status"] == "failure" for g in records for a in g["attempts"]),
              "training_geometries": len(training_groups), "total_geometries": len(records),
              "generation_seconds": sum(s["elapsed_seconds"] for s in read(output / "generation-sessions.json")),
              "selection_seconds": time.perf_counter()-fit_start,
              "model_sha256": hashlib.sha256((output / "model.joblib").read_bytes()).hexdigest(),
              "labels_sha256": digest(records), "provenance_sha256": frozen["provenance_sha256"],
              "selection": "Validation only, degree 2/3, Ridge alpha 1e-4; test not used.",
              "candidates": [{"degree": c[1], "validation": c[3]} for c in candidates]}
    atomic_json(output / "model-selection.json", report)
    print("Training", method, report["solver_calls"], "calls, validation passed", report["validation_gate_passed"], flush=True)
    return report


def load_model(folder, frozen, method):
    output = folder / "training" / method
    report = read(output / "model-selection.json")
    path = output / "model.joblib"
    if report["model_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Model integrity mismatch")
    artifact = joblib.load(path)  # Only our own trusted, hashed local files.
    if artifact["provenance_sha256"] != frozen["provenance_sha256"]:
        raise ValueError("Model provenance mismatch")
    return artifact["model"], report


def final_tests(folder, settings, frozen):
    # Both selections must exist before either final test result is published.
    if any(not (folder / "training" / m / "model-selection.json").exists() for m in ("uniform", "targeted")):
        raise ValueError("Freeze both models before accessing final test labels")
    for method in ("uniform", "targeted"):
        path = folder / "training" / method / "final-test.json"
        if path.exists():
            continue
        model, report = load_model(folder, frozen, method)
        records = [read(p) for p in sorted((path.parent / "labels").glob("*.json"))]
        rows = [r["raw"] for g in records if g["group"]["split"] == "test" for r in g["rows"] if r["status"] == "success"]
        metrics = errors(np.array([[r["alpha_deg"], r["CD_induced"]] for r in rows]),
                         infer(model, settings, [r["design"] for r in rows], [r["target_CL"] for r in rows]))
        atomic_json(path, {"metrics": metrics, "model_sha256": report["model_sha256"],
                           "test_geometry_ids": [g["group"]["id"] for g in records if g["group"]["split"] == "test"],
                           "refitted_after_test": False})


class MethodState:
    """Caches and warm starts are private to one competitor/replicate."""
    def __init__(self, settings, config, factory=ReusableVLM):
        self.settings, self.config, self.factory = settings, config, factory
        self.budget = Budget(10000000)
        self.coarse = factory(settings, config["base_mesh"], self.budget)
        self.fine = factory(settings, config["online_check_mesh"], self.budget)
        self.evaluator = LiftEvaluator(settings, self.coarse)
        self.fine_evaluator = LiftEvaluator(settings, self.fine)
        self.previous_design = None
        self.resume_seconds = 0.0

    def restore(self, record):
        for name, solver in (("search_attempts", self.coarse), ("verification_attempts", self.fine)):
            for entry in record.get(name, []):
                if entry["status"] == "success":
                    raw = entry["result"]
                    solver.cache[(*raw["design"], raw["alpha_deg"])] = raw
        if record.get("best") and record["status"] == "verified":
            self.previous_design = record["best"]["design"]

    def close(self):
        self.coarse.close()
        self.fine.close()


def online_search(state, method, target, seed, model=None):
    """Explicit incidence constraint removes nested trimming from SLSQP."""
    settings, config = state.settings, state.config
    tick, before = time.perf_counter(), state.budget.calls
    ca, fa = len(state.coarse.history), len(state.fine.history)
    # Two bounded lift trims on the jointly refined mesh, including baseline.
    state.budget.limit = before + config["online_call_cap"] - 2*settings.trim_max_calls
    diagnostics, best, baseline, checked = {}, None, None, None
    try:
        baseline = state.evaluator.evaluate(settings.baseline, target)
        best = baseline
        def evaluate_design(design):
            nonlocal best
            raw = state.evaluator.evaluate(design, target)
            if raw["CD_induced"] < best["CD_induced"]:
                best = raw
            return raw
        try:
            if method == "direct":
                initial_design = state.previous_design
                if initial_design is None:
                    initial_design = settings.design(np.random.default_rng(seed).uniform(0, 1, 2))
                initial = evaluate_design(initial_design)
                low, high = settings.alpha_bounds_deg
                def raw_eval(unit):
                    nonlocal best
                    unit = np.clip(unit, 0, 1)
                    raw = state.coarse.run(settings.design(unit[:2]), float(low + unit[2]*(high-low)))
                    if abs(raw["CL"]-target) <= settings.lift_tolerance and raw["CD_induced"] < best["CD_induced"]:
                        best = {**raw, "target_CL": target}
                    return raw
                x0 = np.r_[settings.normalise(initial_design), (initial["alpha_deg"]-low)/(high-low)]
                solution = minimize(lambda x: raw_eval(x)["CD_induced"]*1e4, x0, method="SLSQP",
                    bounds=[(0, 1)]*3, constraints=[{"type": "eq", "fun": lambda x: (raw_eval(x)["CL"]-target)*10}],
                    options={"maxiter": 60, "ftol": 1e-8, "eps": 1e-4})
                diagnostics = {"success": bool(solution.success), "message": str(solution.message),
                               "warm_started": state.previous_design is not None, "nfev": int(solution.nfev)}
            elif method == "random_search":
                rng = np.random.default_rng(seed)
                while True:
                    evaluate_design(settings.design(rng.uniform(0, 1, 2)))
            elif method in ("uniform_ml", "targeted_ml"):
                if model is None:
                    raise ValueError("A frozen study model is required")
                solution = predicted_optimum(settings, model, target, seed)
                diagnostics = {"success": bool(solution.success), "message": str(solution.message),
                               "nfev": int(solution.nfev), "predicted_CD_induced": float(solution.fun/1e4)}
                if solution.fun >= 1e6:
                    raise ValueError("No valid surrogate proposal")
                evaluate_design(settings.design(solution.x))
            elif method != "baseline":
                raise ValueError(method)
        except BudgetExceeded:
            diagnostics["search_budget_exhausted"] = True
        search_calls = state.budget.calls-before
        state.budget.limit = before+config["online_call_cap"]
        fine_base = state.fine_evaluator.evaluate(settings.baseline, target)
        fine_best = state.fine_evaluator.evaluate(best["design"], target)
        base_change = abs(fine_base["CD_induced"]/baseline["CD_induced"] - 1)
        candidate_change = abs(fine_best["CD_induced"]/best["CD_induced"] - 1)
        stable = max(base_change, candidate_change) <= config["online_relative_drag_tolerance"]
        checked = {"baseline": fine_base, "candidate": fine_best, "mesh": config["online_check_mesh"],
                   "mesh_stable": stable, "baseline_relative_change": base_change,
                   "candidate_relative_change": candidate_change,
                   "drag_reduction_relative": 1-fine_best["CD_induced"]/fine_base["CD_induced"]}
        status = "verified" if stable else "mesh_gate_failed"
        if stable:
            state.previous_design = best["design"]
    except Exception as exc:
        status = "failed"
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        search_calls = state.budget.calls-before
    attempts = state.coarse.history[ca:]+state.fine.history[fa:]
    result = {"method": method, "target_CL": target, "seed": seed, "status": status,
              "baseline": baseline, "best": best, "verification": checked, "diagnostics": diagnostics,
              "solver_calls": state.budget.calls-before, "search_solver_calls": search_calls,
              "failed_solver_attempts": sum(a["status"] == "failure" for a in attempts),
              "search_attempts": state.coarse.history[ca:], "verification_attempts": state.fine.history[fa:],
              "elapsed_seconds": time.perf_counter()-tick}
    if result["solver_calls"] != len(attempts):
        raise AssertionError("Attempt accounting mismatch")
    return result


def benchmark(folder, config, settings, frozen, factory=ReusableVLM):
    models, training, loading_seconds = {}, {}, {}
    for method in ("uniform", "targeted"):
        tick = time.perf_counter()
        models[method+"_ml"], training[method+"_ml"] = load_model(folder, frozen, method)
        loading_seconds[method+"_ml"] = time.perf_counter()-tick
    states, records = {}, []
    current_seed = None
    try:
        for item in frozen["schedule"]:
            seed, index = item["replicate_seed"], item["request_index"]
            if seed != current_seed:
                for state in states.values():
                    state.close()
                states, current_seed = {}, seed
            for method in item["methods"]:
                tick = time.perf_counter()
                path = folder / "searches" / f"{seed}-{index:03d}-{method}.json"
                if method not in states:
                    states[method] = MethodState(settings, config, factory)
                state = states[method]
                if path.exists():
                    result = read(path)
                    if result["provenance_sha256"] != frozen["provenance_sha256"]:
                        raise ValueError("Search provenance mismatch")
                    state.restore(result)
                    state.resume_seconds += time.perf_counter()-tick
                else:
                    result = online_search(state, method, frozen["requests"][index], seed+1009*index, models.get(method))
                    result.update(replicate_seed=seed, request_index=index,
                                  provenance_sha256=frozen["provenance_sha256"],
                                  model_gate_passed=training.get(method, {}).get("validation_gate_passed", True))
                    result["resume_overhead_seconds"] = state.resume_seconds
                    result["elapsed_seconds"] = time.perf_counter()-tick+state.resume_seconds
                    state.resume_seconds = 0.0
                    atomic_json(path, result)
                    print("Search", seed, index+1, method, result["status"], result["solver_calls"],
                          f'{result["elapsed_seconds"]:.2f}s', flush=True)
                records.append(result)
        atomic_json(folder / "benchmark.json", {"records": records, "complete": True,
                    "model_loading_seconds": loading_seconds,
                    "order": "Frozen per-request random permutation, serial, one numerical thread",
                    "quality_tolerance_relative": config["quality_tolerance_relative"],
                    "long_workload_replicates": 1})
    finally:
        for state in states.values():
            state.close()
    return records


def assess_gain(config, rows):
    """Paired-grid gain changes are evidence, not rigorous error bounds."""
    gains = [1-r["candidate"]["CD_induced"]/r["baseline"]["CD_induced"] for r in rows]
    bchange = abs(rows[-1]["baseline"]["CD_induced"]/rows[-2]["baseline"]["CD_induced"] - 1)
    cchange = abs(rows[-1]["candidate"]["CD_induced"]/rows[-2]["candidate"]["CD_induced"] - 1)
    paired_change = abs(gains[-1]-gains[-2])
    stable = max(bchange, cchange) <= config["audit_relative_drag_tolerance"]
    return {"gains_relative": gains, "last_paired_gain_change": paired_change,
            "last_baseline_relative_change": bchange, "last_candidate_relative_change": cchange,
            "tight_mesh_gate_passed": stable,
            "gain_resolved_by_screen": bool(stable and min(gains) > 0 and
                gains[-1] > paired_change+config["gain_sensitivity_margin_relative"])}


def audit(folder, config, settings, frozen, factory=ReusableVLM):
    path = folder / "fine-audit.json"
    if path.exists():
        return read(path)
    tick, budget = time.perf_counter(), Budget(100000)
    solvers, evaluators, rows = [], [], []
    seed = config["replicate_seeds"][0]
    try:
        for mesh in config["audit_meshes"]:
            solver = factory(settings, mesh, budget)
            solvers.append(solver)
            evaluators.append(LiftEvaluator(settings, solver))
        for index in frozen["audit_request_indices"]:
            target = frozen["requests"][index]
            for method in METHODS:
                source = read(folder / "searches" / f"{seed}-{index:03d}-{method}.json")
                attempts_before = [len(s.history) for s in solvers]
                start = time.perf_counter()
                values, failures = [], []
                if source.get("best") and source.get("verification"):
                    values = [{"mesh": config["base_mesh"], "baseline": source["baseline"], "candidate": source["best"]},
                              {"mesh": config["online_check_mesh"], **{k: source["verification"][k] for k in ("baseline", "candidate")}}]
                    for evaluator, solver in zip(evaluators, solvers):
                        try:
                            baseline = evaluator.evaluate(settings.baseline, target)
                            candidate = evaluator.evaluate(source["best"]["design"], target)
                            values.append({"mesh": list(solver.mesh), "baseline": baseline, "candidate": candidate})
                        except Exception as exc:
                            failures.append(f"{type(exc).__name__}: {exc}")
                else:
                    failures.append("Online candidate unavailable")
                attempts = [a for s, n in zip(solvers, attempts_before) for a in s.history[n:]]
                result = {"request_index": index, "method": method, "target_CL": target, "rows": values,
                          "failures": failures, "attempts": attempts, "solver_calls": len(attempts),
                          "elapsed_seconds": time.perf_counter()-start,
                          "assessment": assess_gain(config, values) if len(values) == 4 and not failures else None}
                rows.append(result)
                atomic_json(folder / "fine-audit-progress.json", {"rows": rows, "solver_calls": budget.calls})
                print("Fine audit", index, method, "gate", (result["assessment"] or {}).get("tight_mesh_gate_passed"), flush=True)
    finally:
        for solver in solvers:
            solver.close()
    result = {"rows": rows, "solver_calls": budget.calls, "elapsed_seconds": time.perf_counter()-tick,
              "classification": "Three frozen requests, first replicate, all methods; shared baseline caches. Supplemental costs."}
    atomic_json(path, result)
    return result


def workload_rows(folder, config, records):
    screen = read(folder / "mesh-screen.json")
    training = {m+"_ml": read(folder / "training" / m / "model-selection.json") for m in ("uniform", "targeted")}
    loading = read(folder / "benchmark.json").get("model_loading_seconds", {})
    summaries = []
    for seed in config["replicate_seeds"]:
        for n in config["workload_sizes"]:
            if seed != config["replicate_seeds"][0] and n > config["core_requests"]:
                continue
            methods = METHODS if n <= config["core_requests"] else LONG_METHODS
            for method in methods:
                selected = [r for r in records if r["replicate_seed"] == seed and r["request_index"] < n and r["method"] == method]
                if len(selected) != n:
                    continue
                peers = {r["request_index"]: r for r in records if r["replicate_seed"] == seed and r["method"] == "direct"}
                ratios, valid = [], True
                for record in selected:
                    peer = peers[record["request_index"]]
                    if record["status"] != "verified" or peer["status"] != "verified":
                        valid = False
                        continue
                    ratios.append(record["verification"]["candidate"]["CD_induced"] / peer["verification"]["candidate"]["CD_induced"])
                upfront = training.get(method, {})
                calls = sum(r["solver_calls"] for r in selected)
                upfront_calls = upfront.get("solver_calls", 0)
                seconds = sum(r["elapsed_seconds"] for r in selected)
                upfront_seconds = upfront.get("generation_seconds", 0)+upfront.get("selection_seconds", 0)+loading.get(method, 0)
                comparable = (valid and len(ratios) == n and max(ratios) <= 1+config["quality_tolerance_relative"]
                              and upfront.get("validation_gate_passed", True))
                summaries.append({"seed": seed, "method": method, "requests": n,
                    "verified": sum(r["status"] == "verified" for r in selected),
                    "online_calls": calls, "upfront_calls": upfront_calls, "mesh_setup_calls": screen["solver_calls"],
                    "all_in_calls": screen["solver_calls"]+upfront_calls+calls,
                    "online_seconds": seconds, "upfront_seconds": upfront_seconds,
                    "all_in_seconds": screen["elapsed_seconds"]+upfront_seconds+seconds,
                    "full_call_cap": n*config["online_call_cap"],
                    "within_full_cap": upfront_calls+calls <= n*config["online_call_cap"],
                    "quality_passed": bool(comparable), "max_drag_ratio_to_direct": max(ratios) if ratios else None,
                    "failed_solver_attempts": sum(r["failed_solver_attempts"] for r in selected)+upfront.get("failed_solver_attempts", 0)})
    return summaries


def report(folder, config, frozen):
    # Report generation can be rerun without modifying frozen solver/model outputs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records = read(folder / "benchmark.json")["records"]
    summaries = workload_rows(folder, config, records)
    screen, checks = read(folder / "mesh-screen.json"), read(folder / "fine-audit.json")
    core = [r for r in records if r["request_index"] < config["core_requests"]]
    by_method = {}
    for method in METHODS:
        items = [r for r in summaries if r["method"] == method and r["requests"] == config["core_requests"]]
        by_method[method] = {"mean_calls": float(np.mean([r["all_in_calls"] for r in items])),
                             "mean_seconds": float(np.mean([r["all_in_seconds"] for r in items])),
                             "quality_replicates": sum(r["quality_passed"] for r in items),
                             "budget_replicates": sum(r["within_full_cap"] for r in items)}
    audit_pass = all(r["assessment"] and r["assessment"]["tight_mesh_gate_passed"] for r in checks["rows"])
    audited_direct = {r["request_index"]: r for r in checks["rows"] if r["method"] == "direct" and len(r["rows"]) == 4}
    audit_quality = {}
    for method in METHODS:
        audited = [r for r in checks["rows"] if r["method"] == method]
        audit_quality[method] = all(len(r["rows"]) == 4 and r["request_index"] in audited_direct and
            r["rows"][-1]["candidate"]["CD_induced"] / audited_direct[r["request_index"]]["rows"][-1]["candidate"]["CD_induced"]
            <= 1+config["quality_tolerance_relative"] for r in audited)
    break_even = {}
    for method in ("uniform_ml", "targeted_ml"):
        break_even[method] = {}
        for metric in ("calls", "seconds"):
            eligible = []
            for n in config["workload_sizes"]:
                ml = [r for r in summaries if r["requests"] == n and r["method"] == method]
                direct = {r["seed"]: r for r in summaries if r["requests"] == n and r["method"] == "direct"}
                if (screen["passed"] and audit_pass and audit_quality[method] and ml and all(r["quality_passed"] and r["within_full_cap"]
                      and r[f"all_in_{metric}"] < direct[r["seed"]][f"all_in_{metric}"] for r in ml)):
                    eligible.append(n)
            # Report measured sizes individually; do not assume monotonic savings.
            break_even[method][metric] = {"first_measured_size": min(eligible) if eligible else None,
                                          "qualifying_measured_sizes": eligible}
    accounting_errors = []
    for r in records:
        actual = len(r["search_attempts"])+len(r["verification_attempts"])
        if actual != r["solver_calls"] or actual > config["online_call_cap"]:
            accounting_errors.append([r["replicate_seed"], r["request_index"], r["method"]])
        if r.get("verification"):
            for name in ("baseline", "candidate"):
                if abs(r["verification"][name]["CL"]-r["target_CL"]) > settings_for(config).lift_tolerance:
                    accounting_errors.append([r["replicate_seed"], r["request_index"], name, "lift residual"])
    result = {"summaries": summaries, "core": by_method, "measured_break_even": break_even,
              "mesh_screen_passed": screen["passed"], "all_audits_passed": audit_pass,
              "audit_quality_by_method": audit_quality,
              "accounting_errors": accounting_errors, "records": len(records),
              "physical_calls": screen["solver_calls"]+checks["solver_calls"]+sum(r["solver_calls"] for r in records)+
                sum(read(folder / "training" / m / "model-selection.json")["solver_calls"] for m in ("uniform", "targeted")),
              "supplemental_audit_calls": checks["solver_calls"], "supplemental_audit_seconds": checks["elapsed_seconds"]}
    changed = [p for p, expected in frozen["preserved_artifacts"].items()
               if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest() != expected]
    result["changed_preserved_artifacts"] = changed
    if changed:
        raise AssertionError(f"Preserved artifacts changed: {changed}")
    atomic_json(folder / "assessment.json", result)
    assets = ROOT / "docs" / "assets"
    assets.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    colors = {"direct": "#455a64", "uniform_ml": "#007c91", "targeted_ml": "#c05a00"}
    for method in LONG_METHODS:
        rows = sorted([r for r in summaries if r["seed"] == config["replicate_seeds"][0] and r["method"] == method], key=lambda r:r["requests"])
        for ax, metric, ylabel in zip(axes, ("calls", "seconds"), ("Total attempted solver evaluations", "Total elapsed time (seconds)")):
            ax.plot([r["requests"] for r in rows], [r[f"all_in_{metric}"] for r in rows], "o-", label=method.replace("_", " "), color=colors[method])
            ax.set(xlabel="Actual requests completed", ylabel=ylabel)
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Measured workload prefixes — first replicate; training and mesh setup included")
    image = assets / "focused-wing-followup-workloads.png"
    fig.savefig(image, dpi=180)
    plt.close(fig)
    lines = ["# Strong-baseline wing follow-up — 12 October 2026", "",
             "Question: when does a reusable ML surrogate reduce full computational cost while matching an efficient direct optimiser's numerically verified design quality?", "",
             "This is a new experiment; the original study and application models are preserved. No physical aircraft-performance claim is made.", "",
             "## What changed", "",
             "Direct SLSQP optimises angle of attack explicitly under a lift equality constraint and warm-starts within its own request sequence. An unchanged-wing competitor is included. Method order is randomised before solving, and private solver caches persist within each sequence. Every candidate and baseline is re-trimmed on a joint 32×20 mesh.", "",
             "Uniform and targeted models each receive a 520-attempt cap and 50-geometry allocation. Targeted sampling uses training-only bootstrap disagreement weighted around predicted optima. Validation selects the final polynomial degree; both models are frozen before final-test scoring.", "",
             "## Numerical gates", "",
             f"Joint mesh screen passed the predeclared 0.5% final-refinement gate: **{screen['passed']}**. Maximum 40×24→48×32 drag change: **{100*max(r['last_joint_relative_change'] or 0 for r in screen['rows']):.3f}%**.", "",
             f"Higher-resolution candidate audit: **{sum(bool(r['assessment'] and r['assessment']['tight_mesh_gate_passed']) for r in checks['rows'])}/{len(checks['rows'])}** pass the tight gate; **{sum(bool(r['assessment'] and r['assessment']['gain_resolved_by_screen']) for r in checks['rows'])}** gains resolve under the declared paired-mesh criterion. These are three frozen requests, first replicate only; they do not certify every workload request.", "",
             "## Five-seed ten-request comparison", "",
             "Full cost includes each model's entire training/validation/test label generation and selection, plus the common mesh screen. Quality means all requests within 0.2% of verified direct drag. Budget means training+online ≤1,200 actual attempted evaluations.", "",
             "| Method | Mean full calls | Mean full time (s) | Quality-passing seeds | Within-budget seeds |", "|---|---:|---:|---:|---:|"]
    for method, r in by_method.items():
        lines.append(f"| {method} | {r['mean_calls']:.1f} | {r['mean_seconds']:.2f} | {r['quality_replicates']}/5 | {r['budget_replicates']}/5 |")
    lines += ["", f"Original-wing quality passes: **{by_method['baseline']['quality_replicates']}/5 complete ten-request sequences**. Direct optimiser success: **{sum(bool(r['diagnostics'].get('success')) for r in core if r['method']=='direct')}/50**; search-cap exhaustion: **{sum(bool(r['diagnostics'].get('search_budget_exhausted')) for r in core if r['method']=='direct')}**. No failed outcome is omitted."]
    lines += ["", "## Training accuracy and cost", "", "| Sampling | Actual label calls | Upfront time (s) | Held-out drag RMSE | Validation gate |", "|---|---:|---:|---:|---|"]
    for method in ("uniform", "targeted"):
        tr = read(folder / "training" / method / "model-selection.json")
        te = read(folder / "training" / method / "final-test.json")
        lines.append(f"| {method} | {tr['solver_calls']} / {config['training_call_cap']} cap | {tr['generation_seconds']+tr['selection_seconds']:.2f} | {100*te['metrics']['drag_relative_rmse']:.4f}% | {tr['validation_gate_passed']} |")
    lines += ["", "Targeted sampling is useful only if its additional acquisition work improves verified outcomes or reduces full cost. A lower prediction error alone is insufficient.", "",
              "## Actual workload sizes", "",
              "Five replicates cover 1, 5 and 10 requests; 25, 50 and 100 have one replicate. Prefixes use actual distinct continuous lift requests. No uncertainty interval is inferred for the larger workloads. No baseline/random-search data are fabricated beyond ten requests.", "",
              "| Requests | Direct full calls / time | Uniform ML full calls / time | Targeted ML full calls / time | ML quality / budget |", "|---:|---:|---:|---:|---|"]
    for n in config["workload_sizes"]:
        rows = {r["method"]: r for r in summaries if r["seed"] == config["replicate_seeds"][0] and r["requests"] == n}
        cells = [f"{rows[m]['all_in_calls']} / {rows[m]['all_in_seconds']:.1f}s" for m in LONG_METHODS]
        gates = "; ".join(f"{m}: {rows[m]['quality_passed']} / {rows[m]['within_full_cap']}" for m in ("uniform_ml", "targeted_ml"))
        lines.append(f"| {n} | {' | '.join(cells)} | {gates} |")
    lines += ["", "![Measured workload costs](assets/focused-wing-followup-workloads.png)", "", "## Measured break-even", ""]
    for method, item in break_even.items():
        lines.append(f"- {method}: first eligible measured call-saving size **{item['calls']['first_measured_size']}**; time-saving size **{item['seconds']['first_measured_size']}**. Qualifying sizes: calls {item['calls']['qualifying_measured_sizes']}, time {item['seconds']['qualifying_measured_sizes']}.")
    lines += ["", "None means no tested workload passed all quality, budget and numerical gates with lower full cost. These are observed tested sizes, not interpolated thresholds. Larger sizes have only one timing replicate. Mesh-gate failures suppress an advantage claim even if a cost curve looks favourable.", "",
              "## Higher-resolution paired gains", "",
              "| Required CL | Method | Finest drag reduction | Last paired-gain change | Tight mesh gate | Gain resolved by screen |", "|---:|---|---:|---:|---|---|"]
    for r in checks["rows"]:
        a = r["assessment"]
        if a:
            lines.append(f"| {r['target_CL']:.5f} | {r['method']} | {100*a['gains_relative'][-1]:.4f}% | {100*a['last_paired_gain_change']:.4f} percentage points | {a['tight_mesh_gate_passed']} | {a['gain_resolved_by_screen']} |")
        else:
            lines.append(f"| {r['target_CL']:.5f} | {r['method']} | unavailable | unavailable | False | False |")
    lines += ["", f"All three finest-mesh quality comparisons pass for uniform ML: **{audit_quality['uniform_ml']}**; targeted ML: **{audit_quality['targeted_ml']}**. These subset gates also constrain any reported break-even.", "",
              "## Audit cost and integrity", "",
              f"Post-timing high-resolution audits used **{checks['solver_calls']} additional calls / {checks['elapsed_seconds']:.2f}s**, reported separately. Conservatively adding this entire audit to every method's workload increases each displayed total by those amounts and does not change the ordering; this is full-campaign accounting, not per-request measured timing.", "",
              f"Completed **{len(records)}** search records; **{sum(r['status']=='verified' for r in records)}** passed online verification. Attempt/cap/lift accounting errors: **{len(accounting_errors)}**. Total physical attempted solver evaluations in this follow-up: **{result['physical_calls']}**.", "",
              f"Failed timed solver attempts: **{sum(r['failed_solver_attempts'] for r in records)}**. Preservation hash mismatches: **{len(changed)}** across {len(frozen['preserved_artifacts'])} original documents/models/results.", "",
              "Shared audit baselines save physical evaluations; the supplemental total is not a fair per-method timing comparison. Methods never share caches during the timed benchmark. Resumed-cache loading/setup is charged to subsequent work; interrupted timings should be treated as a separate execution condition.", "",
              "## Limits and interpretation", "",
              "This remains a two-variable induced-drag VLM study. Numerical consistency does not demonstrate CFD/wind-tunnel agreement, profile-drag savings, stall resistance, structural feasibility or whole-aircraft benefit. Finite-difference SLSQP may still be weaker than an analytic-gradient direct solver. Training-seed robustness of adaptive sampling and five-seed large-workload repetitions remain future work.", "",
              "A starting wing that already passes the tighter quality threshold reduces the practical reason to optimise. If direct optimisation wins after its reformulation, report that result instead of adding complexity merely to force an ML win.", "",
              "Protocol and reproduction: [follow-up protocol](../research/focused_wing/followup/protocol.md), [research guide](../research/focused_wing/README.md). Raw records: `results/focused-wing-followup/`, including frozen manifest, all attempts, final models, workload assessment and fine audit."]
    path = ROOT / "docs" / "focused-wing-followup-results.md"
    path.write_text("\n".join(lines)+"\n")
    atomic_json(folder / "completion.json", {"report": str(path), "accounting_errors": accounting_errors,
                                            "provenance_sha256": frozen["provenance_sha256"]})
    print("Report", path, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "mesh", "train", "benchmark", "audit", "report", "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "focused-wing-followup")
    parser.add_argument("--config", type=Path, default=HERE / "protocol.json")
    args = parser.parse_args()
    config = read(args.config)
    with locked(args.output), threadpool_limits(limits=1):
        settings, frozen = freeze(args.output, config)
        if args.stage in ("mesh", "all"):
            mesh_screen(args.output, config, settings)
        if args.stage in ("train", "all"):
            for method in ("uniform", "targeted"):
                labels(args.output, config, settings, frozen, method)
            final_tests(args.output, settings, frozen)
        if args.stage in ("benchmark", "all"):
            benchmark(args.output, config, settings, frozen)
        if args.stage in ("audit", "all"):
            audit(args.output, config, settings, frozen)
        if args.stage in ("report", "all"):
            report(args.output, config, frozen)


if __name__ == "__main__":
    main()
