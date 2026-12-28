"""Resolution-checked, derivative-based, fully repeated wing research campaign."""
import argparse
from contextlib import contextmanager
import fcntl
import gc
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
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplconfig"))
os.environ.setdefault("OPENMDAO_REPORTS", "0")

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.study.protocol import Settings, atomic_json, digest, provenance
from airfoil_ml.wing.study.solver import Budget
from research.focused_wing.followup.run import labels, final_tests, load_model
from .engine import State, search
from .journal import Journal, durable_json
from .matching import LiftMatcher
from .resolution import choose_resolution, require_finished_journals
from .solver import GradientVLM

HERE = Path(__file__).resolve().parent
DEFAULT_FOLDER = ROOT/"results/focused-wing-resolved-serial"


def read(path):
    return json.loads(Path(path).read_text())


@contextmanager
def writer_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".writer.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A campaign writer is already active") from exc
        handle.seek(0)
        handle.truncate()
        json.dump({"pid":os.getpid(), "started_unix_seconds":time.time()}, handle)
        handle.flush()
        os.fsync(handle.fileno())
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def freeze(folder, config):
    old = ROOT/"results/focused-wing-followup/manifest.json"
    prior = folder/"prior-campaign-accounting.json"
    if not prior.exists():
        raise ValueError("Freeze the prior campaign accounting before starting the complete replay")
    from .reporting import validate_prior_inventory
    validate_prior_inventory(folder)
    files = set(HERE.glob("*.py")) | set((ROOT/"src/airfoil_ml/wing/study").glob("*.py"))
    files.update(HERE/name for name in ("protocol.json", "protocol.md"))
    files.update(ROOT/path for path in (
        "research/focused_wing/followup/run.py", "research/focused_wing/repair_resolved_serial_timing.py",
        "tests/test_wing_resolved_serial.py",
        "src/airfoil_ml/__init__.py", "src/airfoil_ml/geometry.py", "src/airfoil_ml/model.py", "src/airfoil_ml/dataset.py",
        "src/airfoil_ml/xfoil.py", "src/airfoil_ml/wing/__init__.py",
        "src/airfoil_ml/wing/geometry.py", "src/airfoil_ml/wing/analysis.py"))
    proof = {"config":config, "code":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
             "physics":provenance(Settings()), "request_source_sha256":hashlib.sha256(old.read_bytes()).hexdigest(),
             "prior_campaign_accounting_sha256":hashlib.sha256(prior.read_bytes()).hexdigest(),
             "runtime":{"python":platform.python_version(), **{p:version(p) for p in
                 ("numpy", "scipy", "scikit-learn", "openmdao", "openaerostruct", "joblib", "threadpoolctl", "matplotlib")}}}
    proof = json.loads(json.dumps(proof))
    path = folder/"manifest.json"
    previous = None
    if path.exists():
        previous = read(path)
        if previous["provenance_sha256"] != digest(proof):
            raise ValueError("Frozen campaign source changed; preserve it and use a new output folder")
    requests = read(old)["requests"]
    if len(requests) != 100:
        raise ValueError("Expected the prior 100 frozen requests")
    methods = ["baseline", "direct_adjoint", "direct_fd"]
    for seed in config["training_seeds"]:
        methods += [f"uniform-{seed}", f"targeted-{seed}"]
    schedule = []
    for seed in config["optimiser_seeds"]:
        rng = np.random.default_rng(config["order_seed"]+seed)
        for index in range(100):
            schedule.append({"seed":seed, "index":index, "methods":rng.permutation(methods).tolist()})
    preserved = ["docs/research-plan.docx", "docs/engineer-use-cases.docx", "docs/technical-code-guide.docx",
        "docs/focused-wing-experiment-results.md", "docs/focused-wing-followup-results.md",
        "results/model.joblib", "results/wing-model/model.joblib", "results/focused-wing-study/model.joblib",
        "results/focused-wing-followup/benchmark.json", "results/focused-wing-followup/manifest.json"]
    for namespace, result_name in (("resolved", "focused-wing-resolved"), ("resolved_lean", "focused-wing-resolved-lean")):
        original = ROOT/"research/focused_wing"/namespace
        preserved += [str(p.relative_to(ROOT)) for p in sorted(original.glob("*.py"))]
        preserved += [f"research/focused_wing/{namespace}/protocol.json", f"research/focused_wing/{namespace}/protocol.md",
                      f"tests/test_wing_{namespace}.py"]
        helper = ROOT/"research/focused_wing"/f"repair_{namespace}_timing.py"
        if helper.exists():
            preserved.append(str(helper.relative_to(ROOT)))
        for pattern in ("manifest.json", "resolution.json", "resolution-provenance.json", "prior-campaign-accounting.json",
                        "progress.json", "interruption.json", "resolution-cases/*.json", "datasets/*/manifest.json",
                        "datasets/*/training/*/model.joblib", "datasets/*/training/*/model-selection.json",
                        "datasets/*/training/*/final-test.json"):
            preserved += [str(p.relative_to(ROOT)) for p in sorted((ROOT/"results"/result_name).glob(pattern))]
    frozen = {"provenance":proof, "provenance_sha256":digest(proof), "requests":requests,
              "methods":methods, "schedule":schedule, "physical_validation":False,
              "preserved_artifacts":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in preserved}}
    if previous is not None:
        if previous != frozen:
            raise ValueError("Frozen requests, method schedule or preserved original artifacts changed")
        return previous
    durable_json(path, frozen)
    return frozen


def dataset(folder, config, frozen, seed):
    output = folder/"datasets"/str(seed)
    path = output/"manifest.json"
    unit = qmc.LatinHypercube(2, seed=seed).random(50)
    unit = unit[np.random.default_rng(seed+1).permutation(50)]
    settings = Settings()
    groups = [{"id":f"wing-{i:04d}", "design":list(settings.design(x)),
               "split":"initial" if i<20 else "additional" if i<35 else "validation" if i<42 else "test"}
              for i,x in enumerate(unit)]
    proof = {"campaign":frozen["provenance_sha256"], "training_seed":seed}
    result = {"geometries":groups, "provenance_sha256":digest(proof), "provenance":proof,
              "acquisition_pool":qmc.LatinHypercube(2, seed=seed+3).random(config["adaptive_pool_size"]).tolist()}
    if path.exists():
        if read(path) != result:
            raise ValueError("Frozen dataset geometry, split, acquisition pool or campaign provenance changed")
        return output, result
    durable_json(path, result)
    return output, result


def train_all(folder, config, frozen):
    require_finished_journals(folder)
    settings = Settings()
    class TrainingVLM(GradientVLM):
        def close(self):
            try:
                super().close()
            finally:
                # labels() calls close before recording generation time.
                gc.collect()
    dataset_manifests = {}
    for seed in config["training_seeds"]:
        output, data = dataset(folder, config, frozen, seed)
        dataset_manifests[seed] = (output, data)
        legacy = {**config, "sampling_seed":seed, "training_call_cap":config["training_cap"]}
        for method in ("uniform", "targeted"):
            progress(folder, "training", sampling_seed=seed, method=method)
            journal = Journal(folder/"journals"/f"training-{seed}-{method}",
                              {"phase":"training", "sampling_seed":seed, "method":method})
            def factory(s, mesh, budget):
                budget.calls = journal.counts.get("forward", 0)
                return TrainingVLM(s, mesh, budget, journal, derivative_limit=0)
            report = labels(output, legacy, settings, data, method, factory)
            target = output/"training"/method/"model-selection.json"
            report["solver_calls"] = journal.counts.get("forward", 0)
            report["journal_unfinished_attempts"] = len(journal.unfinished())
            report["timing_valid"] = not journal.unfinished()
            report["validation_gate_passed"] &= report["solver_calls"] <= config["training_cap"]
            durable_json(target, report)
            gc.collect()
    # No final-test score is published until all six selections are immutable.
    freeze_models(folder, config, frozen)
    for output, data in dataset_manifests.values():
        final_tests(output, settings, data)
    return dataset_manifests


def freeze_models(folder, config, frozen, *, require_existing=False):
    """Fix all six model and selection hashes before any holdout scoring."""
    selections = {}
    for seed in config["training_seeds"]:
        for method in ("uniform", "targeted"):
            directory = folder/"datasets"/str(seed)/"training"/method
            selections[f"{method}-{seed}"] = {
                name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                for name in ("model.joblib", "model-selection.json")}
    result = {"provenance_sha256":frozen["provenance_sha256"], "selections":selections,
              "selection_rule":"Validation only; all six models frozen before final holdout scoring"}
    path = folder/"model-selection-freeze.json"
    if path.exists():
        if read(path) != result:
            raise ValueError("A model or selection changed after the all-model holdout freeze")
    elif require_existing:
        raise ValueError("Freeze all six models before benchmarking")
    else:
        durable_json(path, result)
    return result


def progress(folder, phase, **values):
    durable_json(folder/"progress.json", {"phase":phase, "updated_unix_seconds":time.time(), **values})


def models_for(folder, config, frozen):
    freeze_models(folder, config, frozen, require_existing=True)
    models, reports, load_times = {}, {}, {}
    for seed in config["training_seeds"]:
        output, data = dataset(folder, config, frozen, seed)
        for method in ("uniform", "targeted"):
            name = f"{method}-{seed}"
            tick = time.perf_counter()
            models[name], reports[name] = load_model(output, data, method)
            load_times[name] = time.perf_counter()-tick
    return models, reports, load_times


def benchmark(folder, config, frozen, resolution):
    require_finished_journals(folder)
    if not resolution["passed"]:
        raise ValueError("No reference mesh passed; do not manufacture a benchmark claim")
    models, training, loading = models_for(folder, config, frozen)
    states, rows, current = {}, [], None
    settings = Settings()
    try:
        for item in frozen["schedule"]:
            seed, index = item["seed"], item["index"]
            if current != seed:
                for state in states.values():
                    state.close()
                states, current = {}, seed
                gc.collect()
            for method in item["methods"]:
                tick = time.perf_counter()
                if method not in states:
                    states[method] = State(settings, config, resolution["selected_pair"][0],
                        folder/"journals"/f"benchmark-{seed}-{method}", method, seed)
                state = states[method]
                path = folder/"searches"/f"{seed}-{index:03d}-{method}.json"
                if path.exists():
                    row = read(path)
                    if row["provenance_sha256"] != frozen["provenance_sha256"]:
                        raise ValueError("Search provenance mismatch")
                    state.restore(row)
                    state.restore_seconds += time.perf_counter()-tick
                else:
                    if state.journal.unfinished():
                        raise ValueError("Unfinished physical attempts: archive/re-run this timing block; do not reuse its time")
                    row = search(state, frozen["requests"][index], index, models.get(method))
                    row["resume_overhead_seconds"] = state.restore_seconds
                    row["elapsed_seconds"] = time.perf_counter()-tick+state.restore_seconds
                    state.restore_seconds = 0.
                    row["provenance_sha256"] = frozen["provenance_sha256"]
                    row["model_validation_passed"] = training.get(method, {}).get("validation_gate_passed", True)
                    durable_json(path, row)
                    print("Benchmark", seed, index+1, method, row["status"], row["forward_calls"],
                          row["derivative_batches"], f'{row["elapsed_seconds"]:.2f}s', flush=True)
                rows.append(row)
            progress(folder, "benchmark", optimiser_seed=seed, completed_conditions=index+1,
                     completed_records=len(rows), total_records=len(frozen["schedule"])*len(frozen["methods"]))
        atomic_json(folder/"benchmark.json", {"records":rows, "model_loading_seconds":loading,
                    "complete":True, "config":config, "selected_reference_mesh":resolution["selected_pair"][0],
                    "note":"All five seeds run all 100 conditions; three independent training datasets, both direct implementations."})
        return rows
    finally:
        for state in states.values():
            state.close()
        gc.collect()


def audit_all(folder, config, frozen, resolution):
    require_finished_journals(folder)
    path = folder/"audit.json"
    if path.exists():
        return read(path)
    records = read(folder/"benchmark.json")["records"]
    seed = config["optimiser_seeds"][0]
    source = [r for r in records if r["replicate_seed"] == seed]
    journal = Journal(folder/"journals/audit", {"phase":"audit"})
    budget = Budget(1000000, journal.counts.get("forward",0))
    start = time.perf_counter()
    solver = GradientVLM(Settings(), resolution["selected_pair"][1], budget, journal, derivative_limit=0, lazy=True)
    match = LiftMatcher(Settings(), solver)
    rows = []
    try:
        for index in range(100):
            case_path = folder/"audit-cases"/f"{index:03d}.json"
            if case_path.exists():
                rows.append(read(case_path))
                continue
            selected = {r["method"]:r for r in source if r["request_index"] == index}
            journal.context = {"phase":"audit", "request_index":index, "seed":seed}
            values, failures = {}, []
            for method, r in selected.items():
                if r["status"] != "verified":
                    failures.append({"method":method, "error":"Reference-mesh verification failed"})
                    continue
                try:
                    values[method] = match.evaluate(r["verification"]["design"], frozen["requests"][index], r["verification"]["alpha_deg"])
                except Exception as exc:
                    failures.append({"method":method, "error":f"{type(exc).__name__}: {exc}"})
            quality, ratio_changes, absolute_changes = {}, {}, {}
            if not failures:
                coarse_ref = min(selected[m]["verification"]["CD_induced"] for m in ("direct_adjoint", "direct_fd"))
                fine_ref = min(values[m]["CD_induced"] for m in ("direct_adjoint", "direct_fd"))
                for method in frozen["methods"]:
                    c = selected[method]["verification"]["CD_induced"]
                    f = values[method]["CD_induced"]
                    ratio_changes[method] = abs(f/fine_ref-c/coarse_ref)
                    absolute_changes[method] = abs(f/c-1)
                    quality[method] = f/fine_ref <= 1+config["quality_tolerance"]
            row = {"index":index, "target_CL":frozen["requests"][index], "values":values, "failures":failures,
                   "finest_quality":quality, "ratio_changes":ratio_changes, "absolute_drag_changes":absolute_changes}
            durable_json(case_path, row)
            rows.append(row)
            progress(folder, "audit", completed_conditions=index+1, forward_attempts=journal.counts.get("forward",0))
            print("Audit", index+1, "/100", flush=True)
    finally:
        solver.close()
        gc.collect()
    result = {"rows":rows, "forward_calls":journal.counts.get("forward",0), "elapsed_seconds":time.perf_counter()-start,
              "unfinished_attempts":len(journal.unfinished()),
              "note":"All 100 conditions, all six models and both directs, first optimiser seed. Extra research cost, not hidden in timed online totals."}
    durable_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("resolution", "train", "benchmark", "audit", "report", "all"))
    parser.add_argument("--output", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    config = read(HERE/"protocol.json")
    with writer_lock(args.output), threadpool_limits(limits=1):
        frozen = freeze(args.output, config)
        try:
            if args.stage != "report":
                require_finished_journals(args.output)
            if args.stage in ("resolution", "all"):
                choose_resolution(args.output, config)
            resolution = read(args.output/"resolution.json")
            if not resolution["passed"]:
                from .reporting import write_report
                write_report(args.output, config, frozen)
                progress(args.output, "complete", outcome="resolution_gate_failed")
                durable_json(args.output/"completion.json", {"status":"complete_with_failed_resolution_gate",
                    "provenance_sha256":frozen["provenance_sha256"], "optimisation_claims_withheld":True})
                return
            if args.stage in ("train", "all"):
                train_all(args.output, config, frozen)
            if args.stage in ("benchmark", "all"):
                benchmark(args.output, config, frozen, resolution)
            if args.stage in ("audit", "all"):
                audit_all(args.output, config, frozen, resolution)
            if args.stage in ("report", "all"):
                from .reporting import write_report
                write_report(args.output, config, frozen)
            if args.stage == "all":
                progress(args.output, "complete")
                durable_json(args.output/"completion.json", {"status":"complete", "provenance_sha256":frozen["provenance_sha256"]})
        except BaseException as exc:
            durable_json(args.output/"interruption.json", {"error":f"{type(exc).__name__}: {exc}", "pid":os.getpid(),
                         "time":time.time(), "note":"Attempt starts are durable. Do not treat unfinished operations as aerodynamic labels or free computation."})
            raise


if __name__ == "__main__":
    main()
