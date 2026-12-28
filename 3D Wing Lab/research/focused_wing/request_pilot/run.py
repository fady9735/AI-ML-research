"""Freeze/run/report twelve genuinely new lift requests with existing models."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PARENT = ROOT / "results/focused-wing-resolved-serial"
DEFAULT = ROOT / "results/focused-wing-request-pilot"
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENMDAO_REPORTS", "0")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def assert_hashes(root, hashes):
    for path, expected in hashes.items():
        if sha(Path(root) / path) != expected:
            raise ValueError("Frozen artifact changed: " + path)


def fresh_requests(original, count=12, seed=104743, distance=1e-8):
    rng = random.Random(seed)
    values = []
    for index in range(count):
        for _ in range(10000):
            value = .4 + .2 * (index + rng.random()) / count
            if all(abs(value - old) > distance for old in [*original, *values]):
                values.append(value)
                break
        else:
            raise ValueError("Cannot create a disjoint lift request")
    rng.shuffle(values)
    return values


def ordered_schedule(requests, methods, seed):
    rng = random.Random(seed)
    schedule = []
    for index in range(len(requests)):
        order = list(methods)
        rng.shuffle(order)
        schedule.append({"seed": seed, "index": index, "methods": order})
    return schedule


def safe_output(folder):
    folder = Path(folder).resolve()
    if folder.parent != (ROOT / "results").resolve() or not folder.name.startswith("focused-wing-request-pilot"):
        raise ValueError("Pilot output must be a separate results/focused-wing-request-pilot* directory")
    return folder


@contextmanager
def writer_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def freeze(folder, config):
    from research.focused_wing.resolved_serial.journal import durable_json
    parent = read(PARENT / "manifest.json")
    completion = read(PARENT / "completion.json")
    verification = read(PARENT / "verification.json")
    if not all(completion.get(key) for key in ("timing_valid", "verification_passed", "timing_controller_complete")) or not verification["passed"]:
        raise ValueError("Parent campaign must have passed numerical and timing verification")
    if completion.get("status") != "complete" or completion.get("provenance_sha256") != parent["provenance_sha256"]:
        raise ValueError("Parent completion campaign identity changed")
    parent_hashes = {**parent["provenance"]["code"], **parent["preserved_artifacts"]}
    assert_hashes(ROOT, parent_hashes)
    seal_path = PARENT / "diagnostics/completed-core-result-freeze.json"
    seal = read(seal_path)
    assert_hashes(PARENT, seal["files"])
    paths = [seal_path] + [PARENT / name for name in seal["files"]]
    paths += [PARENT / name for name in ("manifest.json", "completion.json", "verification.json", "workload-summary.json",
                                       "model-selection-freeze.json", "resolution.json", "prior-campaign-accounting.json")]
    model_freeze = read(PARENT / "model-selection-freeze.json")
    if model_freeze["provenance_sha256"] != parent["provenance_sha256"]:
        raise ValueError("Parent model freeze campaign changed")
    for method, hashes in model_freeze["selections"].items():
        family, seed = method.split("-")
        directory = PARENT / "datasets" / seed / "training" / family
        assert_hashes(directory, hashes)
        paths.extend(directory / name for name in hashes)
        dataset_path = PARENT / "datasets" / seed / "manifest.json"
        if read(dataset_path)["provenance"]["campaign"] != parent["provenance_sha256"]:
            raise ValueError("Parent model dataset campaign changed")
        paths.append(dataset_path)
    paths.extend(HERE.glob("*.py"))
    paths.extend(HERE / name for name in ("protocol.json", "protocol.md"))
    paths.append(ROOT / "tests/test_wing_request_pilot.py")
    all_hashes = {**parent_hashes, **{str(path.relative_to(ROOT)): sha(path) for path in paths}}
    assert_hashes(ROOT, all_hashes)
    resolution = read(PARENT / "resolution.json")
    if resolution["selected_pair"] != [config["reference_mesh"], config["audit_mesh"]] or not resolution["passed"]:
        raise ValueError("Parent mesh selection differs from pilot protocol")
    # Training uses these three frozen lift levels; requests are also disjoint
    # from those conditions, even though the continuous parent list differs.
    training_levels = parent["provenance"]["physics"]["settings"]["lift_levels"]
    requests = fresh_requests(parent["requests"] + training_levels, config["request_count"], config["request_seed"], config["minimum_parent_distance"])
    methods = parent["methods"]
    proof = {"config": config, "parent_provenance_sha256": parent["provenance_sha256"],
             "artifact_hashes": all_hashes, "requests": requests,
             "schedule": ordered_schedule(requests, methods, config["optimiser_seed"]), "methods": methods,
             "parent_requests": parent["requests"], "training_lift_levels": training_levels, "physics": parent["provenance"]["physics"],
             "runtime": {"python": platform.python_version(), **{name: version(name) for name in
                         ("numpy", "scipy", "scikit-learn", "openmdao", "openaerostruct", "joblib", "threadpoolctl")}},
             "scope": "One fresh optimiser seed and twelve new requests; existing models, no new training; not a 100-request break-even study."}
    frozen = {**proof, "provenance_sha256": digest(proof)}
    path = folder / "manifest.json"
    if path.exists():
        if read(path) != frozen:
            raise ValueError("Frozen pilot source, models, environment or requests changed")
    else:
        durable_json(path, frozen)
    return frozen


class GlobalBudget:
    """Effective limit prevents an extra journal start when the global cap is hit."""
    def __init__(self, global_counter, global_cap, limit, calls=0):
        self.global_counter, self.global_cap, self.calls = global_counter, global_cap, calls
        self.limit = limit

    @property
    def limit(self):
        return min(self.local_limit, self.calls + max(0, self.global_cap - self.global_counter["calls"]))

    @limit.setter
    def limit(self, value):
        self.local_limit = value

    def attempt(self):
        from airfoil_ml.wing.study.solver import BudgetExceeded
        if self.calls >= self.limit:
            raise BudgetExceeded("Pilot local/global forward budget exhausted")
        self.calls += 1
        self.global_counter["calls"] += 1


def load_models(frozen, parent=PARENT):
    from research.focused_wing.followup.run import load_model
    models, training, loading = {}, {}, {}
    for method in frozen["methods"]:
        if method in ("baseline", "direct_adjoint", "direct_fd"):
            continue
        family, seed = method.split("-")
        dataset = Path(parent) / "datasets" / seed
        directory = dataset / "training" / family
        dataset_manifest = read(dataset / "manifest.json")
        if dataset_manifest["provenance"]["campaign"] != frozen["parent_provenance_sha256"]:
            raise ValueError("Parent model dataset campaign changed")
        tick = time.perf_counter()
        models[method], training[method] = load_model(dataset, dataset_manifest, family)
        if not callable(getattr(models[method], "predict", None)):
            raise ValueError("Loaded surrogate does not expose the required predictor interface")
        loading[method] = time.perf_counter() - tick
    return models, training, loading


def run_numerical(folder, frozen):
    from airfoil_ml.wing.study.protocol import Settings
    from research.focused_wing.resolved_serial.engine import State, search
    from research.focused_wing.resolved_serial.journal import Journal, durable_json
    from research.focused_wing.resolved_serial.matching import LiftMatcher
    from research.focused_wing.resolved_serial.solver import GradientVLM
    config, settings = frozen["config"], Settings()
    if list((folder / "journals").rglob("*.start.json")) or list((folder / "searches").glob("*.json")):
        raise ValueError("Incomplete pilot work cannot resume: preserve/archive the entire output and start a new one")
    models, training, loading = load_models(frozen)
    # Imported solver libraries are setup overhead, kept outside per-request timing.
    shared, states, records = {"calls": 0}, {}, []
    started = time.perf_counter()
    try:
        for item in frozen["schedule"]:
            index, seed = item["index"], item["seed"]
            for method in item["methods"]:
                tick = time.perf_counter()
                if method not in states:
                    state = State(settings, config, config["reference_mesh"], folder / "journals" / f"benchmark-{seed}-{method}", method, seed)
                    budget = GlobalBudget(shared, config["global_forward_cap"], state.budget.limit)
                    state.budget = budget
                    state.fine.budget = budget
                    if state.coarse is not None:
                        state.coarse.budget = budget
                    states[method] = state
                row = search(states[method], frozen["requests"][index], index, models.get(method))
                row["elapsed_seconds"] = time.perf_counter() - tick
                row["provenance_sha256"] = frozen["provenance_sha256"]
                durable_json(folder / "searches" / f"{seed}-{index:03d}-{method}.json", row)
                records.append(row)
                print("Pilot", len(records), "/108", method, row["status"], flush=True)
            durable_json(folder / "progress.json", {"phase": "benchmark", "completed_records": len(records), "total_records": 108,
                                                     "updated_unix_seconds": time.time()})
    finally:
        for state in states.values():
            state.close()
        gc.collect()
    durable_json(folder / "benchmark.json", {"records": records, "training_allocations": training,
                                             "new_model_loading_seconds": loading, "new_primary_phase_seconds": time.perf_counter() - started})
    journal = Journal(folder / "journals/audit", {"phase": "audit"})
    budget = GlobalBudget(shared, config["global_forward_cap"], config["global_forward_cap"])
    tick = time.perf_counter()
    solver = GradientVLM(settings, config["audit_mesh"], budget, journal, derivative_limit=0, lazy=True)
    match, audit = LiftMatcher(settings, solver), []
    try:
        for index, target in enumerate(frozen["requests"]):
            journal.context = {"phase": "audit", "request_index": index, "seed": config["optimiser_seed"]}
            selected = {row["method"]: row for row in records if row["request_index"] == index}
            values, failures = {}, []
            for method in frozen["methods"]:
                row = selected[method]
                if row["status"] != "verified":
                    failures.append({"method": method, "error": "Primary verification failed"})
                    continue
                try:
                    values[method] = match.evaluate(row["verification"]["design"], target, row["verification"]["alpha_deg"])
                except Exception as exc:
                    failures.append({"method": method, "error": f"{type(exc).__name__}: {exc}"})
            raw = {"index": index, "target_CL": target, "values": values, "failures": failures}
            durable_json(folder / "audit-cases" / f"{index:03d}.json", raw)
            audit.append(raw)
            durable_json(folder / "progress.json", {"phase": "audit", "completed_conditions": index + 1, "total_conditions": 12,
                                                     "updated_unix_seconds": time.time()})
            print("Pilot audit", index + 1, "/12", flush=True)
    finally:
        solver.close()
        gc.collect()
    durable_json(folder / "audit.json", {"rows": audit, "new_audit_seconds": time.perf_counter() - tick,
                                         "new_audit_forward_starts": journal.counts.get("forward", 0)})
    durable_json(folder / "numerical-completion.json", {"complete": True, "provenance_sha256": frozen["provenance_sha256"]})


def evaluate(records, audit_rows, frozen, ledger, timing):
    config, methods, targets = frozen["config"], frozen["methods"], frozen["requests"]
    expected = [(item["seed"], item["index"], method) for item in frozen["schedule"] for method in item["methods"]]
    actual = [(row["replicate_seed"], row["request_index"], row["method"]) for row in records]
    if actual != expected or len(audit_rows) != len(targets) or [row["index"] for row in audit_rows] != list(range(len(targets))):
        raise ValueError("Complete ordered records and audit conditions required; failures cannot be dropped")
    exclusions = frozen["parent_requests"] + frozen["training_lift_levels"]
    if len(targets) != config["request_count"] or any(not .4 < target < .6 or min(abs(target-old) for old in exclusions) <= config["minimum_parent_distance"] for target in targets):
        raise ValueError("Fresh requests are not disjoint from parent/training conditions")
    for row in records:
        if row["target_CL"] != targets[row["request_index"]] or row["provenance_sha256"] != frozen["provenance_sha256"]:
            raise ValueError("Record target/provenance changed")
        for key in ("forward_calls", "derivative_batches", "adjoint_rhs_solves"):
            if not isinstance(row[key], int) or row[key] < 0:
                raise ValueError("Invalid physical-work count")
        if row["adjoint_rhs_solves"] > 2 * row["derivative_batches"]:
            raise ValueError("Typed RHS count exceeds the frozen two-RHS-per-batch algorithm")
        if not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0:
            raise ValueError("Invalid online duration")
    indexed = {(row["request_index"], row["method"]): row for row in records}
    summaries = {}
    for method in methods:
        primary, finest, meshes, residuals = [], [], [], []
        selected = [indexed[(index, method)] for index in range(len(targets))]
        caps = all(row["forward_calls"] <= config["forward_cap_per_request"] and row["derivative_batches"] <= config["derivative_cap_per_request"] for row in selected)
        for index, target in enumerate(targets):
            row, audit = indexed[(index, method)], audit_rows[index]
            if audit["target_CL"] != target:
                raise ValueError("Audit target changed")
            coverage = [*audit["values"], *(failure["method"] for failure in audit["failures"])]
            if sorted(coverage) != sorted(methods):
                raise ValueError("Audit outcomes must retain every method exactly once, including failures")
            needed = (method, "direct_adjoint", "direct_fd")
            good = all(indexed[(index, name)]["status"] == "verified" for name in needed)
            fine_good = all(name in audit["values"] for name in needed)
            if not good or not fine_good:
                primary.append(False); finest.append(False); meshes.append(False); residuals.append(False)
                continue
            checked = [indexed[(index, name)]["verification"] for name in needed]
            fine_values = [audit["values"][name] for name in needed]
            if any(value.get("mesh") != config["reference_mesh"] for value in checked) or any(value.get("mesh") != config["audit_mesh"] for value in fine_values):
                raise ValueError("Verification mesh changed")
            if any(not math.isfinite(value["CD_induced"]) or value["CD_induced"] <= 0 or not math.isfinite(value["CL"]) for value in checked + fine_values):
                raise ValueError("Invalid aerodynamic value")
            if any(audit["values"][name]["design"] != indexed[(index, name)]["verification"]["design"] for name in needed):
                raise ValueError("Audit geometry differs from the primary verified candidate")
            reference = min(indexed[(index, name)]["verification"]["CD_induced"] for name in ("direct_adjoint", "direct_fd"))
            fine_reference = min(audit["values"][name]["CD_induced"] for name in ("direct_adjoint", "direct_fd"))
            primary.append(row["verification"]["CD_induced"] / reference <= 1 + config["quality_tolerance"])
            finest.append(audit["values"][method]["CD_induced"] / fine_reference <= 1 + config["quality_tolerance"])
            residuals.append(all(abs(value["CL"] - target) <= 1e-5 for value in checked + fine_values))
            meshes.append(all(abs(audit["values"][name]["CD_induced"] / fine_reference - indexed[(index, name)]["verification"]["CD_induced"] / reference) <= config["maximum_ratio_change"]
                              and abs(audit["values"][name]["CD_induced"] / indexed[(index, name)]["verification"]["CD_induced"] - 1) <= config["maximum_absolute_drag_change"] for name in needed))
        summaries[method] = {"primary_quality_passes": sum(primary), "audit_quality_passes": sum(finest), "mesh_passes": sum(meshes),
                             "lift_passes": sum(residuals), "caps_passed": caps,
                             "fresh_request_gates_passed": caps and all(primary + finest + meshes + residuals),
                             "online_seconds": sum(row["elapsed_seconds"] for row in selected),
                             "new_online_forward_starts": sum(row["forward_calls"] for row in selected),
                             "new_derivative_batches": sum(row["derivative_batches"] for row in selected),
                             "new_adjoint_rhs_starts": sum(row["adjoint_rhs_solves"] for row in selected)}
    online_counts = {"forward": sum(row["forward_calls"] for row in records), "derivative_batch": sum(row["derivative_batches"] for row in records),
                     "adjoint_rhs": sum(row["adjoint_rhs_solves"] for row in records)}
    global_cap = ledger["starts"].get("forward", 0) <= config["global_forward_cap"]
    typed_match = all(online_counts[kind] == sum(group["starts"].get(kind, 0) for name, group in ledger["groups"].items() if name.startswith("benchmark-")) for kind in online_counts)
    return {"methods": summaries, "ordered_complete_records": True, "typed_online_counts_match_journals": typed_match,
            "global_forward_cap_passed": global_cap, "timing_valid": timing["passed"],
            "no_unfinished_operations": not any(ledger["unfinished"].values()),
            "structural_verification_passed": typed_match and global_cap and not any(ledger["unfinished"].values()),
            "new_physical_work": ledger, "clock_scan": timing}


def allocated_cost(measured, inherited, loading):
    """Economic standalone bill, distinct from newly executed physical work."""
    return {"inherited_training_forward_allocation": inherited.get("solver_calls", 0),
            "inherited_training_seconds_allocation": inherited.get("generation_seconds", 0) + inherited.get("selection_seconds", 0),
            "new_loading_seconds": loading,
            "standalone_training_loading_online_seconds": inherited.get("generation_seconds", 0) + inherited.get("selection_seconds", 0) + loading + measured["online_seconds"],
            "standalone_training_online_forward_allocation": inherited.get("solver_calls", 0) + measured["new_online_forward_starts"]}


def verify_journal_ownership(records, physical_records):
    """Check UUID uniqueness, request ownership and every typed per-row count."""
    ids = [entry["id"] for entry in physical_records]
    if len(ids) != len(set(ids)):
        raise ValueError("A physical attempt ID occurs more than once")
    indexed = {(row["replicate_seed"], row["request_index"], row["method"]): row for row in records}
    actual = {}
    for entry in physical_records:
        context = entry["context"]
        if context.get("phase") != "benchmark":
            continue
        key = (context.get("seed"), context.get("request_index"), context.get("method"))
        if key not in indexed:
            raise ValueError("Physical attempt has no owning request record")
        actual.setdefault(key, []).append(entry)
    seen_forward = set()
    for key, row in indexed.items():
        owned = actual.get(key, [])
        counts = Counter(entry["kind"] for entry in owned)
        for kind, field in (("forward", "forward_calls"), ("derivative_batch", "derivative_batches"), ("adjoint_rhs", "adjoint_rhs_solves")):
            if counts[kind] != row[field]:
                raise ValueError("Physical per-request typed count differs from saved outcome")
        history_ids = [attempt["attempt_id"] for attempt in row["coarse_attempts"] + row["fine_attempts"]]
        actual_forward = [entry["id"] for entry in owned if entry["kind"] == "forward"]
        if sorted(history_ids) != sorted(actual_forward) or len(set(history_ids)) != len(history_ids) or seen_forward.intersection(history_ids):
            raise ValueError("Forward history IDs differ from uniquely owned durable starts")
        seen_forward.update(history_ids)
    return True


def validate_training_allocations(benchmark, methods, parent):
    expected = set(methods) - {"baseline", "direct_adjoint", "direct_fd"}
    if set(benchmark["training_allocations"]) != expected or set(benchmark["new_model_loading_seconds"]) != expected:
        raise ValueError("All six model training allocations and new loading timers are required")
    for method in expected:
        family, seed = method.split("-")
        selection = read(Path(parent) / "datasets" / seed / "training" / family / "model-selection.json")
        if benchmark["training_allocations"][method] != selection:
            raise ValueError("Inherited training allocation differs from the frozen full training bill")
        loading = benchmark["new_model_loading_seconds"][method]
        if not math.isfinite(loading) or loading < 0:
            raise ValueError("Invalid model loading duration")


def report(folder, frozen):
    from research.focused_wing.resolved_serial.journal import Journal, durable_json
    from research.focused_wing.resolved_serial.reporting import inventory
    from research.focused_wing.repair_resolved_serial_timing import clock_scan
    if not (folder / "numerical-completion.json").exists():
        raise ValueError("Numerical completion required before reporting")
    if read(folder / "numerical-completion.json") != {"complete": True, "provenance_sha256": frozen["provenance_sha256"]}:
        raise ValueError("Numerical completion identity changed")
    assert_hashes(ROOT, frozen["artifact_hashes"])
    benchmark, audit = read(folder / "benchmark.json"), read(folder / "audit.json")
    validate_training_allocations(benchmark, frozen["methods"], PARENT)
    for row in benchmark["records"]:
        path = folder / "searches" / f"{row['replicate_seed']}-{row['request_index']:03d}-{row['method']}.json"
        if read(path) != row:
            raise ValueError("Saved search differs from the benchmark record")
    physical_records = [entry for directory in sorted((folder / "journals").iterdir()) if directory.is_dir() for entry in Journal(directory).records()]
    verify_journal_ownership(benchmark["records"], physical_records)
    verified = evaluate(benchmark["records"], audit["rows"], frozen, inventory(folder / "journals"), clock_scan(folder))
    verified["attempt_ids_unique_and_owned"] = True
    if audit["new_audit_forward_starts"] != verified["new_physical_work"]["groups"].get("audit", {}).get("starts", {}).get("forward", 0):
        raise ValueError("Audit physical forward count differs from durable starts")
    rows = []
    for method, measured in verified["methods"].items():
        inherited = benchmark["training_allocations"].get(method, {})
        loading = benchmark["new_model_loading_seconds"].get(method, 0)
        measured.update(allocated_cost(measured, inherited, loading))
        measured["elapsed_claim_permitted"] = verified["timing_valid"] and measured["fresh_request_gates_passed"] and inherited.get("timing_valid", True) and inherited.get("validation_gate_passed", True)
        rows.append(f"| {method} | {measured['primary_quality_passes']}/12 | {measured['audit_quality_passes']}/12 | {measured['mesh_passes']}/12 | {measured['new_online_forward_starts']} | {measured['new_derivative_batches']} | {measured['new_adjoint_rhs_starts']} | {measured['standalone_training_online_forward_allocation']} | {measured['standalone_training_loading_online_seconds']:.2f} |")
    durable_json(folder / "verification.json", verified)
    lines = ["# Fresh-request generalisation pilot", "", "Twelve new stratified continuous lift requirements (CL 0.4–0.6), one optimiser seed 101, nine competitors, unchanged six trained models. All requests are separated from the original 100 and the training lift levels by more than 1e-8. This pilot tests fresh-request behaviour; it does not establish 100-request break-even or multi-seed robustness.", "", "| Method | Primary quality | Audit quality | Mesh gate | New online F | D batches | RHS starts | Full allocated F | Full allocated seconds |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"] + rows
    lines += ["", "Full allocated cost charges each surrogate's entire recorded training generation/selection cost plus new loading and online cost. Training is reused, not rerun: these allocated calls are not new physical starts. Audit is supplemental common research work, excluded from per-method online costs.", "", f"Actual new typed physical starts: {verified['new_physical_work']['starts']}. Failures: {verified['new_physical_work']['failures']}. Unfinished: {verified['new_physical_work']['unfinished']}. New audit forwards: {audit['new_audit_forward_starts']}; audit time {audit['new_audit_seconds']:.2f} s. Structural verification passed: {verified['structural_verification_passed']}; clock validity: {verified['timing_valid']}.", "", "Quality is recomputed against the better exact-derivative/finite-difference direct result at each mesh, within 0.2%, with fresh lift matching, ratio-change and absolute-drag-change gates. Parent holdout validation does not grant success on these requests. Failures remain visible; neither aerodynamic nor timing failure is dropped. If timing validity fails, all elapsed-time advantage claims are withheld.", "", "Search 24×16; reference 40×24; audit 48×32. Each competitor has private numerical caches. The audit may reuse identical design/lift truth within this supplemental validation phase; it shares no cache with any timed competitor. No training occurs in this pilot. Source/model/parent artifact snapshots precede all numerical executions.", "", "Scope remains an isolated rigid wing and incompressible induced drag only. Numerical agreement does not demonstrate physical accuracy, total-drag reduction, stall performance or global optimality. One seed and 12 requests support a bounded pilot finding only.", ""]
    (folder / "results.md").write_text("\n".join(lines))
    durable_json(folder / "completion.json", {"status": "complete", "provenance_sha256": frozen["provenance_sha256"],
                                               "structural_verification_passed": verified["structural_verification_passed"], "timing_valid": verified["timing_valid"]})
    durable_json(folder / "progress.json", {"phase": "complete", "updated_unix_seconds": time.time()})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "all", "report"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    args.output = safe_output(args.output)
    config = read(HERE / "protocol.json")
    with writer_lock(args.output):
        frozen = freeze(args.output, config)
        if args.stage == "freeze":
            print("Frozen", frozen["provenance_sha256"], flush=True)
            return
        if args.stage == "all" and not (args.output / "numerical-completion.json").exists():
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1):
                run_numerical(args.output, frozen)
        report(args.output, frozen)


if __name__ == "__main__":
    main()
