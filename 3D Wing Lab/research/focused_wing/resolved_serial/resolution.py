"""All-100-condition reference-mesh selection, with durable physical attempts."""
import hashlib
import gc
import json
from pathlib import Path
import time

from airfoil_ml.wing.study.protocol import Settings, atomic_json, digest, provenance
from airfoil_ml.wing.study.solver import Budget
from .journal import Journal
from .matching import LiftMatcher
from .solver import BACKEND_IMPORT_SECONDS, GradientVLM

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def require_finished_journals(folder):
    """Never resume any canonical phase after an unfinished physical operation."""
    root = Path(folder)/"journals"
    for start in root.rglob("*.start.json"):
        token = read(start)["id"]
        outcome = start.with_name(token+".end.json")
        completed = read(outcome) if outcome.exists() else {}
        if completed.get("id") != token or completed.get("status") not in ("success", "failure"):
            raise ValueError(f"Unfinished canonical attempt in {start.parent.name}: preserve all work and replay the fixed timing block cleanly")


def choose_resolution(folder, config):
    require_finished_journals(folder)
    result_path = folder/"resolution.json"
    if result_path.exists():
        return read(result_path)
    parent = ROOT/"results/focused-wing-followup"
    saved = read(parent/"benchmark.json")["records"]
    source = [r for r in saved if r["replicate_seed"] == 11 and r["method"] in ("direct", "uniform_ml", "targeted_ml")]
    if len(source) != 300 or any(r["status"] != "verified" for r in source):
        raise ValueError("Resolution screening requires all 100 prior verified conditions")
    proof = {"source_benchmark_sha256": hashlib.sha256((parent/"benchmark.json").read_bytes()).hexdigest(),
             "criteria": {k:config[k] for k in ("resolution_pairs", "maximum_ratio_change", "maximum_absolute_drag_change")},
             "code": {n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in
                      ("resolution.py", "solver.py", "matching.py", "journal.py")},
             "solver": provenance(Settings())}
    proof_path = folder/"resolution-provenance.json"
    if proof_path.exists() and digest(read(proof_path)) != digest(proof):
        raise ValueError("Resolution source changed; use a separate output folder")
    atomic_json(proof_path, proof)
    journal = Journal(folder/"journals/resolution", {"phase":"resolution"})
    budget = Budget(100000, journal.counts.get("forward", 0))
    solvers, matchers = {}, {}
    all_rows, selected, pair_summaries = [], None, []
    begin = time.perf_counter()
    try:
        for pair_index, pair in enumerate(config["resolution_pairs"]):
            for mesh in pair:
                key = tuple(mesh)
                if key not in solvers:
                    solver = GradientVLM(Settings(), mesh, budget, journal, derivative_limit=0, lazy=True)
                    solvers[key] = solver
                    matchers[key] = LiftMatcher(Settings(), solver)
                    for r in journal.records():
                        if r["kind"] == "forward" and r["details"]["mesh"] == mesh and r["outcome"]["status"] == "success":
                            raw = r["outcome"]["result"]
                            solver.cache[(*raw["design"], raw["alpha_deg"])] = raw
            rows = []
            for index in range(100):
                path = folder/"resolution-cases"/f"{pair_index}-{index:03d}.json"
                if path.exists():
                    row = read(path)
                else:
                    tick = time.perf_counter()
                    records = {r["method"]:r for r in source if r["request_index"] == index}
                    target = records["direct"]["target_CL"]
                    designs = {"baseline":records["direct"]["baseline"],
                               **{m:r["best"] for m,r in records.items()}}
                    values, failures = [], []
                    for mesh in pair:
                        journal.context = {"phase":"resolution", "pair_index":pair_index, "request_index":index, "mesh":mesh}
                        result = {}
                        try:
                            for method, raw in designs.items():
                                try:
                                    result[method] = matchers[tuple(mesh)].evaluate(raw["design"], target, raw["alpha_deg"])
                                except Exception as exc:
                                    failures.append({"mesh":mesh, "method":method, "error":f"{type(exc).__name__}: {exc}"})
                        finally:
                            # Keep exact caches and slope hints, but release this
                            # mesh before any other mesh allocates a problem.
                            # Release and collection remain inside case timing.
                            solvers[tuple(mesh)].suspend()
                            gc.collect()
                        values.append({"mesh":mesh, "values":result})
                    ratio_changes, drag_changes = {}, {}
                    if not failures:
                        a,b = [v["values"] for v in values]
                        for method in designs:
                            drag_changes[method] = abs(b[method]["CD_induced"]/a[method]["CD_induced"]-1)
                            if method in ("uniform_ml", "targeted_ml"):
                                ratio_changes[method] = abs(b[method]["CD_induced"]/b["direct"]["CD_induced"] -
                                                            a[method]["CD_induced"]/a["direct"]["CD_induced"])
                    passed = (not failures and max(ratio_changes.values()) <= config["maximum_ratio_change"]
                              and max(drag_changes.values()) <= config["maximum_absolute_drag_change"])
                    row = {"index":index, "target_CL":target, "pair":pair, "values":values, "failures":failures,
                           "ratio_changes":ratio_changes, "absolute_drag_changes":drag_changes, "passed":bool(passed),
                           "elapsed_seconds":time.perf_counter()-tick}
                    atomic_json(path, row)
                    print("Resolution", pair_index, index+1, "/100 passed", passed, flush=True)
                rows.append(row)
                atomic_json(folder/"progress.json", {"phase":"resolution", "pair":pair_index, "completed_conditions":index+1,
                            "forward_attempts":journal.counts.get("forward",0)})
            passed = all(r["passed"] for r in rows)
            pair_summaries.append({"pair":pair, "passed":passed,
                                  "max_ratio_change":max([v for r in rows for v in r["ratio_changes"].values()], default=None),
                                  "max_absolute_drag_change":max([v for r in rows for v in r["absolute_drag_changes"].values()], default=None)})
            all_rows.extend(rows)
            if passed:
                selected = pair
                break
    finally:
        for solver in solvers.values():
            solver.close()
        gc.collect()
    result = {"selected_pair":selected, "passed":selected is not None, "pair_summaries":pair_summaries,
              "conditions":all_rows, "forward_calls":journal.counts.get("forward",0),
              "elapsed_seconds":time.perf_counter()-begin+BACKEND_IMPORT_SECONDS,
              "backend_import_seconds":BACKEND_IMPORT_SECONDS,
              "unfinished_attempts":len(journal.unfinished()),
              "classification":"All 100 prior conditions; empirical ratio/absolute-CD sensitivity, not a mathematical or physical proof."}
    atomic_json(result_path, result)
    return result
