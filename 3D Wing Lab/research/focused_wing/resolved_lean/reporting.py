"""Report paired costs and quality without discarding unsuccessful candidates."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from airfoil_ml.wing.study.protocol import Settings
from .journal import Journal, durable_json

ROOT = Path(__file__).resolve().parents[3]
KINDS = ("forward", "derivative_batch", "adjoint_rhs")


def read(path):
    return json.loads(Path(path).read_text())


def inventory(folder):
    """Count starts, including failed and unfinished work, without mixing units."""
    folder = Path(folder)
    total, failures, unfinished, groups = Counter(), Counter(), Counter(), {}
    directories = sorted({p.parent for p in folder.rglob("*.start.json")})
    for directory in directories:
        records = Journal(directory).records()
        counts = Counter(r["kind"] for r in records)
        bad = Counter(r["kind"] for r in records if r["outcome"]["status"] == "failure")
        pending = Counter(r["kind"] for r in records if r["outcome"]["status"] == "unfinished")
        groups[str(directory.relative_to(folder))] = {"starts":dict(counts), "failures":dict(bad), "unfinished":dict(pending)}
        total.update(counts)
        failures.update(bad)
        unfinished.update(pending)
    return {"starts":dict(total), "failures":dict(failures), "unfinished":dict(unfinished), "groups":groups}


def supplemental_inventory(folder):
    """Charge discarded/development work separately from the canonical audit.

    The stopped campaign's unfinished reservation is paid work, but supplies
    neither a label nor an elapsed duration. Historical unjournalled bounds
    remain separate; they cannot be converted into exact modern starts.
    """
    folder = Path(folder)
    result = {}
    pilot = ROOT/"results/focused-wing-resolved-matcher-pilot/journals"
    if pilot.exists():
        result["archived_matcher_pilot"] = inventory(pilot)
    probes = folder/"diagnostics/probes"
    if probes.exists():
        result["development_probes"] = inventory(probes)
    old = ROOT/"results/focused-wing-resolved"
    if old.resolve() != folder.resolve():
        for name, path in (("stopped_original_campaign", old/"journals"),
                           ("original_development_probes", old/"diagnostics/probes"),
                           ("memory_solver_controls", old/"diagnostics/memory-probes")):
            if path.exists():
                result[name] = inventory(path)
        interruption = old/"interruption.json"
        if interruption.exists() and "stopped_original_campaign" in result:
            result["stopped_original_campaign"]["interruption"] = read(interruption)
            result["stopped_original_campaign"]["timing_policy"] = (
                "Excluded from canonical timings. No duration inferred for unfinished work; exit cause is unknown.")
    for memory in sorted((folder/"diagnostics").glob("memory-probes*")):
        if memory.is_dir():
            result[f"campaign_memory_solver_controls:{memory.name}"] = inventory(memory)
    # Use one item per archived seed so every repeat is charged exactly once.
    for campaign, prefix in ((folder, "discarded_timing_block"), (old, "original_discarded_timing_block")):
        if prefix.startswith("original") and campaign.resolve() == folder.resolve():
            continue
        for directory in sorted((campaign/"timing-recovery").glob("round-*/seed-*")):
            result[f"{prefix}:{directory.parent.name}/{directory.name}"] = inventory(directory/"journals")
    return result


def accounting(folder, ledger=None):
    ledger = ledger if ledger is not None else inventory(Path(folder)/"journals")
    supplemental = supplemental_inventory(folder)
    total = Counter(ledger["starts"])
    for item in supplemental.values():
        total.update(item["starts"])
    return {"campaign":ledger, "supplemental":supplemental,
        "campaign_and_documented_development_starts":dict(total),
        "historical_followup_bounds":{"attempted_forward_calls_lower":15965,
            "attempted_forward_calls_upper":16085, "unlogged_fatal_request_calls":[0,120],
            "discarded_recorded_calls":1700, "discarded_recorded_seconds":295.02,
            "source":"docs/focused-wing-followup-results.md",
            "scope":"Previous follow-up campaign only; not added to exact journal starts above."},
        "unit_warning":"Forward evaluations, derivative batches and adjoint RHS solves are distinct, nested costs. Do not sum them into interchangeable solver calls.",
        "timing_warning":"Supplemental starts are charged research effort, not canonical elapsed-time comparisons. Unfinished durations are unknown, never imputed."}


def summaries(records, config, frozen, training, loading, resolution, audit):
    """Each model pays its entire training bill in each independent comparison."""
    indexed = {(r["replicate_seed"], r["request_index"], r["method"]):r for r in records}
    rows = []
    for seed in config["optimiser_seeds"]:
        for method in frozen["methods"]:
            upfront = training.get(method, {})
            upfront_time = upfront.get("generation_seconds", 0)+upfront.get("selection_seconds", 0)+loading.get(method, 0)
            for size in config["workload_sizes"]:
                selected = [indexed[(seed, i, method)] for i in range(size)]
                quality, excess, gains, residual = [], [], [], []
                for i, r in enumerate(selected):
                    directs = [indexed[(seed, i, m)] for m in ("direct_adjoint", "direct_fd")]
                    if r["status"] != "verified" or any(d["status"] != "verified" for d in directs):
                        quality.append(False)
                        continue
                    drag = r["verification"]["CD_induced"]
                    reference = min(d["verification"]["CD_induced"] for d in directs)
                    gap = drag/reference-1
                    excess.append(gap)
                    quality.append(gap <= config["quality_tolerance"])
                    residual.append(abs(r["verification"]["CL"]-r["target_CL"]))
                    base = indexed[(seed, i, "baseline")]
                    if base["status"] == "verified":
                        gains.append(1-drag/base["verification"]["CD_induced"])
                checked = audit["rows"][:size]
                required = (method, "direct_adjoint", "direct_fd")
                mesh_gate = len(checked) == size and all(not a["failures"] and all(
                    a["ratio_changes"].get(m, float("inf")) <= config["maximum_ratio_change"]
                    and a["absolute_drag_changes"].get(m, float("inf")) <= config["maximum_absolute_drag_change"]
                    for m in required) for a in checked)
                finest_quality = len(checked) == size and all(a["finest_quality"].get(method, False) for a in checked)
                online = sum(r["elapsed_seconds"] for r in selected)
                direct_times = {m:sum(indexed[(seed, i, m)]["elapsed_seconds"] for i in range(size))
                                for m in ("direct_adjoint", "direct_fd")}
                direct_calls = {m:sum(indexed[(seed, i, m)]["forward_calls"] for i in range(size))
                                for m in ("direct_adjoint", "direct_fd")}
                calls = upfront.get("solver_calls", 0)+sum(r["forward_calls"] for r in selected)
                caps = all(r["forward_calls"] <= config["forward_cap_per_request"] and
                           r["derivative_batches"] <= config["derivative_cap_per_request"] for r in selected)
                valid = (all(quality) and mesh_gate and finest_quality and caps
                         and upfront.get("validation_gate_passed", True) and upfront.get("timing_valid", True))
                is_ml = method in training
                rows.append({"method":method, "optimiser_seed":seed, "requests":size,
                    "quality_passes":sum(quality), "verified":sum(r["status"] == "verified" for r in selected),
                    "maximum_drag_excess":max(excess, default=None),
                    "median_drag_gain_over_baseline":float(np.median(gains)) if gains else None,
                    "maximum_lift_residual":max(residual, default=None),
                    "training_forward_calls":upfront.get("solver_calls", 0),
                    "forward_calls_excluding_common_resolution":calls,
                    "forward_calls_with_common_resolution":calls+resolution["forward_calls"],
                    "derivative_batches":sum(r["derivative_batches"] for r in selected),
                    "adjoint_rhs_solves":sum(r["adjoint_rhs_solves"] for r in selected),
                    "upfront_seconds":upfront_time, "online_seconds":online,
                    "seconds_excluding_common_resolution":upfront_time+online,
                    "seconds_with_common_resolution":upfront_time+online+resolution["elapsed_seconds"],
                    "failed_requests":sum(r["status"] != "verified" for r in selected),
                    "failed_forward_attempts":sum(r["failed_forward_attempts"] for r in selected)+upfront.get("failed_solver_attempts", 0),
                    "budget_limited_requests":sum("search_budget_exhausted" in r["diagnostics"] for r in selected),
                    "mesh_gate_passed":mesh_gate, "finest_quality_passed":finest_quality,
                    "required_gates_passed":valid, "caps_passed":caps,
                    "time_saving_vs_both_directs":bool(is_ml and valid and upfront_time+online < min(direct_times.values())),
                    "forward_saving_vs_both_directs":bool(is_ml and valid and calls < min(direct_calls.values())),
                    "time_ratio_vs_faster_direct":(upfront_time+online)/min(direct_times.values()),
                    "forward_ratio_vs_cheaper_direct":calls/min(direct_calls.values())})
    return rows


def integrity(folder, config, frozen, records, ledger):
    preserved = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h
                 for p,h in frozen["preserved_artifacts"].items()}
    expected = {(s,i,m) for s in config["optimiser_seeds"] for i in range(len(frozen["requests"])) for m in frozen["methods"]}
    actual = [(r["replicate_seed"],r["request_index"],r["method"]) for r in records]
    ids = [a["attempt_id"] for r in records for a in r["coarse_attempts"]+r["fine_attempts"]]
    journal_ids, counts = set(), Counter()
    for directory in (folder/"journals").glob("benchmark-*"):
        for r in Journal(directory).records():
            counts[r["kind"]] += 1
            if r["kind"] == "forward":
                journal_ids.add(r["id"])
    checks = {"all_prior_artifacts_unchanged":all(preserved.values()), "preserved_artifacts":preserved,
        "frozen_source_hashes_match":all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h
                                          for p,h in frozen["provenance"]["code"].items()),
        "complete_unique_schedule":len(actual) == len(expected) and set(actual) == expected,
        "record_order_matches_frozen_schedule":actual == [(r["seed"],r["index"],m)
            for r in frozen["schedule"] for m in r["methods"]],
        "all_request_targets_match_frozen_requests":all(0 <= r["request_index"] < len(frozen["requests"]) and
            r["target_CL"] == frozen["requests"][r["request_index"]] for r in records),
        "forward_ids_unique":len(ids) == len(set(ids)), "forward_ids_match_journal":set(ids) == journal_ids,
        "forward_counts_match":sum(r["forward_calls"] for r in records) == counts["forward"],
        "derivative_counts_match":sum(r["derivative_batches"] for r in records) == counts["derivative_batch"],
        "adjoint_counts_match":sum(r["adjoint_rhs_solves"] for r in records) == counts["adjoint_rhs"],
        "no_unfinished_campaign_operations":not sum(ledger["unfinished"].values()),
        "all_request_caps_respected":all(r["forward_calls"] <= config["forward_cap_per_request"] and
            r["derivative_batches"] <= config["derivative_cap_per_request"] for r in records),
        "all_verified_lift_residuals_pass":all(abs(r["verification"]["CL"]-r["target_CL"]) <= Settings().lift_tolerance
                                            for r in records if r["status"] == "verified")}
    checks["passed"] = all(v for k,v in checks.items() if k != "preserved_artifacts")
    return checks


def coverage(config, frozen, rows, audit, records=None, resolution=None):
    """Verify complete workload and seed/data coverage without vacuous wins."""
    expected = {(s,m,n) for s in config["optimiser_seeds"] for m in frozen["methods"]
                for n in config["workload_sizes"]}
    actual = [(r["optimiser_seed"],r["method"],r["requests"]) for r in rows]
    comparisons = {family:{str(n):sum(r["requests"] == n and r["method"].startswith(family+"-")
                                    for r in rows) for n in config["workload_sizes"]}
                   for family in ("uniform", "targeted")}
    required = len(config["optimiser_seeds"])*len(config["training_seeds"])
    audit_indices = [r["index"] for r in audit["rows"]]
    result = {"complete_unique_workload_summary":len(actual) == len(expected) and set(actual) == expected,
            "all_seed_dataset_comparisons_present":all(n == required for f in comparisons.values() for n in f.values()),
            "complete_unique_audit_conditions":len(audit_indices) == len(frozen["requests"]) and
                set(audit_indices) == set(range(len(frozen["requests"]))),
            "audit_order_matches_request_prefixes":audit_indices == list(range(len(frozen["requests"]))),
            "audit_targets_match_frozen_requests":all(0 <= r["index"] < len(frozen["requests"]) and
                r["target_CL"] == frozen["requests"][r["index"]] for r in audit["rows"]),
            "coverage_evidence":{"expected_search_records":len(config["optimiser_seeds"])*len(frozen["requests"])*len(frozen["methods"]),
                "expected_workload_summaries":len(expected), "actual_workload_summaries":len(actual),
                "required_comparisons_per_family_workload":required, "family_workload_comparisons":comparisons,
                "audit_optimiser_seed":config["optimiser_seeds"][0], "audit_conditions":len(audit_indices)}}
    if records is not None and resolution is not None:
        source = {(r["request_index"],r["method"]):r for r in records
                  if r["replicate_seed"] == config["optimiser_seeds"][0]}
        result["audit_all_methods_accounted"] = all(set(a["values"]) |
            {f["method"] for f in a["failures"]} == set(frozen["methods"]) for a in audit["rows"])
        result["audit_geometry_lift_and_mesh_match"] = all(
            (a["index"],m) in source and source[a["index"],m]["status"] == "verified" and
            v["design"] == source[a["index"],m]["verification"]["design"] and
            v["mesh"] == resolution["selected_pair"][1] and
            abs(v["CL"]-a["target_CL"]) <= Settings().lift_tolerance
            for a in audit["rows"] for m,v in a["values"].items())
    return result


def figures(rows, resolution, audit):
    assets = ROOT/"docs/assets"
    assets.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, ax = plt.subplots(figsize=(8,4.5), layout="constrained")
    for family,color in (("uniform", "#246ca4"), ("targeted", "#db772c")):
        sizes = sorted({r["requests"] for r in rows})
        values = [np.array([r["time_ratio_vs_faster_direct"] for r in rows
                           if r["method"].startswith(family+"-") and r["requests"] == n]) for n in sizes]
        ax.plot(sizes, [np.median(v) for v in values], marker="o", label=family.title(), color=color)
        ax.fill_between(sizes, [v.min() for v in values], [v.max() for v in values], alpha=.16, color=color)
    ax.axhline(1, color="#555", linestyle="--", label="Faster direct method")
    ax.set(xlabel="Requests (tested prefixes)", ylabel="(Training + online) / faster direct online time", yscale="log")
    ax.legend()
    fig.savefig(assets/"focused-wing-resolved-lean-cost.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4.5), layout="constrained")
    for family,color in (("uniform", "#246ca4"), ("targeted", "#db772c")):
        points = [(a["target_CL"], 100*(v["CD_induced"]/min(a["values"][d]["CD_induced"] for d in
                  ("direct_adjoint", "direct_fd"))-1)) for a in audit["rows"] if not a["failures"]
                  for m,v in a["values"].items() if m.startswith(family+"-")]
        if points:
            x,y = zip(*points)
            ax.scatter(x,y,s=12,alpha=.45,color=color,label=family.title())
    ax.axhline(.2, color="#555", linestyle="--", label="0.2% quality limit")
    ax.set(xlabel="Requested lift coefficient", ylabel="Drag excess vs best direct (%)",
           title=f"Larger-mesh audit {resolution['selected_pair'][1]}: first optimiser seed, all datasets")
    ax.legend()
    fig.savefig(assets/"focused-wing-resolved-lean-quality.png", dpi=180)
    plt.close(fig)


def write_report(folder, config, frozen):
    folder = Path(folder)
    resolution = read(folder/"resolution.json")
    report_path = ROOT/"docs/focused-wing-resolved-lean-results.md"
    ledger = inventory(folder/"journals")
    lines = ["# Resolution and derivative study", "", "Study protocol dated 12 October 2026. All quantities below are actual solver outputs or measured costs; no aircraft or experimental validation is claimed.", "",
        "## Reference resolution", "", "| Joint mesh refinement | Maximum ratio change | Maximum absolute drag change | Passed |",
        "|---|---:|---:|---|"]
    for p in resolution["pair_summaries"]:
        lines.append(f"| {p['pair'][0]} → {p['pair'][1]} | {100*(p['max_ratio_change'] or 0):.5f} percentage points | {100*(p['max_absolute_drag_change'] or 0):.4f}% | {p['passed']} |")
    lines += ["", "The gates are 0.05 percentage points in paired candidate/direct drag ratio and 0.5% in absolute drag. Every one of the 100 earlier request conditions is checked; these are empirical sensitivity limits, not error bounds."]
    if not resolution["passed"]:
        lines += ["", "Neither predeclared refinement pair passed. The comparison stopped at its resolution gate; training and optimisation claims are withheld. Further mesh refinement or a less demanding, prospectively revised research question is needed."]
        billed = accounting(folder, ledger)
        total = billed["campaign_and_documented_development_starts"]
        lines += ["", f"The screen used {resolution['forward_calls']:,} forward attempts and {resolution['elapsed_seconds']:.1f} s. Including stopped campaigns, the archived matcher pilot and all documented solver controls, typed physical starts were {dict(total)}. Unfinished campaign operations: {ledger['unfinished']}.",
                  "", "Exact geometry derivatives, OpenMDAO reverse total derivatives, bounded lift matching and durable attempt journaling are implemented. Both direct optimisers passed independent finer-mesh tests. Previous application models, reports and Word files are preserved; they are not retrained by this gate failure.",
                  "", "See `research/focused_wing/resolved_lean/protocol.md`, `tests/test_wing_resolved_lean.py`, `resolution-cases/`, `resolution-provenance.json` and `journals/` for reproducible settings, derivatives and every physical attempt."]
        durable_json(folder/"accounting.json", billed)
        preserved = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h for p,h in frozen["preserved_artifacts"].items()}
        durable_json(folder/"verification.json", {"prior_artifacts_unchanged":all(preserved.values()),
                     "preserved_artifacts":preserved, "reason_comparison_withheld":"resolution_gate_failed"})
        report_path.write_text("\n".join(lines)+"\n")
        return report_path
    records = read(folder/"benchmark.json")["records"]
    audit = read(folder/"audit.json")
    loading = read(folder/"benchmark.json")["model_loading_seconds"]
    training, tests = {}, {}
    for seed in config["training_seeds"]:
        for family in ("uniform", "targeted"):
            directory = folder/"datasets"/str(seed)/"training"/family
            name = f"{family}-{seed}"
            training[name] = read(directory/"model-selection.json")
            tests[name] = read(directory/"final-test.json")
    checks = integrity(folder, config, frozen, records, ledger)
    group_checks = {}
    for m,t in training.items():
        family, seed = m.split("-")
        directory = folder/"datasets"/seed/"training"/family
        groups = [read(p)["group"] for p in (directory/"labels").glob("*.json")]
        split_designs = {split:{tuple(g["design"]) for g in groups if
                        (g["split"] in ("initial", "additional", "targeted") if split == "train" else g["split"] == split)}
                        for split in ("train", "validation", "test")}
        group_checks[m] = (len(groups) == 50 and len(split_designs["train"]) == 35 and
            len(split_designs["validation"]) == 7 and len(split_designs["test"]) == 8 and
            all(not split_designs[a].intersection(split_designs[b]) for a,b in
                (("train", "validation"), ("train", "test"), ("validation", "test"))) and
            t["solver_calls"] == ledger["groups"][f"training-{seed}-{family}"]["starts"].get("forward",0) and
            t["solver_calls"] <= config["training_cap"] and
            hashlib.sha256((directory/"model.joblib").read_bytes()).hexdigest() == t["model_sha256"] == tests[m]["model_sha256"] and
            not tests[m]["refitted_after_test"])
    checks["training_group_integrity"] = group_checks
    checks["passed"] &= all(group_checks.values())
    snapshot_path = folder/"model-selection-freeze.json"
    expected_selections = {m:{name:hashlib.sha256((folder/"datasets"/m.split("-")[1]/"training"/
        m.split("-")[0]/name).read_bytes()).hexdigest() for name in ("model.joblib", "model-selection.json")}
        for m in training}
    snapshot = read(snapshot_path) if snapshot_path.exists() else {}
    checks["all_model_selections_match_holdout_freeze"] = (
        snapshot.get("provenance_sha256") == frozen["provenance_sha256"] and
        snapshot.get("selections") == expected_selections)
    checks["passed"] &= checks["all_model_selections_match_holdout_freeze"]
    rows = summaries(records, config, frozen, training, loading, resolution, audit)
    coverage_checks = coverage(config, frozen, rows, audit, records, resolution)
    checks.update(coverage_checks)
    checks["passed"] &= all(v for k,v in coverage_checks.items() if k != "coverage_evidence")
    from research.focused_wing.repair_resolved_lean_timing import clock_scan
    timing = clock_scan(folder)
    checks["clock_validity_passed"] = timing["passed"]
    checks["timing_scan"] = timing
    checks["passed"] &= timing["passed"]
    durable_json(folder/"timing-validity.json", timing)
    # Accounting/provenance failures invalidate claims, rather than silently changing a threshold.
    if not checks["passed"]:
        for r in rows:
            r["required_gates_passed"] = r["time_saving_vs_both_directs"] = r["forward_saving_vs_both_directs"] = False
    break_even = {}
    for family in ("uniform", "targeted"):
        qualifying = []
        for n in config["workload_sizes"]:
            relevant = [r for r in rows if r["method"].startswith(family+"-") and r["requests"] == n]
            if len(relevant) == len(config["optimiser_seeds"])*len(config["training_seeds"]) and all(
                    r["time_saving_vs_both_directs"] for r in relevant):
                qualifying.append(n)
        break_even[family] = min(qualifying, default=None)
    billed = accounting(folder, ledger)
    campaign_plus_probes = billed["campaign_and_documented_development_starts"]
    durable_json(folder/"accounting.json", billed)
    durable_json(folder/"verification.json", checks)
    durable_json(folder/"workload-summary.json", {"records":rows, "family_break_even_requests":break_even,
        "coverage":coverage_checks["coverage_evidence"], "timing_valid":timing["passed"],
        "quality_reference":"Lower selected-reference drag of analytic and finite-difference directs, per request and optimiser seed.",
        "audit_scope":"First optimiser seed, every request, all six models and both directs; other seeds lack a separate larger-mesh audit."})
    figures(rows, resolution, audit)
    lines += ["", "## Result", "", f"The campaign retained {len(records):,} request/method records: {len(frozen['methods'])} competitors, {len(config['optimiser_seeds'])} optimiser seeds and all {len(frozen['requests'])} requests for every seed. {len(config['training_seeds'])} fresh training samples produced {len(training)} frozen models. Integrity checks passed: **{checks['passed']}**. Complete workload coverage: **{coverage_checks['complete_unique_workload_summary']}**, with {len(rows)} summaries and {len(config['optimiser_seeds'])*len(config['training_seeds'])} seed/dataset comparisons per family and workload.", ""]
    lines += [f"All-phase timing validity passed: **{timing['passed']}**. Every typed canonical operation was inspected, by phase: {timing['phase_start_counts']}. Remaining gaps, unfinished operations and missing timers are recorded in `timing-validity.json`. Any unresolved timing issue withholds elapsed-time savings; calibration or training discrepancies require clean replacement of their affected phase.", ""]
    lines += ["These timings describe the bounded-memory implementation in `resolved_lean`. Each competitor retains private mathematical caches and warm starts while inactive numerical problem instances are released. Rebuilding live solver state, release and collection costs are charged inside its timed request; any resulting extra physical execution is journalled and capped. The comparison therefore measures this implementation rather than asserting cost equivalence with the stopped campaign's persistent problem instances.", ""]
    for family, n in break_even.items():
        comparisons = len(config["optimiser_seeds"])*len(config["training_seeds"])
        lines.append(f"- **{family.title()}**: " + (f"first qualifying tested workload is {n} requests, across all {comparisons} seed/dataset comparisons." if n else f"no tested workload passed every quality, resolution and time-saving gate across all {comparisons} seed/dataset comparisons."))
    lines += ["", "A qualifying time saving must beat both direct implementations after paying all training, validation/test labels, acquisition, fitting and model-loading costs. Common resolution setup is added equally to each comparison. Break-even is a tested prefix, never an interpolated or average-only threshold.", "", "## Model errors", "", "| Model | Forward attempts | Validation drag RMSE | Test drag RMSE | Test maximum error | Test alpha RMSE | Validation gate |", "|---|---:|---:|---:|---:|---:|---|"]
    for m,t in training.items():
        e = tests[m]["metrics"]
        lines.append(f"| {m} | {t['solver_calls']} | {100*t['validation']['drag_relative_rmse']:.4f}% | {100*e['drag_relative_rmse']:.4f}% | {100*e['drag_max_relative_error']:.4f}% | {e['alpha_rmse_deg']:.6f}° | {t['validation_gate_passed']} |")
    lines += ["", "Each method has 35 training shapes, seven validation shapes and eight test shapes, with three lift levels per shape. All operating points of a shape stay in one split. All six selections were frozen before final test scoring; test scores did not guide refitting.", "", "## Full 100-request workloads", "", "Ranges below span the five optimiser seeds. ML ranges additionally span the three fresh datasets. Seconds exclude the common resolution setup solely to make the table readable; that setup is included in the machine-readable totals.", "", "| Method | Total time range | Forward attempts range | Derivative batches range | Quality passes range | Valid time wins |", "|---|---:|---:|---:|---:|---:|"]
    for label in ("baseline", "direct_adjoint", "direct_fd", "uniform", "targeted"):
        rs = [r for r in rows if r["requests"] == 100 and (r["method"] == label or r["method"].startswith(label+"-"))]
        def interval(key, digits=0):
            values = [r[key] for r in rs]
            return f"{min(values):,.{digits}f}–{max(values):,.{digits}f}"
        lines.append(f"| {label} | {interval('seconds_excluding_common_resolution',1)} s | {interval('forward_calls_excluding_common_resolution')} | {interval('derivative_batches')} | {interval('quality_passes')}/100 | {sum(r['time_saving_vs_both_directs'] for r in rs)}/{len(rs)} |")
    lines += ["", "![Full cost across tested workloads](assets/focused-wing-resolved-lean-cost.png)", "", "The figure compares training plus online time against direct online time and excludes the equal common resolution constant. Add that constant to both sides before quoting percentage savings in total project time. Lines are medians; shading is the full observed seed/dataset range, not a confidence interval. A time ratio below one is necessary but insufficient for a qualifying result.", "", "## Larger-mesh audit", "", "![Fine-mesh drag quality](assets/focused-wing-resolved-lean-quality.png)", "", "The supplemental audit re-trims every design at every one of the 100 conditions for the first optimiser seed. It covers all six models and both direct alternatives. The other four seeds are verified at the selected reference but do not have an independent larger-mesh audit; robustness remains bounded by that scope.", "", "| Model | Finest quality passes | Maximum paired ratio change | Maximum absolute drag change |", "|---|---:|---:|---:|"]
    for m in training:
        ars = audit["rows"]
        ratios = [a["ratio_changes"][m] for a in ars if m in a["ratio_changes"]]
        absolute = [a["absolute_drag_changes"][m] for a in ars if m in a["absolute_drag_changes"]]
        lines.append(f"| {m} | {sum(a['finest_quality'].get(m,False) for a in ars)}/100 | {100*max(ratios,default=float('inf')):.5f} percentage points | {100*max(absolute,default=float('inf')):.4f}% |")
    lines += ["", "## Accounting and failures", "", f"Common resolution screening: {resolution['forward_calls']:,} forward attempts and {resolution['elapsed_seconds']:.1f} s. Supplemental audit: {audit['forward_calls']:,} forward attempts and {audit['elapsed_seconds']:.1f} s. These are research costs, separately visible from the timed online comparisons.", "", f"Campaign physical starts: {ledger['starts']}. Failed operations: {ledger['failures']}; unfinished operations: {ledger['unfinished']}. Including stopped campaigns, the matcher pilot and all documented solver controls, starts are {dict(campaign_plus_probes)}.", "", f"Failed request records: {sum(r['status'] != 'verified' for r in records)}. Budget-limited searches retained: {sum('search_budget_exhausted' in r['diagnostics'] for r in records)}. All attempts, including failures, are charged. A started derivative batch contains its separately counted adjoint RHS solves; these are not additive equivalent forward calls.", "", "Attempt-start records are fsynced before numerical execution. Separate outcome records preserve successful values and failures. Interrupted operations remain charged and never become labels. The archived matcher pilot has 357 forward starts and one caught failure. Its interruption did not leave an unfinished reservation. The stopped original campaign includes an unfinished forward reservation; its exit cause is unknown. Every such reservation remains charged in supplemental accounting and cannot supply a numerical label or an inferred duration. Supplemental unfinished work does not invalidate the separately completed canonical campaign.", "", "## Interpretation and reproducibility", "", "Search and training use 24×16 panels for every method. Quality is assessed after fresh lift matching at the selected larger reference, followed by the audit mesh. This multi-fidelity design compares achieved verified candidates; it does not prove they are globally optimal on the larger mesh. Taper, twist and incidence are bounded, and lift residuals must be within 1e−5.", "", "The aerodynamic model is an isolated rigid NACA 2412 wing, fixed span/nominal area and incompressible induced drag only. It cannot validate total drag, stall, transonic effects, structures or complete aircraft. Numerical agreement and speed gains cannot establish physical accuracy. Five optimiser seeds and three training datasets are repeated samples, not 15 wholly independent physics experiments; direct outcomes are shared across dataset comparisons but fully charged each time.", "", "Reproduce with `.venv/bin/python -m research.focused_wing.resolved_lean.run all`. Completed checkpoints are provenance-checked. Do not resume an interrupted timing block as if its unfinished work were free; archive and repeat that fixed block. See `research/focused_wing/resolved_lean/protocol.md`, `results/focused-wing-resolved-lean/manifest.json`, `workload-summary.json`, `verification.json`, `accounting.json`, `searches/` and `journals/` for the locked settings, all 270 workload summaries and exact physical attempts.", "", "Training generation uses a fixed order, uniform then targeted, within every dataset. Setup, execution order and differing trim counts can affect its elapsed cost; these observations cannot establish an intrinsic acquisition-speed advantage. Previous follow-up accounting remains bounded at 15,965–16,085 attempted calls, including 1,700 discarded recorded calls / 295.02 s and an unlogged fatal request bounded at 0–120 calls. Those historical bounds remain separate from the exact journal starts of the current research. Previous Word documents, reports and installed application models are preserved by SHA-256 checks. The new models are research artifacts; they are not silently deployed into the application."]
    test_path = folder/"diagnostics/tests.json"
    if test_path.exists():
        tested = read(test_path)
        lines += ["", f"Python validation before the campaign: {tested['full_suite_passed']} tests passed, including {tested['new_tests_passed']} new research tests. The new tests cover derivative agreement, independent fine verification, bounded lift matching, crash-safe counts and full-cost quality decisions. Website code was not changed."]
    lines += ["", "Timing verification/recovery: `.venv/bin/python -m research.focused_wing.repair_resolved_lean_timing`. The controller can wait alongside the main worker, acquires its writer lock after completion, and repeats entire affected benchmark seed blocks using frozen models/settings with fresh private caches. All discarded work is retained and charged. It withholds elapsed-time savings if calibration, training or audit timing remains ambiguous; it never silently reuses those phase timings."]
    report_path.write_text("\n".join(lines)+"\n")
    return report_path
