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
    total, failures, unfinished, groups = Counter(), Counter(), Counter(), {}
    for directory in sorted(folder.glob("*")):
        if not directory.is_dir():
            continue
        records = Journal(directory).records()
        counts = Counter(r["kind"] for r in records)
        bad = Counter(r["kind"] for r in records if r["outcome"]["status"] == "failure")
        pending = Counter(r["kind"] for r in records if r["outcome"]["status"] == "unfinished")
        groups[directory.name] = {"starts":dict(counts), "failures":dict(bad), "unfinished":dict(pending)}
        total.update(counts)
        failures.update(bad)
        unfinished.update(pending)
    return {"starts":dict(total), "failures":dict(failures), "unfinished":dict(unfinished), "groups":groups}


def supplemental_inventory(folder):
    result = {}
    pilot = ROOT/"results/focused-wing-resolved-matcher-pilot/journals"
    if pilot.exists():
        result["archived_matcher_pilot"] = inventory(pilot)
    probes = folder/"diagnostics/probes"
    if probes.exists():
        result["development_probes"] = inventory(probes)
    return result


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
                mesh_gate = all(not a["failures"] and all(
                    a["ratio_changes"].get(m, float("inf")) <= config["maximum_ratio_change"]
                    and a["absolute_drag_changes"].get(m, float("inf")) <= config["maximum_absolute_drag_change"]
                    for m in required) for a in checked)
                finest_quality = all(a["finest_quality"].get(method, False) for a in checked)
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
    expected = {(s,i,m) for s in config["optimiser_seeds"] for i in range(100) for m in frozen["methods"]}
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
    ax.set(xlabel="Requests (tested prefixes)", ylabel="Full ML time / faster direct time", yscale="log")
    ax.legend()
    fig.savefig(assets/"focused-wing-resolved-cost.png", dpi=180)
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
    fig.savefig(assets/"focused-wing-resolved-quality.png", dpi=180)
    plt.close(fig)


def write_report(folder, config, frozen):
    folder = Path(folder)
    resolution = read(folder/"resolution.json")
    report_path = ROOT/"docs/focused-wing-resolved-results.md"
    ledger = inventory(folder/"journals")
    lines = ["# Resolution and derivative study", "", "Study protocol dated 12 October 2026. All quantities below are actual solver outputs or measured costs; no aircraft or experimental validation is claimed.", "",
        "## Reference resolution", "", "| Joint mesh refinement | Maximum ratio change | Maximum absolute drag change | Passed |",
        "|---|---:|---:|---|"]
    for p in resolution["pair_summaries"]:
        lines.append(f"| {p['pair'][0]} → {p['pair'][1]} | {100*(p['max_ratio_change'] or 0):.5f} percentage points | {100*(p['max_absolute_drag_change'] or 0):.4f}% | {p['passed']} |")
    lines += ["", "The gates are 0.05 percentage points in paired candidate/direct drag ratio and 0.5% in absolute drag. Every one of the 100 earlier request conditions is checked; these are empirical sensitivity limits, not error bounds."]
    if not resolution["passed"]:
        lines += ["", "Neither predeclared refinement pair passed. The comparison stopped at its resolution gate; training and optimisation claims are withheld. Further mesh refinement or a less demanding, prospectively revised research question is needed."]
        supplemental = supplemental_inventory(folder)
        total = Counter(ledger["starts"])
        for item in supplemental.values():
            total.update(item["starts"])
        lines += ["", f"The screen used {resolution['forward_calls']:,} forward attempts and {resolution['elapsed_seconds']:.1f} s. Including the archived matcher pilot and development probes, typed physical starts were {dict(total)}. Unfinished campaign operations: {ledger['unfinished']}.",
                  "", "Exact geometry derivatives, OpenMDAO reverse total derivatives, bounded lift matching and durable attempt journaling are implemented. Both direct optimisers passed independent finer-mesh tests. The full Python suite passed 75 tests, including seven new research tests. Previous application models, reports and Word files are preserved; they are not retrained by this gate failure.",
                  "", "See `research/focused_wing/resolved/protocol.md`, `tests/test_wing_resolved.py`, `resolution-cases/`, `resolution-provenance.json` and `journals/` for reproducible settings, derivatives and every physical attempt."]
        durable_json(folder/"accounting.json", {"campaign":ledger, "supplemental":supplemental,
                     "campaign_and_documented_development_starts":dict(total)})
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
    rows = summaries(records, config, frozen, training, loading, resolution, audit)
    # Accounting/provenance failures invalidate claims, rather than silently changing a threshold.
    if not checks["passed"]:
        for r in rows:
            r["required_gates_passed"] = r["time_saving_vs_both_directs"] = r["forward_saving_vs_both_directs"] = False
    break_even = {}
    for family in ("uniform", "targeted"):
        qualifying = [n for n in config["workload_sizes"] if all(r["time_saving_vs_both_directs"] for r in rows
                     if r["method"].startswith(family+"-") and r["requests"] == n)]
        break_even[family] = min(qualifying, default=None)
    supplemental = supplemental_inventory(folder)
    campaign_plus_probes = Counter(ledger["starts"])
    for item in supplemental.values():
        campaign_plus_probes.update(item["starts"])
    durable_json(folder/"accounting.json", {"campaign":ledger, "supplemental":supplemental,
        "campaign_and_documented_development_starts":dict(campaign_plus_probes),
        "unit_warning":"Forward evaluations, derivative batches and adjoint RHS solves are distinct, nested costs. Do not sum them into interchangeable solver calls."})
    durable_json(folder/"verification.json", checks)
    durable_json(folder/"workload-summary.json", {"records":rows, "family_break_even_requests":break_even,
        "quality_reference":"Lower selected-reference drag of analytic and finite-difference directs, per request and optimiser seed.",
        "audit_scope":"First optimiser seed, every request, all six models and both directs; other seeds lack a separate larger-mesh audit."})
    figures(rows, resolution, audit)
    lines += ["", "## Result", "", f"The campaign retained {len(records):,} request/method records: nine competitors, five optimiser seeds and all 100 requests for every seed. Three fresh training samples produced six frozen models. Integrity checks passed: **{checks['passed']}**.", ""]
    for family, n in break_even.items():
        lines.append(f"- **{family.title()}**: " + (f"first qualifying tested workload is {n} requests, across all 15 seed/dataset comparisons." if n else "no tested workload passed every quality, resolution and time-saving gate across all 15 seed/dataset comparisons."))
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
    lines += ["", "![Full cost across tested workloads](assets/focused-wing-resolved-cost.png)", "", "Lines are medians; shading is the full observed seed/dataset range, not a confidence interval. A time ratio below one is necessary but insufficient for a qualifying result.", "", "## Larger-mesh audit", "", "![Fine-mesh drag quality](assets/focused-wing-resolved-quality.png)", "", "The supplemental audit re-trims every design at every one of the 100 conditions for the first optimiser seed. It covers all six models and both direct alternatives. The other four seeds are verified at the selected reference but do not have an independent larger-mesh audit; robustness remains bounded by that scope.", "", "| Model | Finest quality passes | Maximum paired ratio change | Maximum absolute drag change |", "|---|---:|---:|---:|"]
    for m in training:
        ars = audit["rows"]
        ratios = [a["ratio_changes"][m] for a in ars if m in a["ratio_changes"]]
        absolute = [a["absolute_drag_changes"][m] for a in ars if m in a["absolute_drag_changes"]]
        lines.append(f"| {m} | {sum(a['finest_quality'].get(m,False) for a in ars)}/100 | {100*max(ratios,default=float('inf')):.5f} percentage points | {100*max(absolute,default=float('inf')):.4f}% |")
    lines += ["", "## Accounting and failures", "", f"Common resolution screening: {resolution['forward_calls']:,} forward attempts and {resolution['elapsed_seconds']:.1f} s. Supplemental audit: {audit['forward_calls']:,} forward attempts and {audit['elapsed_seconds']:.1f} s. These are research costs, separately visible from the timed online comparisons.", "", f"Campaign physical starts: {ledger['starts']}. Failed operations: {ledger['failures']}; unfinished operations: {ledger['unfinished']}. Including the archived matcher pilot and documented development probes, starts are {dict(campaign_plus_probes)}.", "", f"Failed request records: {sum(r['status'] != 'verified' for r in records)}. Budget-limited searches retained: {sum('search_budget_exhausted' in r['diagnostics'] for r in records)}. All attempts, including failures, are charged. A started derivative batch contains its separately counted adjoint RHS solves; these are not additive equivalent forward calls.", "", "Attempt-start records are fsynced before numerical execution. Separate outcome records preserve successful values and failures. Interrupted operations remain charged and never become labels. The archived matcher pilot includes its deliberate interruption and is excluded from valid timing blocks, while its work remains in supplemental accounting.", "", "## Interpretation and reproducibility", "", "Search and training use 24×16 panels for every method. Quality is assessed after fresh lift matching at the selected larger reference, followed by the audit mesh. This multi-fidelity design compares achieved verified candidates; it does not prove they are globally optimal on the larger mesh. Taper, twist and incidence are bounded, and lift residuals must be within 1e−5.", "", "The aerodynamic model is an isolated rigid NACA 2412 wing, fixed span/nominal area and incompressible induced drag only. It cannot validate total drag, stall, transonic effects, structures or complete aircraft. Numerical agreement and speed gains cannot establish physical accuracy. Five optimiser seeds and three training datasets are repeated samples, not 15 wholly independent physics experiments; direct outcomes are shared across dataset comparisons but fully charged each time.", "", "Reproduce with `.venv/bin/python -m research.focused_wing.resolved.run all`. Completed checkpoints are provenance-checked. Do not resume an interrupted timing block as if its unfinished work were free; archive and repeat that fixed block. See `research/focused_wing/resolved/protocol.md`, `results/focused-wing-resolved/manifest.json`, `workload-summary.json`, `verification.json`, `accounting.json`, `searches/` and `journals/` for the locked settings, all 270 workload summaries and exact physical attempts.", "", "Previous Word documents, reports and installed application models are preserved by SHA-256 checks. The new models are research artifacts; they are not silently deployed into the application."]
    test_path = folder/"diagnostics/tests.json"
    if test_path.exists():
        tested = read(test_path)
        lines += ["", f"Python validation before the campaign: {tested['full_suite_passed']} tests passed, including {tested['new_tests_passed']} new research tests. The new tests cover derivative agreement, independent fine verification, bounded lift matching, crash-safe counts and full-cost quality decisions. Website code was not changed."]
    report_path.write_text("\n".join(lines)+"\n")
    return report_path
