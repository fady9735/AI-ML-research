"""Post-run interpretation only: no solver calls, acquisitions or refitting."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def main():
    folder = ROOT / "results" / "focused-wing-followup"
    assessment = read(folder / "assessment.json")
    benchmark = read(folder / "benchmark.json")
    config = read(folder / "manifest.json")["provenance"]["config"]
    if not benchmark["complete"] or assessment["accounting_errors"]:
        raise ValueError("Complete the experiment and resolve accounting errors first")
    records, summaries = benchmark["records"], assessment["summaries"]
    seed = config["replicate_seeds"][0]
    peers = {(r["replicate_seed"], r["request_index"]): r for r in records if r["method"] == "direct"}
    def quality(selected):
        rows = []
        for r in selected:
            peer = peers[(r["replicate_seed"], r["request_index"])]
            if r["status"] == peer["status"] == "verified":
                ratio = r["verification"]["candidate"]["CD_induced"]/peer["verification"]["candidate"]["CD_induced"]
                rows.append({"target_CL": r["target_CL"], "ratio": ratio, "request_index": r["request_index"]})
        return {"passing": sum(r["ratio"] <= 1+config["quality_tolerance_relative"] for r in rows),
                "total": len(selected), "max_ratio": max((r["ratio"] for r in rows), default=None), "rows": rows}
    core_quality = {m: quality([r for r in records if r["method"] == m and r["request_index"] < 10])
                    for m in ("baseline", "random_search", "uniform_ml", "targeted_ml")}
    long_quality = {m: quality([r for r in records if r["method"] == m and r["replicate_seed"] == seed])
                    for m in ("uniform_ml", "targeted_ml")}
    fig, ax = plt.subplots(figsize=(8.6, 4.5), constrained_layout=True)
    for method, color in (("uniform_ml", "#007c91"), ("targeted_ml", "#c05a00")):
        values = sorted(long_quality[method]["rows"], key=lambda r:r["target_CL"])
        ax.scatter([r["target_CL"] for r in values], [100*(r["ratio"]-1) for r in values],
                   s=16, color=color, label=method.replace("_", " "))
    threshold = 100*config["quality_tolerance_relative"]
    ax.axhline(threshold, color="#a32020", linestyle="--", linewidth=1, label=f"{threshold:g}% quality limit")
    ax.axhline(0, color="#697077", linewidth=.8)
    ax.set(xlabel="Required lift coefficient CL", ylabel="Checked drag difference from direct (%)",
           title="Design quality on 100 actual requests — first replicate, joint 32×20 checks")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(ROOT/"docs/assets/focused-wing-followup-quality.png", dpi=180)
    plt.close(fig)
    derived = {"core_quality": core_quality, "hundred_request_quality": long_quality,
               "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "classification": "Post-run interpretation; all frozen experimental settings unchanged."}
    replacement = read(folder/"timing-replacement.json") if (folder/"timing-replacement.json").exists() else None
    event = read(folder/"resume-event.json") if (folder/"resume-event.json").exists() else None
    probe = read(folder/"preflight-probe.json") if (folder/"preflight-probe.json").exists() else None
    borderline = read(folder/"borderline-mesh-check.json") if (folder/"borderline-mesh-check.json").exists() else None
    if event:
        recorded = (assessment["physical_calls"]+(replacement or {}).get("additional_physical_solver_calls", 0)
                    +(probe or {}).get("solver_calls", 0)+(borderline or {}).get("solver_calls", 0))
        unknown = event.get("possible_unrecorded_solver_attempts_upper_bound", config["online_call_cap"])
        derived["campaign_solver_attempt_bounds"] = [recorded, recorded+unknown]
    (folder/"interpretation.json").write_text(json.dumps(derived, indent=2, allow_nan=False)+"\n")
    direct_wins_short = all(assessment["core"]["direct"]["mean_seconds"] < assessment["core"][m]["mean_seconds"]
                            for m in ("uniform_ml", "targeted_ml"))
    lead = ("The stronger direct optimiser wins the ten-request comparison once ML training is included. "
            if direct_wins_short else "The measured ten-request cost comparison is shown below. ")
    lines = ["<!-- followup interpretation begin -->", "", "## Main findings", "",
             lead+"Reusing a surrogate across more requests can repay its upfront cost, provided its proposed designs still meet the stricter quality requirement.", ""]
    for method in ("uniform_ml", "targeted_ml"):
        item = assessment["measured_break_even"][method]
        calls, seconds = item["calls"]["first_measured_size"], item["seconds"]["first_measured_size"]
        if seconds is not None or calls is not None:
            lines.append(f"- **{method.replace('_', ' ')}:** first qualifying tested workload for fewer total solver calls: **{calls} requests**; for less total time: **{seconds} requests**. These are the first passing sizes tested, not exact thresholds between sizes.")
        else:
            lines.append(f"- **{method.replace('_', ' ')}:** no tested workload met every quality, budget and numerical gate with a full-cost saving.")
    lines += ["", "| 100-request sequence | Full calls | Full time | Requests within 0.2% of direct drag |", "|---|---:|---:|---:|"]
    for method in ("direct", "uniform_ml", "targeted_ml"):
        row = next(r for r in summaries if r["seed"] == seed and r["requests"] == 100 and r["method"] == method)
        count = long_quality.get(method, {"passing": 100})["passing"]
        lines.append(f"| {method} | {row['all_in_calls']} | {row['all_in_seconds']:.2f}s | {count}/100 |")
    lines += ["", "Full costs include the common mesh screen and all training/validation/test labels. Every candidate was checked on 32×20; the separate larger-mesh audit covers three predeclared requests. No all-request 48×32 or physical validation is implied.", "",
              "The 0.2% threshold is a predeclared numerical comparison criterion, not a validated aircraft requirement. A looser engineering requirement could make the starting wing adequate and remove the need for either optimisation method.", "",
              "![Verified design quality](assets/focused-wing-followup-quality.png)", "",
              "Targeted sampling should be judged by verified optimisation outcomes, not average regression error alone. On the primary 32×20 grid it meets the quality requirement more often, but the extra finer-grid checks below do not confirm an intrinsic advantage over uniform sampling.", "",
              "| Ten-request core competitor | Individual requests meeting quality across five seeds |", "|---|---:|"]
    for method, row in core_quality.items():
        lines.append(f"| {method} | {row['passing']}/{row['total']} |")
    lines += ["", "The longer workloads have one replicate. Repeat them across seeds and execution periods before treating their timing advantage as general. The post-timing audit cost is disclosed below; adding it equally to each competitor preserves the cost ordering but reduces percentage savings.", "",
              ]
    if replacement:
        lo, hi = derived["campaign_solver_attempt_bounds"]
        lines += ["## Timing interruption and recovery", "",
                  f"The last core seed was interrupted, resumed, then replaced by a continuous run of the **same fixed seed, requests and method order**. The original measurements are archived. Verified drag changed by at most **{replacement['maximum_relative_verified_drag_difference']:.3g} relative**; replacement was triggered by interruption, not performance.", "",
                  f"Discarded recovery measurements add **{replacement['additional_physical_solver_calls']} recorded calls / {replacement['additional_recorded_seconds']:.2f}s** to the research effort, separately from clean per-sequence comparisons. A fatal interruption can lose the in-memory log for one unfinished request; its capped unknown cost is **0–{hi-lo} calls**. Thus full campaign attempted-call accounting is bounded by **{lo}–{hi}**, rather than falsely claimed exact.", "",
                  "The complete 100-request sequence finished before the interruption, so its measured costs and quality were not replaced or reconstructed. Future campaigns should persist attempt journals before solver execution to remove this recovery-accounting uncertainty.", ""]
    if probe:
        lines += [f"A pre-protocol timing feasibility probe added **{probe['solver_calls']} solver calls / approximately {probe['approx_elapsed_seconds']:.1f}s**. It is included in the full research-effort accounting above, separately from the frozen comparison.", ""]
    if borderline:
        lines += ["## Mesh dependence of the borderline quality classifications", "",
                  "After inspecting the quality plot, the two uniform-model misses were rechecked at 40×24 and 48×32. This is a **post-hoc diagnostic**, not a revision of the predeclared medium-grid comparison. No model, threshold or training data was changed.", "",
                  "| Required CL | Uniform excess drag at 32×20 | Uniform excess at 48×32 | Targeted excess at 48×32 | Both pass finest-grid 0.2% criterion |", "|---:|---:|---:|---:|---|"]
        for r in borderline["rows"]:
            fine = r["refined"][-1]
            lines.append(f"| {r['target_CL']:.5f} | {100*(r['medium_ratios']['uniform_ml']-1):.4f}% | {100*(fine['ratios_to_direct']['uniform_ml']-1):.4f}% | {100*(fine['ratios_to_direct']['targeted_ml']-1):.4f}% | {all(fine['quality_passed'].values())} |")
        lines += ["", "Both uniform cases pass on the finest grid. Thus the primary classification is mesh dependent, and the difference between sampling strategies is not yet a robust accuracy result. The observed primary workload savings remain conditional on its stated solver/verification meshes; stronger claims need all-request finer-grid checks and repeated training samples.", "",
                  f"This diagnostic added **{borderline['solver_calls']} calls / {borderline['elapsed_seconds']:.2f}s**, included in the full campaign accounting above and separate from predeclared per-sequence cost totals.", ""]
    lines += ["<!-- followup interpretation end -->", ""]
    path = ROOT/"docs/focused-wing-followup-results.md"
    text = re.sub(r"\n<!-- followup interpretation begin -->.*?<!-- followup interpretation end -->\n", "\n", path.read_text(), flags=re.S)
    title, body = text.split("\n", 1)
    body = body.replace(f"Total physical attempted solver evaluations in this follow-up: **{assessment['physical_calls']}**.",
                        f"Recorded calls in retained predeclared comparisons, training and numerical checks: **{assessment['physical_calls']}**. Full campaign recovery and diagnostic accounting is disclosed above.")
    path.write_text(title+"\n\n"+"\n".join(lines)+body)
    print(path)


if __name__ == "__main__":
    main()
