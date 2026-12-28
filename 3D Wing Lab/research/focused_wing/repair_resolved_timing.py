"""Repeat clock-ambiguous timing blocks using the unchanged frozen experiment.

No model is refitted and no scientific threshold is changed. Discarded work is
archived and included in accounting. Supplemental audit truth can be reused only
for the exact same design, target lift, mesh and frozen physics.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT/"results/focused-wing-resolved"


def read(path):
    return json.loads(Path(path).read_text())


def clock_gaps(folder, threshold=10.):
    """Corroborate an operation's UTC gap with its complete request timer.

    A slow fsync can inflate the operation-level comparison, since the inner
    timer begins after logging. The outer request timer includes that overhead;
    requiring both comparisons avoids treating a normal logging delay as a
    clock discontinuity. Wall-clock correction versus suspension is unknown.
    """
    gaps = []
    for directory in (folder/"journals").glob("benchmark-*"):
        starts = [read(p) for p in directory.glob("*.start.json")]
        first = {}
        for r in starts:
            i = r["context"]["request_index"]
            first[i] = min(first.get(i, float("inf")), r["started_unix_seconds"])
        for r in starts:
            end = directory/(r["id"]+".end.json")
            if not end.exists():
                continue
            value = read(end)
            elapsed = value.get("elapsed_seconds")
            if elapsed is None:
                continue
            delta = end.stat().st_mtime-r["started_unix_seconds"]-elapsed
            if delta <= threshold:
                continue
            context = r["context"]
            path = folder/"searches"/f"{context['seed']}-{context['request_index']:03d}-{context['method']}.json"
            if not path.exists():
                continue
            row = read(path)
            macro_gap = path.stat().st_mtime-first[context["request_index"]]-row["elapsed_seconds"]
            if macro_gap > threshold:
                gaps.append({"attempt_id":r["id"], "kind":r["kind"], "context":context,
                    "operation_clock_gap_seconds":delta, "request_clock_gap_seconds":macro_gap,
                    "started_utc":datetime.fromtimestamp(r["started_unix_seconds"], timezone.utc).isoformat()})
    return gaps


def archive_seeds(folder, seeds, round_index, gaps, report_path):
    from research.focused_wing.resolved.journal import durable_json
    from research.focused_wing.resolved.reporting import inventory
    archive = folder/"timing-recovery"/f"round-{round_index:02d}"
    archive.mkdir(parents=True, exist_ok=False)
    proof = {}
    for seed in seeds:
        destination = archive/f"seed-{seed}"
        for p in (folder/"searches").glob(f"{seed}-*.json"):
            target = destination/"searches"/p.name
            target.parent.mkdir(parents=True, exist_ok=True)
            proof[str(p.relative_to(folder))] = hashlib.sha256(p.read_bytes()).hexdigest()
            p.replace(target)
        for p in (folder/"journals").glob(f"benchmark-{seed}-*"):
            target = destination/"journals"/p.name
            target.parent.mkdir(parents=True, exist_ok=True)
            p.replace(target)
    for filename in ("benchmark.json", "completion.json", "verification.json", "workload-summary.json", "accounting.json"):
        path = folder/filename
        if path.exists():
            path.replace(archive/filename)
    if report_path.exists():
        (archive/"report-before-recovery.md").write_bytes(report_path.read_bytes())
        report_path.write_text("# Results pending timing recovery\n\nThe numerical data are preserved. A host-clock discrepancy requires replacement of an affected timing block before claiming elapsed-time savings.\n")
    for asset in (ROOT/"docs/assets").glob("focused-wing-resolved-*.png"):
        target = archive/"report-assets"/asset.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(asset.read_bytes())
    old_work = {str(seed):inventory(archive/f"seed-{seed}/journals") for seed in seeds}
    durable_json(archive/"recovery.json", {"seeds":seeds, "clock_gaps":gaps, "search_sha256":proof,
        "archived_work":old_work, "replacement_policy":"Same models, requests, source, seeds, schedule, settings and budgets. Repeat the full seed block with fresh private caches."})
    return archive


def refresh_audit(folder, config, frozen, resolution, run, round_index):
    """Retain paid, verified audit truth; evaluate any changed design afresh."""
    from research.focused_wing.resolved.matching import LiftMatcher
    from research.focused_wing.resolved.journal import durable_json
    old_path = folder/"audit.json"
    if not old_path.exists():
        return run.audit_all(folder, config, frozen, resolution)
    old = read(old_path)
    archive = folder/"timing-recovery"/f"round-{round_index:02d}"
    old_path.replace(archive/"audit-before-recovery.json")
    cases = folder/"audit-cases"
    if cases.exists():
        cases.replace(archive/"audit-cases-before-recovery")
    cached = {}
    for row in old["rows"]:
        target = frozen["requests"][row["index"]]
        if target != row["target_CL"]:
            raise ValueError("Audit lift target changed")
        for raw in row["values"].values():
            if raw["mesh"] != resolution["selected_pair"][1] or abs(raw["CL"]-target)>run.Settings().lift_tolerance:
                raise ValueError("Old audit truth does not match frozen verification settings")
            cached[(*raw["design"], target)] = raw
    class CachedMatcher(LiftMatcher):
        def __init__(self, settings, solver):
            super().__init__(settings, solver)
            self.cache.update(cached)
    original = run.LiftMatcher
    try:
        run.LiftMatcher = CachedMatcher
        result = run.audit_all(folder, config, frozen, resolution)
    finally:
        run.LiftMatcher = original
    result["elapsed_seconds"] += old["elapsed_seconds"]
    result["reused_verified_design_lift_pairs"] = len(cached)
    result["note"] += " After timing recovery, unchanged design/lift pairs reuse paid audit truth; any changed geometry is solved again. Audit seconds and durable counts include both sessions."
    durable_json(folder/"audit.json", result)
    return result


def final_accounting(folder, checks, rounds):
    from research.focused_wing.resolved.journal import durable_json
    from research.focused_wing.resolved.reporting import inventory
    path = folder/"accounting.json"
    accounting = read(path)
    total = Counter(accounting["campaign_and_documented_development_starts"])
    recovery = {}
    for directory in sorted((folder/"timing-recovery").glob("round-*/seed-*")):
        item = inventory(directory/"journals")
        recovery[str(directory.relative_to(folder))] = item
        total.update(item["starts"])
    accounting["supplemental"]["discarded_timing_blocks"] = recovery
    accounting["campaign_and_documented_development_starts"] = dict(total)
    durable_json(path, accounting)
    durable_json(folder/"timing-validity.json", {"passed":not checks, "remaining_clock_gaps":checks,
        "recovery_rounds":rounds, "clock_gap_limit_seconds":10.,
        "metric":"Python perf_counter elapsed durations. A corroborated discrepancy with host UTC timestamps invalidates a timing block; the cause is not assumed."})
    return accounting


def main():
    # This controller can wait alongside the original worker without numerical
    # work or heavy imports competing with its measurement. caffeinate wraps it.
    while not (FOLDER/"completion.json").exists():
        if (FOLDER/"interruption.json").exists():
            raise RuntimeError("The main campaign stopped; preserve its attempts before recovery")
        time.sleep(2)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".mplconfig"))
    os.environ.setdefault("OPENMDAO_REPORTS", "0")
    from threadpoolctl import threadpool_limits
    from research.focused_wing.resolved import run
    from research.focused_wing.resolved.journal import durable_json
    from research.focused_wing.resolved.reporting import write_report
    # The original benchmark runs after training has loaded the physics libraries.
    # Match that warm import state before timing a replacement; private numerical
    # caches are still created afresh inside the unchanged benchmark function.
    import openmdao.api
    from openaerostruct.aerodynamics.aero_groups import AeroPoint
    # Completion can precede the main worker's final lock release by milliseconds.
    while True:
        manager = run.writer_lock(FOLDER)
        try:
            manager.__enter__()
            break
        except RuntimeError:
            time.sleep(1)
    try:
        with threadpool_limits(limits=1):
            config = read(run.HERE/"protocol.json")
            frozen = run.freeze(FOLDER, config)
            resolution = read(FOLDER/"resolution.json")
            if not resolution["passed"]:
                return
            gaps = clock_gaps(FOLDER)
            previous = list((FOLDER/"timing-recovery").glob("round-*"))
            rounds = max((int(p.name.split("-")[1]) for p in previous), default=0)
            new_rounds = 0
            while gaps and new_rounds<3:
                rounds += 1
                new_rounds += 1
                seeds = sorted({r["context"]["seed"] for r in gaps})
                archive_seeds(FOLDER, seeds, rounds, gaps, ROOT/"docs/focused-wing-resolved-results.md")
                run.progress(FOLDER, "timing_recovery", seeds=seeds, recovery_round=rounds)
                print("Repeating clock-ambiguous full seed blocks:",seeds,flush=True)
                run.benchmark(FOLDER, config, frozen, resolution)
                refresh_audit(FOLDER, config, frozen, resolution, run, rounds)
                gaps = clock_gaps(FOLDER)
            write_report(FOLDER, config, frozen)
            accounting = final_accounting(FOLDER, gaps, rounds)
            verification = read(FOLDER/"verification.json")
            verification["clock_validity_passed"] = not gaps
            verification["passed"] &= not gaps
            durable_json(FOLDER/"verification.json", verification)
            report = ROOT/"docs/focused-wing-resolved-results.md"
            text = report.read_text()
            # Clarify the original figure's numerator/denominator without changing
            # any observations, source, quality threshold or statistical decision.
            text = text.replace("![Full cost across tested workloads]", "The cost figure compares training plus online time with direct online time. It excludes the equal common resolution constant; add that constant to both sides before quoting a percentage saving in total project time.\n\n![Full cost across tested workloads]")
            text += ("\n## Timing validity and recovery\n\n"
                f"Host UTC timestamps showed a discrepancy with the monotonic timing clock. The cause is unknown; it does not imply a lost aerodynamic result. {rounds} recovery rounds repeated the affected full seed blocks using unchanged source, models, schedules, seeds and budgets. Original records and every discarded attempt remain under `timing-recovery/`. Final timing validity passed: **{not gaps}**.\n\n"
                f"Including discarded timing blocks, the matcher pilot and development probes, typed physical starts are {accounting['campaign_and_documented_development_starts']}. Supplemental audit values are reused only for identical, already verified design/lift pairs; changed geometries are solved again.\n\n"
                "Training data were generated in a fixed order (uniform then targeted). Setup, execution order and differing trim counts can affect measured training cost. These results cannot establish an intrinsic timing advantage of targeted acquisition. The larger-mesh audit covers the first optimiser seed only.\n")
            if gaps:
                summary = read(FOLDER/"workload-summary.json")
                summary["family_break_even_requests"] = {"uniform":None, "targeted":None}
                for r in summary["records"]:
                    r["time_saving_vs_both_directs"] = False
                    r["forward_saving_vs_both_directs"] = False
                    r["required_gates_passed"] = False
                durable_json(FOLDER/"workload-summary.json", summary)
                corrected = []
                for line in text.splitlines():
                    for family in ("Uniform", "Targeted"):
                        if line.startswith("- **"+family+"**:"):
                            line = "- **"+family+"**: elapsed-time advantage is withheld because timing validity failed."
                    corrected.append(line)
                text = "\n".join(corrected)+"\n"
                text = "# Timing advantage withheld\n\nThe host-clock discrepancy persisted after three replacement rounds. Numerical quality and attempt counts remain available, but elapsed-time advantage claims below are superseded and withheld.\n\n"+text
            report.write_text(text)
            run.progress(FOLDER, "complete", timing_valid=not gaps, recovery_rounds=rounds)
            durable_json(FOLDER/"completion.json", {"status":"complete" if not gaps else "complete_without_valid_timing_claim",
                "provenance_sha256":frozen["provenance_sha256"], "recovery_controller_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "recovery_rounds":rounds, "timing_valid":not gaps})
    finally:
        manager.__exit__(None, None, None)


if __name__ == "__main__":
    main()
