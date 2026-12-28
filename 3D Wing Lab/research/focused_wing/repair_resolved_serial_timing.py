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
FOLDER = ROOT/"results/focused-wing-resolved-serial"


def read(path):
    return json.loads(Path(path).read_text())


def benchmark_clock_gaps(folder, threshold=10.):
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
            if abs(delta) <= threshold:
                continue
            context = r["context"]
            path = folder/"searches"/f"{context['seed']}-{context['request_index']:03d}-{context['method']}.json"
            if not path.exists():
                continue
            row = read(path)
            macro_gap = path.stat().st_mtime-first[context["request_index"]]-row["elapsed_seconds"]
            if abs(macro_gap) > threshold:
                gaps.append({"attempt_id":r["id"], "kind":r["kind"], "context":context,
                    "operation_clock_gap_seconds":delta, "request_clock_gap_seconds":macro_gap,
                    "started_utc":datetime.fromtimestamp(r["started_unix_seconds"], timezone.utc).isoformat()})
    return gaps


def clock_scan(folder, threshold=10.):
    """Scan every canonical solver phase, preserving unresolved timing evidence.

    Benchmark and training/resolution cases have enclosing timers that can
    corroborate an operation gap and exclude slow logging alone. If no outer
    timer is available a gap remains ambiguous and time claims are withheld.
    Diagnostics and stopped prior campaigns are supplemental, not canonical.
    """
    folder = Path(folder)
    starts = [read(p) for p in sorted((folder/"journals").rglob("*.start.json"))]
    by_id = {r["id"]:r for r in starts}
    enclosing = {}
    for path in (folder/"datasets").glob("*/training/*/labels/*.json"):
        row = read(path)
        ids = [a.get("attempt_id") for a in row.get("attempts", [])]
        times = [by_id[i]["started_unix_seconds"] for i in ids if i in by_id]
        if times:
            gap = path.stat().st_mtime-min(times)-row["elapsed_seconds"]
            enclosing.update({i:gap for i in ids if i in by_id})
    for path in (folder/"resolution-cases").glob("*.json"):
        row = read(path)
        pair_index = int(path.stem.split("-")[0])
        matching = [r for r in starts if r["context"].get("phase") == "resolution" and
                    r["context"].get("pair_index") == pair_index and
                    r["context"].get("request_index") == row["index"] and
                    r["context"].get("mesh") in row["pair"]]
        if matching:
            gap = path.stat().st_mtime-min(r["started_unix_seconds"] for r in matching)-row["elapsed_seconds"]
            enclosing.update({r["id"]:gap for r in matching})
    benchmark = benchmark_clock_gaps(folder, threshold)
    findings = list(benchmark)
    counts, timed, unfinished, missing_timer = Counter(), Counter(), [], []
    for path in sorted((folder/"journals").rglob("*.start.json")):
        r = by_id[read(path)["id"]]
        phase = r["context"].get("phase", "unknown")
        counts[phase] += 1
        end = path.with_name(r["id"]+".end.json")
        if not end.exists():
            unfinished.append({"attempt_id":r["id"], "kind":r["kind"], "context":r["context"]})
            continue
        value = read(end)
        if value.get("status") == "unfinished":
            unfinished.append({"attempt_id":r["id"], "kind":r["kind"], "context":r["context"]})
            continue
        if value.get("elapsed_seconds") is None:
            missing_timer.append({"attempt_id":r["id"], "kind":r["kind"], "context":r["context"]})
            continue
        timed[phase] += 1
        delta = end.stat().st_mtime-r["started_unix_seconds"]-value["elapsed_seconds"]
        if phase == "benchmark" or abs(delta) <= threshold:
            continue
        macro = enclosing.get(r["id"])
        if macro is not None and abs(macro) <= threshold:
            continue
        findings.append({"attempt_id":r["id"], "kind":r["kind"], "context":r["context"],
            "operation_clock_gap_seconds":delta, "enclosing_clock_gap_seconds":macro,
            "classification":"corroborated" if macro is not None else "ambiguous_without_enclosing_timer",
            "started_utc":datetime.fromtimestamp(r["started_unix_seconds"], timezone.utc).isoformat()})
    return {"passed":not findings and not unfinished and not missing_timer,
        "clock_gaps":findings, "phase_start_counts":dict(counts), "phase_timed_counts":dict(timed),
        "unfinished":unfinished, "missing_operation_timers":missing_timer,
        "clock_gap_limit_seconds":threshold,
        "scope":"All canonical journals: resolution, training, benchmark and audit; every typed start inspected. Supplemental prior/diagnostic work excluded from timing claims."}


def clock_gaps(folder, threshold=10.):
    return clock_scan(folder, threshold)["clock_gaps"]


def archive_seeds(folder, seeds, round_index, gaps, report_path):
    from research.focused_wing.resolved_serial.journal import durable_json
    from research.focused_wing.resolved_serial.reporting import inventory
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
    for filename in ("benchmark.json", "completion.json", "verification.json", "workload-summary.json", "accounting.json", "timing-validity.json"):
        path = folder/filename
        if path.exists():
            path.replace(archive/filename)
    if report_path.exists():
        (archive/"report-before-recovery.md").write_bytes(report_path.read_bytes())
        report_path.write_text("# Results pending timing recovery\n\nThe numerical data are preserved. A host-clock discrepancy requires replacement of an affected timing block before claiming elapsed-time savings.\n")
    for asset in (ROOT/"docs/assets").glob("focused-wing-resolved-serial-*.png"):
        target = archive/"report-assets"/asset.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(asset.read_bytes())
    old_work = {str(seed):inventory(archive/f"seed-{seed}/journals") for seed in seeds}
    durable_json(archive/"recovery.json", {"seeds":seeds, "clock_gaps":gaps, "search_sha256":proof,
        "archived_work":old_work, "replacement_policy":"Same models, requests, source, seeds, schedule, settings and budgets. Repeat the full seed block with fresh private caches."})
    return archive


def refresh_audit(folder, config, frozen, resolution, run, round_index):
    """Retain paid, verified audit truth; evaluate any changed design afresh."""
    from research.focused_wing.resolved_serial.matching import LiftMatcher
    from research.focused_wing.resolved_serial.journal import durable_json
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


def final_accounting(folder, scan, rounds):
    from research.focused_wing.resolved_serial.journal import durable_json
    from research.focused_wing.resolved_serial.reporting import accounting as bill_all_work
    accounting = bill_all_work(folder)
    durable_json(folder/"accounting.json", accounting)
    durable_json(folder/"timing-validity.json", {**scan, "remaining_clock_gaps":scan["clock_gaps"],
        "recovery_rounds":rounds,
        "metric":"Python perf_counter elapsed durations compared with host UTC timestamps. Corroborated or unresolved gaps withhold timing claims; the cause is not assumed."})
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
    from research.focused_wing.resolved_serial import run
    from research.focused_wing.resolved_serial.journal import durable_json
    from research.focused_wing.resolved_serial.reporting import write_report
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
            scan = clock_scan(FOLDER)
            gaps = [r for r in scan["clock_gaps"] if r["context"].get("phase") == "benchmark"]
            previous = list((FOLDER/"timing-recovery").glob("round-*"))
            rounds = max((int(p.name.split("-")[1]) for p in previous), default=0)
            new_rounds = 0
            while gaps and new_rounds<3:
                rounds += 1
                new_rounds += 1
                seeds = sorted({r["context"]["seed"] for r in gaps})
                archive_seeds(FOLDER, seeds, rounds, gaps, ROOT/"docs/focused-wing-resolved-serial-results.md")
                run.progress(FOLDER, "timing_recovery", seeds=seeds, recovery_round=rounds)
                print("Repeating clock-ambiguous full seed blocks:",seeds,flush=True)
                run.benchmark(FOLDER, config, frozen, resolution)
                refresh_audit(FOLDER, config, frozen, resolution, run, rounds)
                scan = clock_scan(FOLDER)
                gaps = [r for r in scan["clock_gaps"] if r["context"].get("phase") == "benchmark"]
            write_report(FOLDER, config, frozen)
            scan = clock_scan(FOLDER)
            valid = scan["passed"]
            accounting = final_accounting(FOLDER, scan, rounds)
            verification = read(FOLDER/"verification.json")
            verification["clock_validity_passed"] = valid
            verification["timing_scan"] = scan
            verification["passed"] &= valid
            durable_json(FOLDER/"verification.json", verification)
            report = ROOT/"docs/focused-wing-resolved-serial-results.md"
            text = report.read_text()
            text += ("\n## Timing validity and recovery\n\n"
                f"The timing scan inspected every typed operation in all canonical phases: {scan['phase_start_counts']}. Host-clock discrepancies, if present, have unknown causes; they do not imply lost aerodynamic values. {rounds} recovery rounds repeated affected full benchmark seed blocks using unchanged source, models, schedules, seeds and budgets. Any discarded records and attempts remain under `timing-recovery/`. Final timing validity passed: **{valid}**.\n\n"
                f"Including discarded timing blocks, the matcher pilot and development probes, typed physical starts are {accounting['campaign_and_documented_development_starts']}. Supplemental audit values are reused only for identical, already verified design/lift pairs; changed geometries are solved again.\n\n"
                "Training data were generated in a fixed order (uniform then targeted). Setup, execution order and differing trim counts can affect measured training cost. These results cannot establish an intrinsic timing advantage of targeted acquisition. The larger-mesh audit covers the first optimiser seed only.\n")
            if not valid:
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
                text = "# Timing advantage withheld\n\nThe all-phase timing scan found remaining discrepancies, missing timers or unfinished operations. Numerical quality and attempt counts remain available, but elapsed-time advantage claims below are superseded and withheld. Calibration/training/audit timing discrepancies require a clean replacement of the affected phase; this controller only repeats full benchmark seed blocks.\n\n"+text
            report.write_text(text)
            run.progress(FOLDER, "complete", timing_valid=valid, recovery_rounds=rounds,
                         verification_passed=verification["passed"], timing_controller_complete=True)
            durable_json(FOLDER/"completion.json", {"status":"complete" if valid else "complete_without_valid_timing_claim",
                "provenance_sha256":frozen["provenance_sha256"], "recovery_controller_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "recovery_rounds":rounds, "timing_valid":valid,
                "verification_passed":verification["passed"], "timing_controller_complete":True,
                "nonbenchmark_timing_restart_required":any(r["context"].get("phase") != "benchmark" for r in scan["clock_gaps"])})
    finally:
        manager.__exit__(None, None, None)


if __name__ == "__main__":
    main()
