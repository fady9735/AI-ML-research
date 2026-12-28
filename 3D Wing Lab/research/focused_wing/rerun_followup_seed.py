"""Replace one interrupted timing replicate with the same uninterrupted schedule.

Only use after the main campaign stops. Archive all replaced measurements and
disclose the extra physical work. No training, tuning or seed selection occurs.
"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from threadpoolctl import threadpool_limits
from research.focused_wing.followup.run import benchmark, freeze, read
from airfoil_ml.wing.study.protocol import atomic_json, locked


def main():
    folder = ROOT/"results/focused-wing-followup"
    config = read(ROOT/"research/focused_wing/followup/protocol.json")
    with locked(folder), threadpool_limits(limits=1):
        settings, frozen = freeze(folder, config)
        event = read(folder/"resume-event.json")
        seed = event["resume_replicate_seed"]
        marker = folder/"timing-replacement.json"
        if marker.exists():
            return
        original = read(folder/"benchmark.json")
        if not original["complete"]:
            raise ValueError("Finish the main campaign first")
        prior = [r for r in original["records"] if r["replicate_seed"] == seed]
        if len(prior) != config["core_requests"]*5:
            raise ValueError("Replacement expects one complete ten-request core replicate")
        rerun = folder/f"continuous-seed-{seed}"
        rerun.mkdir(exist_ok=True)
        if not (rerun/"training").exists():
            (rerun/"training").symlink_to(folder/"training", target_is_directory=True)
        subset = {**frozen, "schedule": [s for s in frozen["schedule"] if s["replicate_seed"] == seed]}
        atomic_json(rerun/"manifest.json", {"parent_provenance_sha256": frozen["provenance_sha256"],
                    "seed": seed, "schedule": subset["schedule"], "reason": "Timing interruption; fixed-seed replacement"})
        fresh = benchmark(rerun, config, settings, subset)
        archive = folder/f"interrupted-seed-{seed}"
        archive.mkdir(exist_ok=True)
        atomic_json(archive/"records.json", {"records": prior, "classification": "Replaced interrupted timing replicate"})
        differences = []
        lookup = {(r["request_index"], r["method"]):r for r in prior}
        for r in fresh:
            old = lookup[(r["request_index"], r["method"])]
            if old.get("verification") and r.get("verification"):
                differences.append(abs(r["verification"]["candidate"]["CD_induced"] /
                                       old["verification"]["candidate"]["CD_induced"]-1))
            r["continuous_timing_replacement"] = True
            atomic_json(folder/"searches"/f"{seed}-{r['request_index']:03d}-{r['method']}.json", r)
        original["records"] = [r for r in original["records"] if r["replicate_seed"] != seed]+fresh
        original["continuous_replacement_seed"] = seed
        atomic_json(folder/"benchmark.json", original)
        atomic_json(marker, {"seed": seed, "discarded_records": len(prior),
                    "additional_physical_solver_calls": sum(r["solver_calls"] for r in prior),
                    "additional_recorded_seconds": sum(r["elapsed_seconds"] for r in prior),
                    "maximum_relative_verified_drag_difference": max(differences, default=None),
                    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "selection": "Same predeclared seed and requests; replacement due to interruption, not results."})
        print("Continuous timing replacement complete", seed, flush=True)


if __name__ == "__main__":
    main()
