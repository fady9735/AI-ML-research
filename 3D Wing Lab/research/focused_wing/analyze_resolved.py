"""Paired descriptive analysis of the completed, frozen wing experiment.

No solver, model fitting or canonical output is changed. The crossed bootstrap
resamples optimiser seeds and training datasets as two independent axes; the
same direct outcome remains shared across datasets for a selected seed.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "results/focused-wing-resolved-serial"
DEFAULT_OUTPUT = ROOT / "results/focused-wing-paired-analysis"
DEFAULT_REPORT = ROOT / "docs/focused-wing-paired-analysis.md"
FAMILIES = ("uniform", "targeted")
DIRECTS = ("direct_adjoint", "direct_fd")
SCOPES = ("excluding_common_resolution", "with_common_resolution")
INPUT_FILES = ("manifest.json", "completion.json", "verification.json",
               "workload-summary.json", "accounting.json", "resolution.json", "audit.json")
METRICS = ("time_ratio", "time_difference_seconds", "forward_ratio", "forward_difference")


def read(path):
    return json.loads(Path(path).read_text())


def validate_inputs(inputs):
    """Fail closed on incomplete, duplicated, unpaired or inconsistent rows."""
    manifest, completion, verification, summary, accounting, resolution = (
        inputs[name] for name in ("manifest.json", "completion.json", "verification.json",
                                  "workload-summary.json", "accounting.json", "resolution.json"))
    for flag in ("timing_valid", "verification_passed", "timing_controller_complete"):
        if completion.get(flag) is not True:
            raise ValueError(f"Completion requires {flag}=True")
    if completion.get("status") != "complete" or verification.get("passed") is not True:
        raise ValueError("A verified, completed campaign is required")
    if verification.get("clock_validity_passed") is not True or summary.get("timing_valid") is not True:
        raise ValueError("Published journal-based timing checks must pass")
    if completion.get("provenance_sha256") != manifest.get("provenance_sha256"):
        raise ValueError("Completion/manifest provenance mismatch")
    if not manifest.get("provenance_sha256"):
        raise ValueError("Missing source provenance")
    for flag in ("prior_journal_proofs_match", "physical_attempt_ids_unique_across_scopes", "journal_roots_disjoint"):
        if accounting.get(flag) is not True:
            raise ValueError(f"Published accounting requires {flag}=True")
    if any(accounting["campaign"].get("unfinished", {}).values()):
        raise ValueError("Canonical campaign has unfinished work")
    if resolution.get("passed") is not True:
        raise ValueError("Resolution screen failed")
    config = manifest["provenance"]["config"]
    seeds, datasets, sizes = (config[k] for k in ("optimiser_seeds", "training_seeds", "workload_sizes"))
    if len(seeds) != 5 or len(set(seeds)) != 5 or len(datasets) != 3 or len(set(datasets)) != 3:
        raise ValueError("Expected five optimiser seeds and three distinct training datasets")
    if sizes != [1, 5, 10, 25, 50, 100] or len(manifest["requests"]) != 100:
        raise ValueError("Expected all six frozen prefixes and 100 requests")
    methods = {"baseline", *DIRECTS, *(f"{f}-{d}" for f in FAMILIES for d in datasets)}
    if set(manifest["methods"]) != methods or len(manifest["methods"]) != 9:
        raise ValueError("Missing or unexpected frozen models/competitors")
    expected = {(s, m, n) for s in seeds for m in methods for n in sizes}
    indexed = {}
    for row in summary["records"]:
        key = (row["optimiser_seed"], row["method"], row["requests"])
        if key in indexed:
            raise ValueError(f"Duplicate workload row: {key}")
        indexed[key] = row
        for scope in SCOPES:
            for prefix in ("seconds", "forward_calls"):
                value = row[f"{prefix}_{scope}"]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid positive cost in {key}")
        for field in ("upfront_seconds", "online_seconds", "training_forward_calls"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid upfront/online cost in {key}")
        if not math.isclose(row["seconds_excluding_common_resolution"],
                            row["upfront_seconds"] + row["online_seconds"], rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError(f"Missing upfront time in {key}")
        if row["training_forward_calls"] > row["forward_calls_excluding_common_resolution"]:
            raise ValueError(f"Missing training forward calls in {key}")
        if not math.isclose(row["seconds_with_common_resolution"] - row["seconds_excluding_common_resolution"],
                            resolution["elapsed_seconds"], rel_tol=1e-12, abs_tol=1e-8):
            raise ValueError(f"Inconsistent common resolution seconds in {key}")
        if row["forward_calls_with_common_resolution"] - row["forward_calls_excluding_common_resolution"] != resolution["forward_calls"]:
            raise ValueError(f"Inconsistent common resolution forward count in {key}")
        if type(row["required_gates_passed"]) is not bool:
            raise ValueError(f"Missing explicit gate result in {key}")
        if row["method"] in DIRECTS and (row["upfront_seconds"] != 0 or row["training_forward_calls"] != 0):
            raise ValueError("Direct comparison must not contain model training")
    if set(indexed) != expected or len(indexed) != 270:
        raise ValueError("Incomplete or unexpected 270-row paired workload coverage")
    for family in FAMILIES:
        for n in sizes:
            if sum(m.startswith(family + "-") and size == n for _, m, size in indexed) != 15:
                raise ValueError("Missing one of the 15 seed/dataset comparisons")
    # These published flags are checked; this inexpensive analysis does not
    # reread every journal or rerun physical provenance verification.
    return config, indexed


def paired_matrices(indexed, seeds, datasets, family, requests, direct, scope):
    """Rows are seeds, columns datasets; directs are paired by seed/prefix."""
    values = {name: np.empty((len(seeds), len(datasets))) for name in METRICS}
    gates = np.empty((len(seeds), len(datasets)), dtype=bool)
    for i, seed in enumerate(seeds):
        comparator = indexed[seed, direct, requests]
        for j, dataset in enumerate(datasets):
            model = indexed[seed, f"{family}-{dataset}", requests]
            t, dt = model[f"seconds_{scope}"], comparator[f"seconds_{scope}"]
            f, df = model[f"forward_calls_{scope}"], comparator[f"forward_calls_{scope}"]
            values["time_ratio"][i, j] = t / dt
            values["time_difference_seconds"][i, j] = t - dt
            values["forward_ratio"][i, j] = f / df
            values["forward_difference"][i, j] = f - df
            gates[i, j] = model["required_gates_passed"]
    return values, gates


def crossed_indices(seed_count, dataset_count, draws, random_seed):
    if draws < 100 or seed_count < 1 or dataset_count < 1:
        raise ValueError("Use at least 100 bootstrap draws and nonempty axes")
    rng = np.random.default_rng(random_seed)
    return (rng.integers(seed_count, size=(draws, seed_count)),
            rng.integers(dataset_count, size=(draws, dataset_count)))


def bootstrap_means(matrix, seed_indices, dataset_indices):
    """Select entire crossed rows/columns, never resample 15 cells as IID."""
    return matrix[seed_indices[:, :, None], dataset_indices[:, None, :]].mean(axis=(1, 2))


def descriptive(matrix, seed_indices, dataset_indices):
    replicates = bootstrap_means(matrix, seed_indices, dataset_indices)
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"mean": float(matrix.mean()), "observed_minimum": float(matrix.min()),
            "observed_maximum": float(matrix.max()),
            "exploratory_percentile_95_interval": [float(low), float(high)]}


def analyze(indexed, config, draws=10000, random_seed=104729):
    seeds, datasets = config["optimiser_seeds"], config["training_seeds"]
    seed_indices, dataset_indices = crossed_indices(len(seeds), len(datasets), draws, random_seed)
    family_rows, individual_rows, pairs = [], [], []
    for family in FAMILIES:
        for requests in config["workload_sizes"]:
            for direct in DIRECTS:
                for scope in SCOPES:
                    values, gates = paired_matrices(indexed, seeds, datasets, family, requests, direct, scope)
                    row = {"family": family, "requests": requests, "direct": direct, "cost_scope": scope,
                           "paired_comparisons": gates.size, "all_gates_passes": int(gates.sum()),
                           "raw_time_wins": int((values["time_ratio"] < 1).sum()),
                           "qualified_time_wins": int(((values["time_ratio"] < 1) & gates).sum()),
                           "raw_forward_wins": int((values["forward_ratio"] < 1).sum()),
                           "qualified_forward_wins": int(((values["forward_ratio"] < 1) & gates).sum()),
                           "statistics": {name: descriptive(v, seed_indices, dataset_indices) for name, v in values.items()}}
                    family_rows.append(row)
                    for j, dataset in enumerate(datasets):
                        # Individual-model summaries describe five paired seeds,
                        # rather than pretending a fixed model has three datasets.
                        individual_rows.append({"method": f"{family}-{dataset}", "requests": requests,
                            "direct": direct, "cost_scope": scope, "paired_seeds": len(seeds),
                            "all_gates_passes": int(gates[:, j].sum()),
                            "observed_statistics": {name: {"mean": float(v[:, j].mean()),
                                "minimum": float(v[:, j].min()), "maximum": float(v[:, j].max())}
                                for name, v in values.items()}})
                        for i, seed in enumerate(seeds):
                            model, comparator = indexed[seed, f"{family}-{dataset}", requests], indexed[seed, direct, requests]
                            pairs.append({"family": family, "method": f"{family}-{dataset}",
                                "training_seed": dataset, "optimiser_seed": seed, "requests": requests,
                                "direct": direct, "cost_scope": scope, "required_gates_passed": bool(gates[i, j]),
                                "recorded_upfront_seconds": model["upfront_seconds"],
                                "training_forward_calls": model["training_forward_calls"],
                                "model_seconds": model[f"seconds_{scope}"], "direct_seconds": comparator[f"seconds_{scope}"],
                                "model_forward_calls": model[f"forward_calls_{scope}"],
                                "direct_forward_calls": comparator[f"forward_calls_{scope}"],
                                **{name: float(v[i, j]) for name, v in values.items()}})
    return {"family_comparisons": family_rows, "individual_model_comparisons": individual_rows,
            "paired_rows": pairs, "bootstrap": {"draws": draws, "random_seed": random_seed,
                "statistic": "Arithmetic mean of paired ratios/differences, not a ratio of pooled totals.",
                "scheme": "Independent resampling of optimiser-seed and training-dataset axes with replacement; shared direct outcomes remain paired by seed.",
                "interval": "Exploratory 2.5/97.5 percentile interval of crossed-axis bootstrap means.",
                "limitations": "Five optimiser seeds and three datasets; not 15 independent experiments, a significance proof, or physical uncertainty. The same resampling indices are used across metrics/prefixes/comparators."}}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(result, output):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"uniform": "#246ca4", "targeted": "#db772c"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    for column, scope in enumerate(SCOPES):
        for row_index, metric in enumerate(("time_ratio", "forward_ratio")):
            ax = axes[row_index, column]
            for family in FAMILIES:
                for direct in DIRECTS:
                    rows = [r for r in result["family_comparisons"] if r["family"] == family and
                            r["direct"] == direct and r["cost_scope"] == scope]
                    x = [r["requests"] for r in rows]
                    stats = [r["statistics"][metric] for r in rows]
                    ax.plot(x, [s["mean"] for s in stats], marker="o", markersize=3,
                            color=colors[family], linestyle="-" if direct == "direct_adjoint" else "--",
                            label=f"{family.title()} / {'analytic direct' if direct == 'direct_adjoint' else 'finite-difference direct'}")
                    ax.fill_between(x, [s["exploratory_percentile_95_interval"][0] for s in stats],
                                    [s["exploratory_percentile_95_interval"][1] for s in stats],
                                    color=colors[family], alpha=.09)
            ax.axhline(1, color="#555", linewidth=1)
            ax.set(xscale="log", yscale="log", xlabel="Requests in tested prefix",
                   ylabel="Mean paired time ratio" if metric == "time_ratio" else "Mean paired forward-attempt ratio",
                   title=("Recorded workload costs" if column == 0 else "Workload + common calibration") +
                         (" — elapsed time" if row_index == 0 else " — forward attempts"))
            ax.set_xticks([1, 5, 10, 25, 50, 100], labels=["1", "5", "10", "25", "50", "100"])
            ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Paired descriptive cost analysis — quality gates evaluated separately", fontsize=13)
    fig.supxlabel("Shading: exploratory crossed-axis 95% percentile intervals; small sample (5 seeds × 3 datasets).\nRatios below one alone do not qualify a result. Audit covers first seed only; supplemental costs remain separate.", fontsize=9)
    fig.savefig(output / "paired-cost-uncertainty.png", dpi=180)
    plt.close(fig)


def both_direct_wins(result, family, requests, metric):
    """Count matched pairs that beat both directs without collapsing pairing."""
    rows = [r for r in result["paired_rows"] if r["family"] == family and r["requests"] == requests
            and r["cost_scope"] == SCOPES[0]]
    by_pair = {}
    for row in rows:
        key = (row["optimiser_seed"], row["training_seed"])
        by_pair.setdefault(key, []).append(row)
    return sum(len(pair) == 2 and all(r[metric] < 1 and r["required_gates_passed"] for r in pair)
               for pair in by_pair.values())


def report(result, inputs, output):
    lines = ["# Paired cost and uncertainty analysis", "",
        "This follow-on analyzes the completed frozen wing study without running solvers or refitting models. It verifies published completion/timing/accounting flags and all 270 unique workload summaries; it does not repeat the underlying full journal audit.", "",
        "## Method", "", result["bootstrap"]["scheme"], "", result["bootstrap"]["statistic"], "",
        f"There are {result['bootstrap']['draws']:,} draws, fixed random seed {result['bootstrap']['random_seed']}. Intervals are exploratory percentile intervals of mean cost statistics. Five optimiser seeds and three datasets provide limited resampling support; these are not significance tests, bounds on physical accuracy or 15 independent experiments.", "",
        "Recorded upfront generation (including validation/test labels and acquisition), fitting/selection and loading are included in each model comparison. Final holdout scoring and bookkeeping outside recorded timers are excluded. Both calibration-inclusive and calibration-exclusive costs are reported. Audit, interrupted/recovery work, controls and historical bounds are separately disclosed, never arbitrarily allocated to individual models. Forward attempts, derivative batches and nested adjoint-RHS starts remain different units.", "",
        "## Full 100-request comparisons", "",
        "Ratios below one favor the surrogate. Each row contains 15 paired seed/dataset comparisons. Means are descriptive; gates and wins are reported separately.", "",
        "| Family / comparator / scope | Mean time ratio [exploratory 95% interval] | Observed time range | Raw / qualifying time wins | Mean forward ratio [exploratory 95% interval] | Raw / qualifying forward wins | All-gate passes |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in result["family_comparisons"]:
        if row["requests"] != 100:
            continue
        t, f = row["statistics"]["time_ratio"], row["statistics"]["forward_ratio"]
        def estimate(s):
            a, b = s["exploratory_percentile_95_interval"]
            return f"{s['mean']:.4f} [{a:.4f}, {b:.4f}]"
        lines.append(f"| {row['family']} / {row['direct']} / {'with calibration' if row['cost_scope'] == SCOPES[1] else 'without calibration'} | {estimate(t)} | {t['observed_minimum']:.4f}–{t['observed_maximum']:.4f} | {row['raw_time_wins']} / {row['qualified_time_wins']} | {estimate(f)} | {row['raw_forward_wins']} / {row['qualified_forward_wins']} | {row['all_gates_passes']}/15 |")
    sizes = inputs["manifest.json"]["provenance"]["config"]["workload_sizes"]
    largest = max(sizes)
    lines += ["", f"![Paired cost uncertainty]({output.resolve() / 'paired-cost-uncertainty.png'})", "",
        "## Scope and interpretation", "",
        "The original quality/resolution gates remain unchanged. The following tested time break-even values are derived by requiring all 15 paired comparisons to beat both directs with all gates passing; they are not thresholds inferred from bootstrap means or intervals.", ""]
    for family in FAMILIES:
        qualifying = [n for n in sizes if both_direct_wins(result, family, n, "time_ratio") == 15]
        value = str(min(qualifying)) + " requests" if qualifying else "none of the tested prefixes"
        lines.append(f"- **{family.title()}**: qualifying elapsed-time break-even is **{value}**.")
    lines += ["", f"At {largest} requests, qualifying forward savings against both directs are " +
        "; ".join(f"{f}: **{both_direct_wins(result, f, largest, 'forward_ratio')}/15**" for f in FAMILIES) + ". " +
        "These counts are separate from elapsed-time wins. A lower elapsed time can coexist with more forward evaluations than analytic direct optimisation.", "",
        "Primary verification covers all five seeds at 40×24. The 48×32 audit covers the first optimiser seed only; its gate supports the comparisons but is not independent fine verification of all five seeds. Shared direct outcomes and nested workload prefixes remain dependent. These results concern this rigid-wing, incompressible induced-drag implementation, not total drag, aircraft mission performance, physical accuracy or a global optimum.", "",
        "## Separately disclosed research effort", "",
        f"Common calibration: {inputs['resolution.json']['forward_calls']:,} forward starts / {inputs['resolution.json']['elapsed_seconds']:.1f} recorded seconds. Supplemental audit: {inputs['audit.json']['forward_calls']:,} forward starts / {inputs['audit.json']['elapsed_seconds']:.1f} recorded seconds.", "",
        f"Canonical typed physical starts: `{inputs['accounting.json']['campaign']['starts']}`. Canonical plus documented supplemental starts: `{inputs['accounting.json']['campaign_and_documented_development_starts']}`. Disjoint prior/controls/interrupted-block counts and historical bounded accounting are retained in `analysis.json`; they are not summed as interchangeable calls or inserted into per-model timings.", "",
        "## Reproduction", "", "Run from the 3D Wing Lab folder:", "",
        "```sh", ".venv/bin/python -m research.focused_wing.analyze_resolved", "```", "",
        "Outputs: `analysis.json` (family intervals, separate individual-model statistics and input hashes), `paired-costs.csv` (every paired comparison), `family-statistics.csv` and `paired-cost-uncertainty.png`. The original experiment, Word report and installed application models are unchanged."]
    return "\n".join(lines) + "\n"


def protect_outputs(source, output, report_path, manifest):
    """Only overwrite this analysis's outputs, never a parent study/artifact."""
    protected = [source, ROOT / "docs/focused-wing-resolved-serial-results.md"]
    protected.extend(ROOT / path for path in manifest.get("preserved_artifacts", {}))
    protected.extend(ROOT / path for path in manifest["provenance"].get("code", {}))
    for path in protected:
        path = path.resolve()
        if output == path or path in output.parents or output in path.parents:
            raise ValueError("Analysis outputs overlap a frozen or preserved path")
        if report_path == path or path in report_path.parents:
            raise ValueError("Report would overwrite a frozen or preserved path")
    # Existing directories other than our designated analysis folder may
    # contain unlisted prior journals, Word files or unrelated user outputs.
    if output.exists() and output != DEFAULT_OUTPUT.resolve():
        raise ValueError("Choose a new analysis output folder or the designated paired-analysis folder")
    if report_path.suffix.lower() != ".md" or (report_path != DEFAULT_REPORT.resolve() and output not in report_path.parents):
        raise ValueError("Report must use the new paired-analysis Markdown path or reside inside its output folder")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=104729)
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.output.resolve()
    inputs = {name: read(source / name) for name in INPUT_FILES}
    protect_outputs(source, output, args.report.resolve(), inputs["manifest.json"])
    config, indexed = validate_inputs(inputs)
    result = analyze(indexed, config, args.draws, args.seed)
    pairs = result["paired_rows"]
    result.update({"source_provenance_sha256": inputs["manifest.json"]["provenance_sha256"],
        "input_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in INPUT_FILES},
        "cost_scope": {"calibration": {k: inputs["resolution.json"][k] for k in ("forward_calls", "elapsed_seconds")},
            "supplemental_audit": {k: inputs["audit.json"][k] for k in ("forward_calls", "elapsed_seconds", "note")},
            "accounting": inputs["accounting.json"],
            "warning": "Supplemental audit/recovery/development/history is not an invented per-model upfront cost."},
        "published_verification_passed": True,
        "analysis_provenance": {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256((ROOT / "tests/test_wing_paired_analysis.py").read_bytes()).hexdigest(),
            "numpy_version": np.__version__},
        "interpretation": "Raw paired cost estimates are separate from original aerodynamic/resolution gates; bootstrap intervals do not replace the original all-comparison criterion."})
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_csv(output / "paired-costs.csv", pairs)
    flat = []
    for row in result["family_comparisons"]:
        record = {k: v for k, v in row.items() if k != "statistics"}
        for metric, stats in row["statistics"].items():
            record.update({f"{metric}_{k}": v for k, v in stats.items() if k != "exploratory_percentile_95_interval"})
            record[f"{metric}_interval_low"], record[f"{metric}_interval_high"] = stats["exploratory_percentile_95_interval"]
        flat.append(record)
    write_csv(output / "family-statistics.csv", flat)
    figure(result, output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report(result, inputs, output))
    print(json.dumps({"family_summaries": len(flat), "individual_model_summaries": len(result["individual_model_comparisons"]),
                      "paired_rows": len(pairs), "draws": args.draws, "output": str(output), "report": str(args.report)}))


if __name__ == "__main__":
    main()
