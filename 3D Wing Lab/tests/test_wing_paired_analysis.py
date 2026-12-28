"""Pairing, coverage and statistical controls without running aerodynamics."""
from copy import deepcopy

import numpy as np
import pytest

from research.focused_wing.analyze_resolved import (
    analyze, bootstrap_means, crossed_indices, descriptive, paired_matrices, validate_inputs,
    both_direct_wins, protect_outputs, DEFAULT_REPORT,
)


@pytest.fixture
def complete_inputs():
    seeds, datasets, sizes = [11, 23, 37, 51, 73], [81021, 81022, 81023], [1, 5, 10, 25, 50, 100]
    methods = ["baseline", "direct_adjoint", "direct_fd", *[f"{f}-{d}" for f in ("uniform", "targeted") for d in datasets]]
    config = {"optimiser_seeds": seeds, "training_seeds": datasets, "workload_sizes": sizes}
    rows = []
    for i, seed in enumerate(seeds):
        for method in methods:
            for n in sizes:
                is_ml = method.startswith(("uniform-", "targeted-"))
                upfront = 10 if is_ml else 0
                online = (i + 1) * n * (1 if is_ml else 2)
                forwards = 20 + n if is_ml else 2 * n
                rows.append({"optimiser_seed": seed, "method": method, "requests": n,
                    "upfront_seconds": upfront, "online_seconds": online, "training_forward_calls": 20 if is_ml else 0,
                    "seconds_excluding_common_resolution": upfront + online,
                    "seconds_with_common_resolution": upfront + online + 100,
                    "forward_calls_excluding_common_resolution": forwards,
                    "forward_calls_with_common_resolution": forwards + 50,
                    "required_gates_passed": method != "baseline"})
    return {"manifest.json": {"provenance_sha256": "fixed-proof", "provenance": {"config": config},
                "requests": list(range(100)), "methods": methods},
        "completion.json": {"status": "complete", "provenance_sha256": "fixed-proof",
            "timing_valid": True, "verification_passed": True, "timing_controller_complete": True},
        "verification.json": {"passed": True, "clock_validity_passed": True},
        "workload-summary.json": {"records": rows, "timing_valid": True},
        "accounting.json": {"prior_journal_proofs_match": True, "physical_attempt_ids_unique_across_scopes": True,
            "journal_roots_disjoint": True, "campaign": {"unfinished": {}}},
        "resolution.json": {"passed": True, "forward_calls": 50, "elapsed_seconds": 100}}


def test_complete_and_missing_pair_rejected(complete_inputs):
    config, indexed = validate_inputs(complete_inputs)
    assert len(indexed) == 270
    assert len(config["training_seeds"]) == 3
    complete_inputs["workload-summary.json"]["records"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        validate_inputs(complete_inputs)


def test_duplicate_not_substitute_for_missing(complete_inputs):
    rows = complete_inputs["workload-summary.json"]["records"]
    rows[-1] = deepcopy(rows[0])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_inputs(complete_inputs)


def test_missing_frozen_model_rejected(complete_inputs):
    complete_inputs["manifest.json"]["methods"].pop()
    with pytest.raises(ValueError, match="Missing or unexpected"):
        validate_inputs(complete_inputs)


@pytest.mark.parametrize("flag", ["timing_valid", "verification_passed", "timing_controller_complete"])
def test_unfinished_controller_or_invalid_campaign_rejected(complete_inputs, flag):
    complete_inputs["completion.json"][flag] = False
    with pytest.raises(ValueError, match=flag):
        validate_inputs(complete_inputs)


def test_missing_upfront_or_common_cost_rejected(complete_inputs):
    row = next(r for r in complete_inputs["workload-summary.json"]["records"] if r["method"].startswith("uniform"))
    row["seconds_excluding_common_resolution"] -= row["upfront_seconds"]
    with pytest.raises(ValueError, match="Missing upfront"):
        validate_inputs(complete_inputs)


def test_shared_direct_outcome_paired_by_seed(complete_inputs):
    config, indexed = validate_inputs(complete_inputs)
    seeds, datasets = config["optimiser_seeds"], config["training_seeds"]
    for i, seed in enumerate(seeds):
        indexed[seed, "direct_adjoint", 100]["seconds_excluding_common_resolution"] = 100 * (i + 1)
        for j, dataset in enumerate(datasets):
            indexed[seed, f"targeted-{dataset}", 100]["seconds_excluding_common_resolution"] = 100 * (i + 1) * (j + 1)
    values, gates = paired_matrices(indexed, seeds, datasets, "targeted", 100, "direct_adjoint", "excluding_common_resolution")
    np.testing.assert_array_equal(values["time_ratio"], np.tile([1., 2., 3.], (5, 1)))
    assert gates.all()


def test_crossed_draws_keep_whole_axes_not_iid_cells():
    # Repeating row 1 and column 0 twice yields only the same crossed cell,
    # whereas selecting both columns retains their shared selected row effect.
    matrix = np.array([[1., 3.], [10., 30.]])
    seeds = np.array([[1, 1], [0, 1]])
    datasets = np.array([[0, 0], [0, 1]])
    np.testing.assert_array_equal(bootstrap_means(matrix, seeds, datasets), [10., 11.])


def test_fixed_seed_reproduces_results_and_changes_resampling():
    first = crossed_indices(5, 3, 500, 104729)
    second = crossed_indices(5, 3, 500, 104729)
    different = crossed_indices(5, 3, 500, 104730)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], different[0])
    constant = descriptive(np.full((5, 3), 0.5), *first)
    assert constant == {"mean": .5, "observed_minimum": .5, "observed_maximum": .5,
                        "exploratory_percentile_95_interval": [.5, .5]}


def test_cost_wins_do_not_override_quality_gate(complete_inputs):
    config, indexed = validate_inputs(complete_inputs)
    indexed[11, "uniform-81021", 100]["required_gates_passed"] = False
    result = analyze(indexed, config, draws=100, random_seed=104729)
    assert len(result["family_comparisons"]) == 48
    assert len(result["individual_model_comparisons"]) == 144
    assert len(result["paired_rows"]) == 720
    row = next(r for r in result["family_comparisons"] if r["family"] == "uniform" and r["requests"] == 100 and
               r["direct"] == "direct_adjoint" and r["cost_scope"] == "excluding_common_resolution")
    assert row["raw_time_wins"] == 15
    assert row["qualified_time_wins"] == 14
    assert row["all_gates_passes"] == 14
    expected = np.mean([.5 + .05 / (i + 1) for i in range(5)])
    assert row["statistics"]["time_ratio"]["mean"] == pytest.approx(expected)
    assert both_direct_wins(result, "uniform", 100, "time_ratio") == 14


def test_custom_report_cannot_overwrite_source_or_preserved_file(tmp_path, complete_inputs):
    source = tmp_path / "frozen"
    source.mkdir()
    output = tmp_path / "new-analysis"
    manifest = complete_inputs["manifest.json"]
    with pytest.raises(ValueError, match="Report would overwrite"):
        protect_outputs(source, output, source / "manifest.json", manifest)
    with pytest.raises(ValueError, match="overlap"):
        protect_outputs(source, source / "new-results", DEFAULT_REPORT.resolve(), manifest)
    preserved = tmp_path / "original.docx"
    manifest["preserved_artifacts"] = {str(preserved): "hash"}
    with pytest.raises(ValueError, match="Report would overwrite"):
        protect_outputs(source, output, preserved, manifest)
    protect_outputs(source, output, output / "analysis.md", manifest)


def test_existing_unrelated_output_directory_is_protected(tmp_path, complete_inputs):
    output = tmp_path / "prior-results"
    output.mkdir()
    with pytest.raises(ValueError, match="Choose a new"):
        protect_outputs(tmp_path / "source", output, output / "analysis.md", complete_inputs["manifest.json"])
