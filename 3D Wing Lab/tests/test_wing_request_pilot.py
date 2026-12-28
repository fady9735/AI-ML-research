"""Contract tests with synthetic saved outcomes; no aerodynamic solves."""
from copy import deepcopy
import json

import pytest

from research.focused_wing.request_pilot import run


def test_fresh_requests_are_deterministic_stratified_and_disjoint():
    original = [.4, .5, .6, .423, .571]
    values = run.fresh_requests(original)
    assert values == run.fresh_requests(original)
    assert sorted(int((value-.4)/.2*12) for value in values) == list(range(12))
    assert min(abs(value-old) for value in values for old in original) > 1e-8
    assert len(set(values)) == 12


def test_method_order_has_every_method_once_and_is_deterministic():
    methods = ["baseline", "direct_adjoint", "direct_fd", "uniform-81021"]
    schedule = run.ordered_schedule([.41, .53], methods, 101)
    assert schedule == run.ordered_schedule([.41, .53], methods, 101)
    assert all(sorted(item["methods"]) == sorted(methods) for item in schedule)
    assert schedule != run.ordered_schedule([.41, .53], methods, 102)


@pytest.mark.parametrize("filename", ["source.py", "model.joblib"])
def test_frozen_source_and_model_drift_rejected(tmp_path, filename):
    path = tmp_path / filename
    path.write_bytes(b"unchanged")
    expected = {filename: run.sha(path)}
    run.assert_hashes(tmp_path, expected)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        run.assert_hashes(tmp_path, expected)


def test_shared_cap_prevents_a_fourth_physical_reservation():
    from airfoil_ml.wing.study.solver import BudgetExceeded
    counter = {"calls": 0}
    one = run.GlobalBudget(counter, 3, 120)
    two = run.GlobalBudget(counter, 3, 120)
    starts = []
    for budget in (one, two, one, two):
        if budget.calls >= budget.limit:
            continue
        starts.append(len(starts))  # mirrors solver's pre-journal limit check
        budget.attempt()
    assert counter["calls"] == len(starts) == 3
    assert one.calls == 2 and two.calls == 1
    with pytest.raises(BudgetExceeded):
        two.attempt()


def test_full_training_allocation_is_not_new_physical_work():
    measured = {"online_seconds": 8., "new_online_forward_starts": 20}
    bill = run.allocated_cost(measured, {"solver_calls": 450, "generation_seconds": 50., "selection_seconds": .1}, .3)
    assert bill["standalone_training_online_forward_allocation"] == 470
    assert bill["standalone_training_loading_online_seconds"] == pytest.approx(58.4)
    assert measured["new_online_forward_starts"] == 20


def test_missing_or_zero_training_bill_and_invalid_loading_rejected(tmp_path):
    method = "uniform-81021"
    directory = tmp_path / "datasets/81021/training/uniform"
    directory.mkdir(parents=True)
    selection = {"solver_calls": 450, "generation_seconds": 50., "selection_seconds": .1}
    (directory / "model-selection.json").write_text(json.dumps(selection))
    benchmark = {"training_allocations": {method: selection}, "new_model_loading_seconds": {method: .2}}
    run.validate_training_allocations(benchmark, [method], tmp_path)
    changed = deepcopy(benchmark)
    changed["training_allocations"][method]["solver_calls"] = 0
    with pytest.raises(ValueError, match="full training bill"):
        run.validate_training_allocations(changed, [method], tmp_path)
    changed = deepcopy(benchmark)
    changed["training_allocations"].pop(method)
    with pytest.raises(ValueError, match="training allocations"):
        run.validate_training_allocations(changed, [method], tmp_path)
    benchmark["new_model_loading_seconds"][method] = float("nan")
    with pytest.raises(ValueError, match="loading duration"):
        run.validate_training_allocations(benchmark, [method], tmp_path)


def fixture():
    config = json.loads((run.HERE / "protocol.json").read_text())
    config["request_count"] = 1
    methods = ["baseline", "direct_adjoint", "direct_fd", "uniform-81021"]
    frozen = {"config": config, "methods": methods, "requests": [.431], "parent_requests": [.4, .521, .6],
              "training_lift_levels": [.4, .5, .6], "provenance_sha256": "synthetic",
              "schedule": [{"seed": 101, "index": 0, "methods": methods}]}
    rows = []
    for method in methods:
        rows.append({"method": method, "replicate_seed": 101, "request_index": 0, "target_CL": .431,
                     "status": "verified", "provenance_sha256": "synthetic", "elapsed_seconds": .2,
                     "forward_calls": 1, "derivative_batches": 0, "adjoint_rhs_solves": 0,
                     "coarse_attempts": [], "fine_attempts": [{"attempt_id": method}],
                     "verification": {"design": [.7, -1.], "CL": .431, "CD_induced": .01, "mesh": [40, 24]}})
    values = {method: {"design": [.7, -1.], "CL": .431, "CD_induced": .01001, "mesh": [48, 32]} for method in methods}
    audit = [{"index": 0, "target_CL": .431, "values": values, "failures": []}]
    ledger = {"starts": {"forward": 8}, "unfinished": {}, "failures": {},
              "groups": {"benchmark-101-" + method: {"starts": {"forward": 1}} for method in methods}}
    return frozen, rows, audit, ledger, {"passed": True}


def test_new_quality_gates_are_recomputed_without_parent_grants():
    frozen, rows, audit, ledger, timing = fixture()
    good = run.evaluate(rows, audit, frozen, ledger, timing)
    assert good["methods"]["uniform-81021"]["fresh_request_gates_passed"]
    audit[0]["values"]["uniform-81021"]["CD_induced"] = .0101
    bad = run.evaluate(rows, audit, frozen, ledger, timing)
    assert not bad["methods"]["uniform-81021"]["fresh_request_gates_passed"]


def test_wrong_geometry_audit_rejected():
    frozen, rows, audit, ledger, timing = fixture()
    audit[0]["values"]["uniform-81021"]["design"] = [.8, -1.]
    with pytest.raises(ValueError, match="Audit geometry differs"):
        run.evaluate(rows, audit, frozen, ledger, timing)


def test_dropped_failure_or_missing_method_rejected():
    frozen, rows, audit, ledger, timing = fixture()
    with pytest.raises(ValueError, match="failures cannot be dropped"):
        run.evaluate(rows[:-1], audit, frozen, ledger, timing)
    audit[0]["values"].pop("uniform-81021")
    with pytest.raises(ValueError, match="every method exactly once"):
        run.evaluate(rows, audit, frozen, ledger, timing)


def test_failed_derivative_batch_retains_actual_zero_rhs_count():
    frozen, rows, audit, ledger, timing = fixture()
    failed = rows[1]
    failed.update(status="failed", derivative_batches=1, adjoint_rhs_solves=0)
    audit[0]["values"].pop("direct_adjoint")
    audit[0]["failures"].append({"method": "direct_adjoint", "error": "Derivative batch failed before RHS"})
    ledger["starts"]["derivative_batch"] = 1
    ledger["groups"]["benchmark-101-direct_adjoint"]["starts"]["derivative_batch"] = 1
    checked = run.evaluate(rows, audit, frozen, ledger, timing)
    assert checked["structural_verification_passed"]
    assert not checked["methods"]["uniform-81021"]["fresh_request_gates_passed"]
    assert checked["methods"]["direct_adjoint"]["new_derivative_batches"] == 1
    assert checked["methods"]["direct_adjoint"]["new_adjoint_rhs_starts"] == 0


def test_source_counts_and_ownership_cannot_be_swapped_between_requests():
    _, rows, _, _, _ = fixture()
    physical = [{"id": row["method"], "kind": "forward", "context": {"phase": "benchmark", "seed": 101,
                 "request_index": 0, "method": row["method"]}} for row in rows]
    assert run.verify_journal_ownership(rows, physical)
    changed = deepcopy(physical)
    changed[0]["context"]["method"] = "direct_fd"
    with pytest.raises(ValueError, match="per-request typed count"):
        run.verify_journal_ownership(rows, changed)
    with pytest.raises(ValueError, match="more than once"):
        run.verify_journal_ownership(rows, physical + physical[:1])


def test_original_or_training_lift_reuse_is_rejected():
    frozen, rows, audit, ledger, timing = fixture()
    frozen["training_lift_levels"].append(.431)
    with pytest.raises(ValueError, match="not disjoint"):
        run.evaluate(rows, audit, frozen, ledger, timing)


def test_output_guard_protects_parent_and_application_data():
    assert run.safe_output(run.DEFAULT) == run.DEFAULT.resolve()
    for path in (run.PARENT, run.ROOT / "results/model.joblib", run.ROOT / "docs", run.DEFAULT / "nested"):
        with pytest.raises(ValueError, match="separate"):
            run.safe_output(path)


def test_actual_artifact_wrapper_loads_predictor_and_rejects_provenance(tmp_path):
    import joblib
    import numpy as np
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import make_pipeline
    from airfoil_ml.wing.study.protocol import Settings
    from airfoil_ml.wing.study.training import infer
    dataset = tmp_path / "datasets/81021"
    directory = dataset / "training/uniform"
    directory.mkdir(parents=True)
    model = make_pipeline(DummyRegressor(strategy="mean"))
    model.fit(np.zeros((3, 3)), np.array([[4., -3.], [4., -3.], [4., -3.]]))
    path = directory / "model.joblib"
    joblib.dump({"model": model, "provenance_sha256": "dataset-proof"}, path)
    (directory / "model-selection.json").write_text(json.dumps({"model_sha256": run.sha(path)}))
    manifest = {"provenance_sha256": "dataset-proof", "provenance": {"campaign": "parent-proof"}}
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    frozen = {"methods": ["baseline", "uniform-81021"], "parent_provenance_sha256": "parent-proof"}
    models, _, _ = run.load_models(frozen, tmp_path)
    predicted = infer(models["uniform-81021"], Settings(), [[.6, -2.]], [.431])
    assert predicted.shape == (1, 2) and np.isfinite(predicted).all() and predicted[0, 1] > 0
    manifest["provenance_sha256"] = "wrong-proof"
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Model provenance mismatch"):
        run.load_models(frozen, tmp_path)
    manifest["provenance_sha256"] = "dataset-proof"
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Model integrity mismatch"):
        run.load_models(frozen, tmp_path)
