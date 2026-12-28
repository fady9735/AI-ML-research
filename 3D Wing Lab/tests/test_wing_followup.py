"""Independent test problems check research validity; never research labels."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from research.focused_wing.followup.run import (
    HERE, MethodState, acquire, assess_gain, final_tests, freeze, labels,
    mesh_screen, online_search, read, settings_for, workload_rows,
)
from airfoil_ml.wing.study.protocol import atomic_json
from airfoil_ml.wing.study.solver import BudgetExceeded


class AnalyticSolver:
    """A smooth independent CL/CD test problem with a known interior optimum."""
    def __init__(self, settings, mesh, budget):
        self.settings, self.mesh, self.budget = settings, tuple(mesh), budget
        self.cache, self.history, self.cache_hits = {}, [], 0

    def run(self, design, alpha):
        key = (*design, alpha)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        self.budget.attempt()
        taper, twist = design
        cl = .1*alpha+.2+.02*twist
        cd = cl**2/(np.pi*10*.85)*(1+.3*(taper-.7)**2+.02*(twist+1.5)**2)
        cd *= 1+.001*(24/self.mesh[0]+16/self.mesh[1])
        result = {"design": list(design), "alpha_deg": alpha, "CL": cl, "CD_induced": cd,
                  "mesh_area_m2": .576, "reference_area_m2": .576}
        self.cache[key] = result
        self.history.append({"status": "success", "result": result, "elapsed_seconds": 0})
        return result

    def close(self):
        pass


def config():
    return read(HERE / "protocol.json")


def test_frozen_requests_order_and_group_splits(tmp_path):
    c = config()
    settings, frozen = freeze(tmp_path, c)
    assert len(frozen["requests"]) == 100
    assert len(frozen["schedule"]) == 140
    assert len(frozen["geometries"]) == 50
    assert freeze(tmp_path, c)[1] == frozen
    groups = {s: {g["id"] for g in frozen["geometries"] if g["split"] == s}
              for s in ("initial", "additional", "validation", "test")}
    assert list(map(len, groups.values())) == [20, 15, 7, 8]
    assert not groups["test"] & (groups["initial"] | groups["additional"] | groups["validation"])
    assert {tuple(r["methods"]) for r in frozen["schedule"] if r["request_index"] < 10}.__len__() > 1
    changed = copy.deepcopy(c)
    changed["request_seed"] += 1
    with pytest.raises(ValueError, match="changed"):
        freeze(tmp_path, changed)


def test_explicit_alpha_constrained_search_warmstarts_and_hard_caps():
    c = config()
    settings = settings_for(c)
    state = MethodState(settings, c, AnalyticSolver)
    try:
        cold = online_search(state, "direct", .45, 11)
        warm = online_search(state, "direct", .55, 11)
        for r in (cold, warm):
            assert r["status"] == "verified"
            assert r["diagnostics"]["success"]
            assert abs(r["verification"]["candidate"]["CL"]-r["target_CL"]) <= settings.lift_tolerance
            assert r["solver_calls"] == len(r["search_attempts"])+len(r["verification_attempts"])
            assert r["solver_calls"] <= c["online_call_cap"]
            assert r["best"]["design"] == pytest.approx([.7, -1.5], abs=.01)
        assert not cold["diagnostics"]["warm_started"]
        assert warm["diagnostics"]["warm_started"]
        random = online_search(state, "random_search", .5, 23)
        assert random["diagnostics"]["search_budget_exhausted"]
        assert random["solver_calls"] <= c["online_call_cap"]
    finally:
        state.close()


def test_trusted_resume_cache_is_private_and_does_not_invent_labels():
    c = config()
    settings = settings_for(c)
    one, resumed, competitor = [MethodState(settings, c, AnalyticSolver) for _ in range(3)]
    try:
        first = online_search(one, "baseline", .5, 11)
        resumed.restore(first)
        repeated = online_search(resumed, "baseline", .5, 11)
        independent = online_search(competitor, "baseline", .5, 11)
        assert repeated["solver_calls"] == 0
        assert independent["solver_calls"] == first["solver_calls"] > 0
    finally:
        for s in (one, resumed, competitor):
            s.close()


def test_training_acquisition_excludes_heldout_labels_and_final_models_freeze(tmp_path):
    c = config()
    settings, frozen = freeze(tmp_path, c)
    mesh_screen(tmp_path, c, settings, AnalyticSolver)
    uniform = labels(tmp_path, c, settings, frozen, "uniform", AnalyticSolver)
    with pytest.raises(ValueError, match="both models"):
        final_tests(tmp_path, settings, frozen)
    targeted = labels(tmp_path, c, settings, frozen, "targeted", AnalyticSolver)
    for r in (uniform, targeted):
        assert r["training_geometries"] == 35
        assert r["total_geometries"] == 50
        assert r["solver_calls"] <= c["training_call_cap"]
        assert r["validation_gate_passed"]
    final_tests(tmp_path, settings, frozen)
    assert not read(tmp_path/"training"/"targeted"/"final-test.json")["refitted_after_test"]
    acquired = [read(p) for p in sorted((tmp_path/"training"/"targeted"/"acquisition").glob("*.json"))]
    heldout = {g["id"] for g in frozen["geometries"] if g["split"] in ("test", "validation")}
    assert all(not heldout & set(r["training_ids"]) and not r["uses_heldout_labels"] for r in acquired)
    test_record = read(tmp_path/"training"/"uniform"/"labels"/"wing-0049.json")
    with pytest.raises(ValueError, match="training labels only"):
        acquire(settings, c, frozen, [test_record], 0)


def test_mesh_sensitivity_does_not_convert_feasibility_into_gain_claim():
    c = config()
    rows = [{"baseline": {"CD_induced": .010*scale}, "candidate": {"CD_induced": .0099*scale}}
            for scale in (1.02, 1.01, 1.002, 1)]
    # Common absolute mesh bias cancels in a paired relative improvement.
    r = assess_gain(c, rows)
    assert r["gain_resolved_by_screen"]
    flat = [{"baseline": {"CD_induced": .01}, "candidate": {"CD_induced": .009999}}]*4
    assert not assess_gain(c, flat)["gain_resolved_by_screen"]
    bad = copy.deepcopy(rows)
    bad[-1]["candidate"]["CD_induced"] *= 1.1
    assert not assess_gain(c, bad)["tight_mesh_gate_passed"]
    assert not assess_gain(c, bad)["gain_resolved_by_screen"]


def test_full_workload_budget_charges_training_and_rejects_missing_quality(tmp_path):
    c = config()
    c["workload_sizes"] = [1]
    c["replicate_seeds"] = [11]
    atomic_json(tmp_path/"mesh-screen.json", {"solver_calls": 100, "elapsed_seconds": 20})
    atomic_json(tmp_path/"benchmark.json", {"model_loading_seconds": {}})
    for method in ("uniform", "targeted"):
        atomic_json(tmp_path/"training"/method/"model-selection.json",
                    {"solver_calls": 465, "generation_seconds": 50, "selection_seconds": 1,
                     "validation_gate_passed": True})
    records = [{"method": m, "replicate_seed": 11, "request_index": 0, "status": "verified",
                "solver_calls": 10, "elapsed_seconds": 2, "failed_solver_attempts": 0,
                "verification": {"candidate": {"CD_induced": .01}}} for m in
               ("baseline", "random_search", "direct", "uniform_ml", "targeted_ml")]
    rows = workload_rows(tmp_path, c, records)
    ml = next(r for r in rows if r["method"] == "uniform_ml")
    assert ml["all_in_calls"] == 575
    assert ml["all_in_seconds"] == 73
    assert not ml["within_full_cap"]
    assert ml["quality_passed"]
    records[3]["status"] = "failed"
    assert not next(r for r in workload_rows(tmp_path, c, records) if r["method"] == "uniform_ml")["quality_passed"]
