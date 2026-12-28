"""Derivative correctness and durable counting, independently checked."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.geometry import solver_mesh
from airfoil_ml.wing.study.protocol import Settings
from airfoil_ml.wing.study.solver import Budget, BudgetExceeded, ReusableVLM
from research.focused_wing.resolved.journal import Journal
from research.focused_wing.resolved.solver import GradientVLM, mesh_and_jacobian
from research.focused_wing.resolved.matching import LiftMatcher


def test_exact_geometry_and_geometry_derivatives():
    settings = Settings()
    for design in ((.6, -2), (.31, 1.5), (.95, -3.9)):
        mesh, dt, dw = mesh_and_jacobian(settings, (17, 11), *design)
        assert mesh == pytest.approx(solver_mesh(settings.wing(*design), 17, 11), abs=1e-14)
        for i, derivative in enumerate((dt, dw)):
            a, b = list(design), list(design)
            a[i] += 1e-5
            b[i] -= 1e-5
            reference = (solver_mesh(settings.wing(*a), 17, 11)-solver_mesh(settings.wing(*b), 17, 11))/2e-5
            assert derivative == pytest.approx(reference, rel=1e-6, abs=1e-10)


def test_real_solver_values_and_adjoint_derivatives_match_independent_checks(tmp_path):
    settings = Settings()
    journal, budget = Journal(tmp_path), Budget(40)
    with threadpool_limits(limits=1):
        solver = GradientVLM(settings, (8, 4), budget, journal)
        old = ReusableVLM(settings, (8, 4), Budget(40))
        try:
            point = [.6, -2, 4]
            raw = solver.run(point[:2], point[2])
            reference = old.run(point[:2], point[2])
            for field in ("CL", "CD_induced", "mesh_area_m2"):
                assert raw[field] == pytest.approx(reference[field], rel=1e-12)
            derivative = solver.derivatives(point[:2], point[2])
            assert solver.derivative_calls == 1
            assert solver.adjoint_solves == 2
            for i in range(3):
                a, b = point.copy(), point.copy()
                a[i] += 1e-5
                b[i] -= 1e-5
                va, vb = old.run(a[:2], a[2]), old.run(b[:2], b[2])
                for field in ("CL", "CD_induced"):
                    numerical = (va[field]-vb[field])/2e-5
                    assert derivative[field][i] == pytest.approx(numerical, rel=2e-5, abs=1e-9)
            solver.run((.7, -1), 5)
            # Returning a cached scalar must not use the wrong live state for AD.
            solver.run(point[:2], point[2])
            solver.gradient_cache.clear()
            second = solver.derivatives(point[:2], point[2])
            assert second == pytest.approx(derivative)
            assert not journal.unfinished()
            assert journal.counts["forward"] == budget.calls
            assert journal.counts["derivative_batch"] == 2
            assert journal.counts["adjoint_rhs"] == 4
        finally:
            solver.close()
            old.close()


def test_process_exit_cannot_erase_attempt_start(tmp_path):
    script = ("from research.focused_wing.resolved.journal import Journal\nimport os\n"
              f"j=Journal({str(tmp_path)!r})\nj.begin('forward', {{'case':'crash'}})\nos._exit(17)\n")
    result = subprocess.run([sys.executable, "-c", script], check=False, cwd=Path(__file__).parents[1])
    assert result.returncode == 17
    recovered = Journal(tmp_path)
    assert recovered.counts == {"forward": 1}
    assert len(recovered.unfinished()) == 1
    assert recovered.records()[0]["outcome"]["status"] == "unfinished"


def test_failed_forward_is_counted_and_cap_precedes_journal_reservation(tmp_path, monkeypatch):
    settings, budget = Settings(), Budget(1)
    journal = Journal(tmp_path)
    with threadpool_limits(limits=1):
        solver = GradientVLM(settings, (8, 4), budget, journal)
        try:
            def fail():
                raise np.linalg.LinAlgError("Injected failure")
            monkeypatch.setattr(solver.problem, "run_model", fail)
            with pytest.raises(np.linalg.LinAlgError):
                solver.run((.6, -2), 4)
            assert journal.records()[0]["outcome"]["status"] == "failure"
            with pytest.raises(BudgetExceeded):
                solver.run((.7, -2), 4)
            assert journal.counts["forward"] == budget.calls == 1
        finally:
            solver.close()


def test_warm_matching_survives_large_geometry_changes_without_waiving_residual(tmp_path):
    settings, budget = Settings(), Budget(100)
    with threadpool_limits(limits=1):
        solver = GradientVLM(settings, (8, 4), budget, Journal(tmp_path))
        try:
            matcher = LiftMatcher(settings, solver)
            for design, target in (((.3, 2), .4), ((1., -4), .6), ((.6, -2), .5), ((.3, -4), .4)):
                before = budget.calls
                raw = matcher.evaluate(design, target)
                assert abs(raw["CL"]-target) <= settings.lift_tolerance
                assert budget.calls-before <= settings.trim_max_calls
                assert settings.alpha_bounds_deg[0] <= raw["alpha_deg"] <= settings.alpha_bounds_deg[1]
        finally:
            solver.close()


def test_both_direct_optimisers_produce_independently_verified_bounded_candidates(tmp_path):
    from research.focused_wing.resolved.engine import State, search
    config = {"search_mesh":[8,4], "forward_cap_per_request":120, "derivative_cap_per_request":40}
    results = []
    with threadpool_limits(limits=1):
        for method in ("direct_adjoint", "direct_fd"):
            state = State(Settings(), config, [16,8], tmp_path/method, method, 11)
            try:
                r = search(state, .5, 0)
                assert r["status"] == "verified", r["diagnostics"]
                assert r["diagnostics"]["success"], r["diagnostics"]
                assert r["best"]["CD_induced"] < r["baseline"]["CD_induced"]
                assert abs(r["verification"]["CL"]-.5) <= Settings().lift_tolerance
                assert r["forward_calls"] <= 120
                assert r["derivative_batches"] <= 40
                assert r["forward_calls"] == state.journal.counts["forward"]
                assert len({a["attempt_id"] for a in r["coarse_attempts"]+r["fine_attempts"]}) == r["forward_calls"]
                assert not state.journal.unfinished()
                results.append(r)
            finally:
                state.close()
    assert results[0]["derivative_batches"] > 0
    assert results[0]["adjoint_rhs_solves"] == 2*results[0]["derivative_batches"]
    assert results[1]["derivative_batches"] == 0
    assert results[0]["verification"]["CD_induced"] == pytest.approx(results[1]["verification"]["CD_induced"], rel=1e-5)


def test_cost_gate_charges_training_and_requires_both_directs_and_quality():
    from research.focused_wing.resolved.reporting import summaries
    methods = ["baseline", "direct_adjoint", "direct_fd", "uniform-1"]
    rows = [{"replicate_seed":11, "request_index":0, "method":m, "status":"verified", "target_CL":.5,
             "verification":{"CL":.5,"CD_induced":.01}, "elapsed_seconds":t, "forward_calls":n,
             "derivative_batches":0,"adjoint_rhs_solves":0,"diagnostics":{},"failed_forward_attempts":0}
            for m,t,n in zip(methods, (1,20,10,1), (2,20,10,2))]
    config = {"optimiser_seeds":[11],"workload_sizes":[1],"quality_tolerance":.002,
              "maximum_ratio_change":.0005,"maximum_absolute_drag_change":.005,
              "forward_cap_per_request":120,"derivative_cap_per_request":40}
    audit = {"rows":[{"failures":[], "ratio_changes":dict.fromkeys(methods,0),
                     "absolute_drag_changes":dict.fromkeys(methods,0),"finest_quality":dict.fromkeys(methods,True)}]}
    training = {"uniform-1":{"generation_seconds":11, "selection_seconds":0, "solver_calls":11,
                               "timing_valid":True, "validation_gate_passed":True}}
    resolution = {"forward_calls":100,"elapsed_seconds":100}
    def ml():
        return summaries(rows, config, {"methods":methods}, training, {}, resolution, audit)[-1]
    assert not ml()["time_saving_vs_both_directs"]  # Beats AD, loses to FD after training.
    assert ml()["seconds_with_common_resolution"] == 112
    training["uniform-1"]["generation_seconds"] = 1
    assert ml()["time_saving_vs_both_directs"]
    rows[-1]["verification"]["CD_induced"] = .010021
    assert not ml()["time_saving_vs_both_directs"]  # Fast but worse than predeclared quality.
