"""Derivative correctness and durable counting, independently checked."""
import json
from pathlib import Path
import subprocess
import sys
import gc
import weakref

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.geometry import solver_mesh
from airfoil_ml.wing.study.protocol import Settings
from airfoil_ml.wing.study.solver import Budget, BudgetExceeded, ReusableVLM
from research.focused_wing.resolved_serial.journal import Journal
from research.focused_wing.resolved_serial.solver import (
    GradientVLM, mesh_and_jacobian, _forward_only_setup,
    _forward_velocity_matrix_compute, FORWARD_EVALUATION_ROWS,
)
from research.focused_wing.resolved_serial.matching import LiftMatcher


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
    script = ("from research.focused_wing.resolved_serial.journal import Journal\nimport os\n"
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
    from research.focused_wing.resolved_serial.engine import State, search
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
    from research.focused_wing.resolved_serial.reporting import summaries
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


def test_forward_only_values_match_and_derivative_storage_is_released(tmp_path):
    settings = Settings()
    with threadpool_limits(limits=1):
        lean = GradientVLM(settings, (8,4), Budget(20), Journal(tmp_path/"lean"), derivative_limit=0)
        full = GradientVLM(settings, (8,4), Budget(20), Journal(tmp_path/"full"))
        try:
            for design, alpha in (((.6,-2),4), ((.3,1.45),2.6), ((.884,-3.268),6)):
                a,b = lean.run(design,alpha), full.run(design,alpha)
                for field in ("CL", "CD_induced", "mesh_area_m2"):
                    assert a[field] == pytest.approx(b[field], rel=1e-12)
            def metadata_bytes(solver):
                seen, total = set(), 0
                for c in solver.problem.model.system_iter(recurse=True,include_self=True):
                    for mapping in (getattr(c,"_declared_partials_patterns",{}),getattr(c,"_subjacs_info",{})):
                        for m in mapping.values():
                            for value in m.values():
                                if isinstance(value,np.ndarray) and id(value) not in seen:
                                    seen.add(id(value));total+=value.nbytes
                return total
            assert metadata_bytes(lean) < .01*metadata_bytes(full)
            assert lean.problem.model.point.aero_states._orig_mode == "fwd"
            assert "rev" not in lean.problem.model.point.aero_states._transfers
            assert full.problem.model.point.aero_states._orig_mode == "rev"
            assert "rev" in full.problem.model.point.aero_states._transfers
            from openaerostruct.aerodynamics.eval_mtx import EvalVelMtx
            for name in ("mtx_assy", "mtx_assy_forces"):
                lean_component = getattr(lean.problem.model.point.aero_states, name)
                full_component = getattr(full.problem.model.point.aero_states, name)
                # Forward arithmetic and the AD setup stay the installed OAS methods.
                assert lean_component.compute.__func__ is _forward_velocity_matrix_compute
                assert full_component.compute.__func__ is EvalVelMtx.compute
                assert full_component.setup.__func__ is EvalVelMtx.setup
            with pytest.raises(ValueError, match="disabled"):
                lean.derivatives((.6,-2),4)
            assert lean.journal.counts.get("derivative_batch",0) == 0
            assert lean.journal.counts["forward"] == 3
        finally:
            lean.close();full.close()


@pytest.mark.parametrize("symmetry,groundplane,right_wing", [
    (False, False, False), (True, False, False), (True, False, True),
    (True, True, False), (True, True, True),
])
@pytest.mark.parametrize("count", [64,65,129])
def test_forward_velocity_matrix_adapter_preserves_oas_io_and_arithmetic(symmetry, groundplane, right_wing, count):
    import openmdao.api as om
    from openaerostruct.aerodynamics.eval_mtx import EvalVelMtx

    mesh = solver_mesh(Settings().wing(.6, -2), 4, 3)
    if right_wing:
        mesh = mesh[:,::-1].copy()
        mesh[:,:,1] *= -1
    surface = {"name": "wing", "mesh": mesh, "symmetry": symmetry, "groundplane": groundplane}
    problems = []
    try:
        for forward_only in (False, True):
            group = om.Group()
            if forward_only:
                _forward_only_setup(group)
            component = EvalVelMtx(surfaces=[surface], eval_name="force_pts", num_eval_points=count)
            group.add_subsystem("matrix", component)
            problem = om.Problem(model=group, reports=False)
            problems.append(problem)
            problem.setup(derivatives=not forward_only)
            # Use finite, non-degenerate vectors; both run the same OAS compute.
            shape = (count, 2*mesh.shape[0] if groundplane else mesh.shape[0],
                     2*mesh.shape[1]-1 if symmetry else mesh.shape[1], 3)
            vectors = np.random.default_rng(19).normal(size=shape)+3
            problem.set_val("matrix.wing_force_pts_vectors", vectors)
            problem.set_val("matrix.alpha", 4)
            problem.run_model()
        for io in ("input", "output"):
            before = problems[0].model.matrix.get_io_metadata(iotypes=io, metadata_keys=["shape", "units", "tags"])
            after = problems[1].model.matrix.get_io_metadata(iotypes=io, metadata_keys=["shape", "units", "tags"])
            assert before == after
        np.testing.assert_allclose(problems[0].get_val("matrix.wing_force_pts_vel_mtx"),
                                   problems[1].get_val("matrix.wing_force_pts_vel_mtx"),
                                   rtol=1e-13, atol=1e-15)
        # A second execution verifies scalar reset and array setter semantics,
        # including augmented assignment and right-wing span reversal.
        for problem in problems:
            problem.set_val("matrix.alpha", 6)
            problem.run_model()
        np.testing.assert_allclose(problems[0].get_val("matrix.wing_force_pts_vel_mtx"),
                                   problems[1].get_val("matrix.wing_force_pts_vel_mtx"),
                                   rtol=1e-13, atol=1e-15)
    finally:
        for problem in problems:
            problem.cleanup()


def test_failed_input_mutation_cannot_leave_an_incorrect_cached_live_state(tmp_path,monkeypatch):
    with threadpool_limits(limits=1):
        solver = GradientVLM(Settings(),(8,4),Budget(20),Journal(tmp_path))
        try:
            point=((.6,-2),4)
            solver.run(*point)
            expected=solver.derivatives(*point)
            solver.gradient_cache.clear()
            original=solver.problem.run_model
            def fail():raise RuntimeError("Injected after inputs change")
            monkeypatch.setattr(solver.problem,"run_model",fail)
            with pytest.raises(RuntimeError):solver.run((.8,-3),5)
            monkeypatch.setattr(solver.problem,"run_model",original)
            solver.run(*point) # scalar cache does not establish a live state
            result=solver.derivatives(*point)
            assert result == pytest.approx(expected)
            assert solver.current_key == (*point[0],point[1])
            assert solver.journal.counts["forward"] == 3
        finally:solver.close()


def test_lazy_suspend_preserves_private_cache_and_restores_exact_ad_live_state(tmp_path):
    with threadpool_limits(limits=1):
        solver = GradientVLM(Settings(), (8,4), Budget(20), Journal(tmp_path), lazy=True)
        try:
            assert solver.problem is None
            point = ((.6,-2),4.)
            expected = solver.run(*point)
            derivative = solver.derivatives(*point)
            assert solver.problem is not None
            solver.suspend()
            solver.suspend()  # lifecycle calls are idempotent
            assert solver.problem is None
            assert solver.current_key is None
            assert solver.run(*point) is expected
            assert solver.derivatives(*point) is derivative
            assert solver.problem is None  # cached scalars/gradients need no arrays
            assert solver.budget.calls == 1
            solver.gradient_cache.clear()
            restored = solver.derivatives(*point)
            assert restored == pytest.approx(derivative, rel=1e-12)
            assert solver.current_key == (*point[0],point[1])
            assert solver.cache[solver.current_key]["CL"] == pytest.approx(expected["CL"], rel=1e-12)
            assert solver.budget.calls == solver.journal.counts["forward"] == 2
            assert len(solver.history) == 2
            assert solver.derivative_calls == solver.journal.counts["derivative_batch"] == 2
            assert solver.adjoint_solves == solver.journal.counts["adjoint_rhs"] == 4
            assert not solver.journal.unfinished()
        finally:
            solver.close()
        assert solver.problem is None


def test_lazy_setup_failure_is_durably_counted_as_a_forward_attempt(tmp_path, monkeypatch):
    import research.focused_wing.resolved_serial.solver as module
    solver = GradientVLM(Settings(), (8,4), Budget(1), Journal(tmp_path), lazy=True)
    def fail(*args, **kwargs):
        raise MemoryError("Injected problem setup failure")
    monkeypatch.setattr(module, "make_problem", fail)
    with pytest.raises(MemoryError):
        solver.run((.6,-2),4)
    assert solver.problem is None
    assert solver.budget.calls == solver.journal.counts["forward"] == 1
    assert solver.history[0]["status"] == "failure"
    assert solver.journal.records()[0]["outcome"]["status"] == "failure"
    assert not solver.journal.unfinished()
    with pytest.raises(BudgetExceeded):
        solver.run((.7,-2),4)
    solver.close()


def test_suspend_releases_the_numerical_graph(tmp_path):
    solver = GradientVLM(Settings(), (8,4), Budget(1), Journal(tmp_path), derivative_limit=0)
    problem, root, component = (weakref.ref(solver.problem), weakref.ref(solver.problem.model),
                               weakref.ref(solver.problem.model.point.aero_states.mtx_assy))
    solver.suspend()
    gc.collect()
    assert problem() is None
    assert root() is None
    assert component() is None
    assert solver.problem is None
    assert FORWARD_EVALUATION_ROWS == 64


@pytest.mark.parametrize("symmetry,groundplane", [(False,False), (True,False), (True,True)])
def test_forward_get_vectors_setup_keeps_original_interface_and_compute(symmetry, groundplane):
    import openmdao.api as om
    from openaerostruct.aerodynamics.get_vectors import GetVectors
    mesh = solver_mesh(Settings().wing(.6,-2),4,3)
    surface = dict(name="wing", mesh=mesh, symmetry=symmetry, groundplane=groundplane)
    problems = []
    try:
        for forward_only in (False,True):
            group = om.Group()
            if forward_only:
                _forward_only_setup(group)
            group.add_subsystem("vectors", GetVectors(surfaces=[surface],eval_name="force_pts",num_eval_points=65))
            problem = om.Problem(model=group,reports=False)
            problems.append(problem)
            problem.setup(derivatives=not forward_only)
            shape = (2*mesh.shape[0] if groundplane else mesh.shape[0],
                     2*mesh.shape[1]-1 if symmetry else mesh.shape[1],3)
            problem.set_val("vectors.wing_vortex_mesh",np.random.default_rng(7).normal(size=shape))
            problem.set_val("vectors.force_pts",np.random.default_rng(8).normal(size=(65,3)))
            problem.run_model()
            assert problem.model.vectors.compute.__func__ is GetVectors.compute
        for io in ("input","output"):
            assert problems[0].model.vectors.get_io_metadata(iotypes=io,metadata_keys=["shape","units","tags"]) == problems[1].model.vectors.get_io_metadata(iotypes=io,metadata_keys=["shape","units","tags"])
        np.testing.assert_array_equal(problems[0].get_val("vectors.wing_force_pts_vectors"),
                                      problems[1].get_val("vectors.wing_force_pts_vectors"))
    finally:
        for problem in problems:
            problem.cleanup()
