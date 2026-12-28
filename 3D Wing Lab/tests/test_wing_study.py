"""Research validity tests: real VLM equivalence, leakage, budgets and gates."""
from dataclasses import replace
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from airfoil_ml.wing.analysis import Flight, WingSolver
from airfoil_ml.wing.study.benchmark import benchmark, search
from airfoil_ml.wing.study.mesh import check_mesh
from airfoil_ml.wing.study.protocol import Settings, manifest
from airfoil_ml.wing.study.reporting import paired_assessment, write_report
from airfoil_ml.wing.study.solver import Budget, BudgetExceeded, LiftEvaluator, ReusableVLM
from airfoil_ml.wing.study.training import train


class AnalyticSolver:
    """An independent smooth test problem, not a source of research labels."""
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
        cd = cl**2/(np.pi*10*.85)*(1+.2*(taper-.7)**2+.02*(twist+1.5)**2)
        cd *= 1+.001*(8/self.mesh[0]+2/self.mesh[1])
        result = {'design': list(design), 'alpha_deg': alpha, 'CL': cl, 'CD_induced': cd,
                  'mesh_area_m2': .576, 'reference_area_m2': .576}
        self.cache[key] = result
        self.history.append({'status': 'success', 'result': result, 'elapsed_seconds': 0})
        return result

    def close(self):
        pass


def small_settings():
    return Settings(base_mesh=(8, 2), check_meshes=((16, 2), (8, 4)),
                    geometry_count=12, request_count=2, seeds=(11,), calls_per_request=120)


def test_fixed_area_bounds_and_frozen_geometry_groups(tmp_path):
    settings = small_settings()
    for taper in settings.taper_bounds:
        for twist in settings.twist_bounds_deg:
            wing = settings.wing(taper, twist)
            assert wing.area == pytest.approx(.576)
            assert wing.aspect_ratio == pytest.approx(10)
            assert wing.sweep == wing.dihedral == 0
    frozen = manifest(settings, tmp_path)
    assert len(frozen['requests']) == 2
    groups = {s: {g['id'] for g in frozen['geometries'] if g['split'] == s} for s in ('train', 'validation', 'test')}
    assert all(groups.values())
    assert not groups['train'] & groups['test']
    assert manifest(settings, tmp_path) == frozen
    with pytest.raises(ValueError, match='changed'):
        manifest(replace(settings, request_count=3), tmp_path)
    for changes in ({'span_m': 0}, {'area_m2': float('nan')}, {'geometry_count': 12.5},
                    {'base_mesh': (8., 2)}, {'lift_levels': (.5, .5)},
                    {'check_meshes': ((16, 4), (8, 4))}):
        with pytest.raises(ValueError):
            replace(settings, **changes)


def test_real_reusable_vlm_matches_existing_solver_and_counts_failures(monkeypatch):
    settings = small_settings()
    budget = Budget(20)
    with threadpool_limits(limits=1):
        solver = ReusableVLM(settings, (8, 2), budget)
        try:
            for design in ((.6, -2), (.3, -4), (1, 2), (.6, -2)):
                raw = solver.run(design, 4)
                old = WingSolver(settings.wing(*design), Flight(4), 8, 2)
                try:
                    reference = old.run()
                finally:
                    old.close()
                area_ratio = reference['solver_area_m2']/settings.area_m2
                assert raw['CL'] == pytest.approx(reference['CL']*area_ratio, rel=1e-10)
                assert raw['CD_induced'] == pytest.approx(reference['CD_induced']*area_ratio, rel=1e-10)
            assert budget.calls == 3  # Restored baseline is cached.
            perturbed = solver.run((.6000001, -2), 4)
            assert budget.calls == 4
            assert perturbed['CD_induced'] != raw['CD_induced']
            def fail():
                raise np.linalg.LinAlgError('Injected solver failure')
            monkeypatch.setattr(solver.problem, 'run_model', fail)
            with pytest.raises(np.linalg.LinAlgError):
                solver.run((.7, -2), 4)
            assert budget.calls == 5
            assert solver.history[-1]['status'] == 'failure'
        finally:
            solver.close()


def test_lift_constraint_is_verified_and_budget_is_hard():
    settings = small_settings()
    budget = Budget(3)
    solver = AnalyticSolver(settings, (8, 2), budget)
    evaluator = LiftEvaluator(settings, solver)
    raw = evaluator.evaluate((.6, -2), .5)
    assert raw['CL'] == pytest.approx(.5, abs=settings.lift_tolerance)
    assert budget.calls == 3
    assert evaluator.evaluate((.6, -2), .5) == raw
    assert budget.calls == 3
    with pytest.raises(BudgetExceeded):
        evaluator.evaluate((.7, -1), .5)
    assert budget.calls == 3
    with pytest.raises(ValueError, match='Lift target'):
        evaluator.evaluate((.6, -2), .9)


def test_full_scaffold_keeps_tests_grouped_and_charges_training_per_seed(tmp_path):
    settings = small_settings()
    frozen = manifest(settings, tmp_path)
    mesh = check_mesh(settings, tmp_path, AnalyticSolver)
    assert mesh['passed']
    assert mesh['solver_calls'] == len(mesh['attempts'])
    training = train(settings, tmp_path, frozen, factory=AnalyticSolver)
    assert training['validation_gate_passed']
    assert training['solver_calls'] > 0
    assert training['failed_label_requests'] == 0
    assert train(settings, tmp_path, frozen, factory=AnalyticSolver) == training
    for group in frozen['geometries']:
        record = json.loads((tmp_path/'labels'/f"{group['id']}.json").read_text())
        assert record['group']['split'] == group['split']
        assert len(record['rows']) == len(settings.lift_levels)
    result = benchmark(settings, tmp_path, frozen, factory=AnalyticSolver)
    assert len(result['records']) == 6
    assert all(s['within_equal_cap'] for s in result['summaries'])
    ml = next(s for s in result['summaries'] if s['method'] == 'surrogate_de')
    assert ml['upfront_solver_calls'] == training['solver_calls']
    assert ml['all_in_solver_calls'] == mesh['solver_calls']+training['solver_calls']+ml['online_solver_calls']
    for record in result['records']:
        assert record['solver_calls'] <= record['online_call_allowance']
        assert record['status'] == 'verified'
        verification = record['verification']
        assert all(abs(r['CL']-r['target_CL']) <= settings.lift_tolerance for r in verification['candidate'])
    path = write_report(tmp_path, settings, frozen)
    assert path.exists() and (tmp_path/'comparison.png').exists()
    assert paired_assessment(result)['all_requests_comparable']


def test_unaffordable_ml_and_pilot_never_claim_benefit(tmp_path):
    settings = small_settings()
    result = search(settings, 'surrogate_de', .5, 11, 3, factory=AnalyticSolver)
    assert result['status'] == 'not_affordable' and result['solver_calls'] == 0
    frozen = manifest(settings, tmp_path)
    with pytest.raises(ValueError, match='mesh screen'):
        train(settings, tmp_path, frozen, factory=AnalyticSolver)
    train(settings, tmp_path, frozen, pilot=True, factory=AnalyticSolver)
    with pytest.raises(ValueError, match='Research benchmark'):
        benchmark(settings, tmp_path, frozen, factory=AnalyticSolver)
    report = benchmark(settings, tmp_path, frozen, pilot=True, factory=AnalyticSolver)
    assessment = paired_assessment(report)
    assert not assessment['claim_allowed']
    assert assessment['conditional_break_even_requests'] is None


def test_fine_mesh_disagreement_rejects_apparent_gain():
    class BiasedFineSolver(AnalyticSolver):
        def run(self, design, alpha):
            result = dict(super().run(design, alpha))
            if self.mesh != (8, 2):
                result['CD_induced'] *= 1.5
            return result
    result = search(small_settings(), 'direct_slsqp', .5, 11, 120, factory=BiasedFineSolver)
    assert result['status'] == 'verification_failed'
    assert not result['verification']['improvement_supported']
    assert result['verification']['comparison_CD_induced'] is None
