"""Exploratory direct baseline: optimise alpha explicitly with a CL constraint.

Added after observing early cap-limited nested-trim SLSQP results. Does not change
the predeclared main comparison. Checks its parameterisation on the same three
representative original requests, same bounds, tolerances and 120-call cap.
"""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))
os.environ.setdefault('OPENMDAO_REPORTS', '0')
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from airfoil_ml.wing.study.benchmark import verify
from airfoil_ml.wing.study.protocol import atomic_json, locked, manifest, read_settings
from airfoil_ml.wing.study.solver import Budget, BudgetExceeded, LiftEvaluator, ReusableVLM


def run(settings, target, seed):
    start = time.perf_counter()
    budget = Budget(settings.calls_per_request-settings.verification_reserve)
    solver = ReusableVLM(settings, settings.base_mesh, budget)
    history, best, diagnostics = [], None, {}
    try:
        baseline = LiftEvaluator(settings, solver).evaluate(settings.baseline, target)
        best = baseline
        low, high = settings.alpha_bounds_deg
        def evaluate(unit):
            nonlocal best
            unit = np.clip(unit, 0, 1)
            design = settings.design(unit[:2])
            alpha = float(low+unit[2]*(high-low))
            before = budget.calls
            raw = solver.run(design, alpha)
            if budget.calls > before:
                history.append(raw)
            if abs(raw['CL']-target) <= settings.lift_tolerance and raw['CD_induced'] < best['CD_induced']:
                best = {**raw, 'target_CL': target}
            return raw
        def objective(unit):
            return evaluate(unit)['CD_induced']*1e4
        def constraint(unit):
            return (evaluate(unit)['CL']-target)*10
        initial = np.r_[np.random.default_rng(seed).uniform(0, 1, 2),
                        (baseline['alpha_deg']-low)/(high-low)]
        try:
            solution = minimize(objective, initial, method='SLSQP', bounds=[(0, 1)]*3,
                                constraints=[{'type': 'eq', 'fun': constraint}],
                                options={'maxiter': 60, 'ftol': 1e-8, 'eps': 1e-4})
            diagnostics = {'success': bool(solution.success), 'message': str(solution.message)}
        except BudgetExceeded:
            diagnostics['search_budget_exhausted'] = True
        search_calls = budget.calls
        budget.limit = settings.calls_per_request
        checked = verify(settings, best['design'], target, baseline, best, budget, ReusableVLM)
        return {'kind': 'explicit_alpha_constrained_slsqp', 'target_CL': target, 'seed': seed,
                'status': 'verified' if checked['complete'] and checked['mesh_stable'] else 'verification_failed',
                'best': best, 'baseline': baseline, 'diagnostics': diagnostics, 'history': history,
                'verification': checked, 'solver_calls': budget.calls, 'search_solver_calls': search_calls,
                'verification_solver_calls': budget.calls-search_calls, 'solver_attempts': solver.history,
                'elapsed_seconds': time.perf_counter()-start}
    finally:
        solver.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT/'results/focused-wing-study')
    parser.add_argument('--config', type=Path, default=ROOT/'research/focused_wing/protocol.json')
    args = parser.parse_args()
    settings = read_settings(args.config)
    with locked(args.study), threadpool_limits(limits=1):
        frozen = manifest(settings, args.study)
        main_report = json.loads((args.study/'benchmark.json').read_text())
        ordered = sorted(range(len(frozen['requests'])), key=lambda i: frozen['requests'][i])
        indices = sorted(set([ordered[0], ordered[len(ordered)//2], ordered[-1]]))
        folder = args.study/'direct-parameterization'
        folder.mkdir(exist_ok=True)
        rows = []
        for index in indices:
            path = folder/f'{index}.json'
            if path.exists():
                record = json.loads(path.read_text())
            else:
                record = run(settings, frozen['requests'][index], settings.seeds[0]+1009*index)
                record.update(request_index=index, runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              provenance_sha256=frozen['provenance_sha256'])
                atomic_json(path, record)
            if record['runner_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
                raise ValueError('Supplemental runner changed; preserve prior output and use a new folder')
            peers = {r['method']: r for r in main_report['records'] if r['replicate_seed'] == settings.seeds[0]
                     and r['request_index'] == index}
            record['main_method_comparison'] = {m: {'status': r['status'], 'solver_calls': r['solver_calls'],
                     'elapsed_seconds': r['elapsed_seconds'],
                     'CD_induced': r.get('verification', {}).get('comparison_CD_induced')} for m, r in peers.items()}
            rows.append(record)
            print('Explicit-alpha direct check', index, record['status'], record['solver_calls'], flush=True)
        atomic_json(args.study/'direct-parameterization-check.json', {'rows': rows,
                    'additional_solver_calls': sum(r['solver_calls'] for r in rows),
                    'additional_seconds': sum(r['elapsed_seconds'] for r in rows),
                    'classification': 'Exploratory after inspecting early nested-trim results, not predeclared or a replacement for the main comparison.',
                    'limitations': ['Three requests, one search seed, finite-difference gradients.',
                                    'Different execution period; timing is diagnostic, not a controlled new five-seed comparison.']})


if __name__ == '__main__':
    main()
