"""Equal-cap comparisons with full upfront costs and fresh mesh verification."""
import json
import math
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .protocol import atomic_json
from .solver import Budget, BudgetExceeded, LiftEvaluator, ReusableVLM
from .training import infer, load_model

METHODS = ('direct_slsqp', 'random_search', 'surrogate_de')


def verify(settings, design, target, baseline, candidate, budget, factory):
    """Re-trim both designs on each refined mesh; do not hold alpha fixed."""
    bases, candidates = [baseline], [candidate]
    attempts, failures = [], []
    for mesh in settings.check_meshes:
        solver = None
        try:
            solver = factory(settings, mesh, budget)
            evaluator = LiftEvaluator(settings, solver)
            bases.append(evaluator.evaluate(settings.baseline, target))
            candidates.append(evaluator.evaluate(design, target))
        except Exception as error:
            failures.append({'mesh': list(mesh), 'error': f'{type(error).__name__}: {error}'})
        finally:
            if solver is not None:
                attempts.extend(solver.history)
                solver.close()
    complete = not failures and len(bases) == len(candidates) == 3
    result = {'complete': complete, 'baseline': bases, 'candidate': candidates,
              'failures': failures, 'attempts': attempts, 'mesh_stable': False,
              'improvement_supported': False, 'comparison_CD_induced': None}
    if complete:
        b, c = np.array([v['CD_induced'] for v in bases]), np.array([v['CD_induced'] for v in candidates])
        bd, cd = float(max(abs(b[1:]-b[0]))), float(max(abs(c[1:]-c[0])))
        stable = bool(bd/b[0] <= settings.mesh_relative_tolerance and cd/c[0] <= settings.mesh_relative_tolerance)
        result.update(mesh_stable=stable, numerical_change_bound=bd+cd,
                      improvement_supported=bool(stable and np.all(b > c) and b[0]-c[0] > bd+cd),
                      minimum_drag_reduction_percent=float(min(100*(1-c/b))),
                      comparison_CD_induced=float(c[-1]) if stable else None)
    return result


def search(settings, method, target, seed, allowance, model=None, factory=ReusableVLM):
    started = time.perf_counter()
    search_limit = allowance-settings.verification_reserve
    if search_limit < settings.trim_max_calls:
        return {'method': method, 'target_CL': target, 'seed': seed, 'status': 'not_affordable',
                'online_call_allowance': allowance, 'solver_calls': 0, 'elapsed_seconds': 0,
                'reason': 'Upfront labels and reserved verification leave insufficient search budget.'}
    budget = Budget(search_limit)
    solver, best, baseline = None, None, None
    history, diagnostics = [], {}
    rng = np.random.default_rng(seed)
    try:
        solver = factory(settings, settings.base_mesh, budget)
        evaluator = LiftEvaluator(settings, solver)

        def objective(unit):
            nonlocal best
            design = settings.design(np.clip(unit, 0, 1))
            before = budget.calls
            try:
                raw = evaluator.evaluate(design, target)
                history.append({'status': 'success', 'result': raw, 'new_solver_calls': budget.calls-before})
                if best is None or raw['CD_induced'] < best['CD_induced']:
                    best = raw
                return raw['CD_induced']*1e4
            except BudgetExceeded:
                raise
            except Exception as error:
                history.append({'status': 'failure', 'design': list(design),
                                'new_solver_calls': budget.calls-before, 'error': f'{type(error).__name__}: {error}'})
                return 1e6

        objective(settings.normalise(settings.baseline))
        baseline = best
        if baseline is None:
            raise ValueError('Baseline is not feasible; do not report a reference improvement')
        try:
            if method == 'direct_slsqp':
                # An independent seeded start plus the common baseline. Numerical
                # gradients use exact cache keys and a disclosed step size.
                solution = minimize(objective, rng.uniform(0, 1, 2), method='SLSQP',
                                    bounds=[(0, 1), (0, 1)],
                                    options={'maxiter': 60, 'ftol': 1e-8, 'eps': 1e-4})
                diagnostics = {'success': bool(solution.success), 'message': str(solution.message),
                               'gradient': 'finite difference, step 0.0001 in normalised variables'}
            elif method == 'random_search':
                while True:
                    objective(rng.uniform(0, 1, 2))
            elif method == 'surrogate_de':
                if model is None:
                    raise ValueError('A study-specific model is required')
                def predicted(unit):
                    design = settings.design(unit)
                    alpha, cd = infer(model, settings, [design], [target])[0]
                    if (not np.isfinite([alpha, cd]).all() or cd <= 0
                            or not settings.alpha_bounds_deg[0] <= alpha <= settings.alpha_bounds_deg[1]):
                        return 1e6
                    return cd*1e4
                solution = differential_evolution(predicted, [(0, 1), (0, 1)],
                                                  seed=seed, popsize=10, maxiter=80, tol=1e-8, polish=True)
                diagnostics = {'success': bool(solution.success), 'message': str(solution.message),
                               'surrogate_objective_evaluations': int(solution.nfev),
                               'proposed_design': list(settings.design(solution.x)),
                               'predicted_CD_induced': float(solution.fun/1e4)}
                if solution.fun < 1e6:
                    # Always verify the proposal; a prediction alone cannot win.
                    objective(solution.x)
            else:
                raise ValueError(f'Unknown method: {method}')
        except BudgetExceeded:
            diagnostics['search_budget_exhausted'] = True
        primary_calls = budget.calls
        budget.limit = allowance
        verification = verify(settings, best['design'], target, baseline, best, budget, factory)
        status = 'verified' if verification['complete'] and verification['mesh_stable'] else 'verification_failed'
        return {'method': method, 'target_CL': target, 'seed': seed, 'status': status,
                'online_call_allowance': allowance, 'search_call_cap': search_limit,
                'solver_calls': budget.calls, 'search_solver_calls': primary_calls,
                'verification_solver_calls': budget.calls-primary_calls,
                'baseline': baseline, 'best': best, 'history': history, 'diagnostics': diagnostics,
                'verification': verification, 'solver_attempts': solver.history,
                'cache_hits': solver.cache_hits, 'elapsed_seconds': time.perf_counter()-started,
                'failed_solver_attempts': sum(a['status'] == 'failure' for a in [*solver.history, *verification['attempts']])}
    except BudgetExceeded as error:
        return {'method': method, 'target_CL': target, 'seed': seed, 'status': 'budget_exhausted',
                'solver_calls': budget.calls, 'elapsed_seconds': time.perf_counter()-started,
                'error': str(error), 'history': history, 'solver_attempts': solver.history if solver else []}
    except Exception as error:
        return {'method': method, 'target_CL': target, 'seed': seed, 'status': 'failed',
                'solver_calls': budget.calls, 'elapsed_seconds': time.perf_counter()-started,
                'error': f'{type(error).__name__}: {error}', 'history': history,
                'solver_attempts': solver.history if solver else []}
    finally:
        if solver is not None:
            solver.close()


def benchmark(settings, folder, frozen, pilot=False, factory=ReusableVLM):
    mesh = json.loads((folder/'mesh-check.json').read_text()) if (folder/'mesh-check.json').exists() else None
    model_start = time.perf_counter()
    model, training = load_model(folder, frozen)
    model_load_seconds = time.perf_counter()-model_start
    if not pilot and (mesh is None or not mesh['passed'] or training['pilot'] or not training['validation_gate_passed']):
        raise ValueError('Research benchmark needs a passed mesh screen and non-pilot model passing validation. --pilot labels an exploratory run.')
    records = []
    # Deduct labels from the same total cap. Charge them once within each seed
    # replicate, never divide training cost by the number of random seeds.
    share = math.ceil(training['solver_calls']/settings.request_count)
    for replicate in settings.seeds:
        for index, target in enumerate(frozen['requests']):
            for method in METHODS:
                path = folder/'searches'/f'{replicate}-{index:03d}-{method}.json'
                if path.exists():
                    record = json.loads(path.read_text())
                else:
                    allowance = settings.calls_per_request-(share if method == 'surrogate_de' else 0)
                    record = search(settings, method, target, replicate+1009*index, allowance, model, factory)
                    record.update(replicate_seed=replicate, request_index=index, pilot=pilot,
                                  provenance_sha256=frozen['provenance_sha256'])
                    atomic_json(path, record)
                if record['provenance_sha256'] != frozen['provenance_sha256'] or record['pilot'] != pilot:
                    raise ValueError('Search provenance or pilot mode changed; use a new study folder')
                records.append(record)
    summaries = []
    setup_calls, setup_seconds = (mesh['solver_calls'], mesh['elapsed_seconds']) if mesh else (0, 0)
    for seed in settings.seeds:
        for method in METHODS:
            selected = [r for r in records if r['replicate_seed'] == seed and r['method'] == method]
            ml = method == 'surrogate_de'
            online = sum(r['solver_calls'] for r in selected)
            upfront = training['solver_calls'] if ml else 0
            verified = [r for r in selected if r['status'] == 'verified']
            summaries.append({'seed': seed, 'method': method, 'requests': len(selected),
                              'verified_requests': len(verified), 'online_solver_calls': online,
                              'upfront_solver_calls': upfront, 'common_mesh_setup_calls': setup_calls,
                              'all_in_solver_calls': setup_calls+upfront+online,
                              'equal_call_cap': setup_calls+settings.request_count*settings.calls_per_request,
                              'within_equal_cap': upfront+online <= settings.request_count*settings.calls_per_request,
                              'online_seconds': sum(r['elapsed_seconds'] for r in selected),
                              'upfront_seconds': training['generation_seconds']+training['fitting_seconds']+model_load_seconds if ml else 0,
                              'common_mesh_setup_seconds': setup_seconds,
                              'failed_solver_attempts': sum(r.get('failed_solver_attempts', sum(a['status']=='failure' for a in r.get('solver_attempts', []))) for r in selected)+(training['failed_solver_attempts'] if ml else 0)})
    report = {'kind': 'equal_cap_wing_comparison', 'pilot': pilot, 'summaries': summaries,
              'records': records, 'upfront_share_per_request': share,
              'quality_tolerance_relative': .02,
              'cost_note': 'All-in includes common mesh setup and all label splits. Each seed is a full-cost replicate; the physical training run is reused, but fully charged in every replicate. Seeds vary optimiser starts, not training data.',
              'limitations': ['No independent solver or experimental validation in this focused scaffold.',
                              'SLSQP uses finite differences; comparison with analytic solver gradients is future work.',
                              'Mesh setup is a common additive cost, outside the per-request cap, included equally in all-in totals.',
                              'A break-even estimate is conditional on comparable verified quality and this measured workload.']}
    atomic_json(folder/'benchmark.json', report)
    return report
