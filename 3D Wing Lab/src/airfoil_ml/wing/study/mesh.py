"""A prerequisite two-axis numerical sensitivity screen at prescribed lift."""
from itertools import product
import time

from .protocol import atomic_json
from .solver import Budget, LiftEvaluator, ReusableVLM


def check_mesh(settings, folder, factory=ReusableVLM):
    path = folder/'mesh-check.json'
    if path.exists():
        import json
        return json.loads(path.read_text())
    started = time.perf_counter()
    budget = Budget(1000000)
    solvers = []
    rows, attempts = [], []
    try:
        for mesh in (settings.base_mesh, *settings.check_meshes):
            solver = factory(settings, mesh, budget)
            solvers.append((solver, LiftEvaluator(settings, solver)))
        designs = [settings.baseline, *product(settings.taper_bounds, settings.twist_bounds_deg)]
        for design in designs:
            for lift in settings.lift_levels:
                results, errors = [], []
                for solver, evaluator in solvers:
                    try:
                        results.append({'mesh': list(solver.mesh), **evaluator.evaluate(design, lift)})
                    except Exception as error:
                        errors.append({'mesh': list(solver.mesh), 'error': f'{type(error).__name__}: {error}'})
                differences = []
                if not errors:
                    base = results[0]['CD_induced']
                    differences = [abs(r['CD_induced']-base)/base for r in results[1:]]
                rows.append({'design': list(design), 'target_CL': lift, 'results': results, 'errors': errors,
                             'relative_drag_changes': differences,
                             'passed': not errors and all(v <= settings.mesh_relative_tolerance for v in differences)})
    finally:
        for solver, _ in solvers:
            attempts.extend(solver.history)
            solver.close()
    report = {'kind': 'two_axis_mesh_screen', 'passed': all(r['passed'] for r in rows),
              'relative_tolerance': settings.mesh_relative_tolerance, 'rows': rows, 'attempts': attempts,
              'solver_calls': budget.calls, 'elapsed_seconds': time.perf_counter()-started,
              'limitations': ['A finite sampled sensitivity screen, not proof of convergence over the continuous domain.',
                              'Separate-axis refinement does not replace further joint refinement or physical validation.']}
    atomic_json(path, report)
    return report
