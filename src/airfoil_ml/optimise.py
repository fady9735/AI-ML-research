"""Constrained surrogate search followed by fresh, budgeted XFOIL verification."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

import joblib
import numpy as np
from scipy.optimize import differential_evolution, NonlinearConstraint

from .geometry import Airfoil, coordinates
from .aircraft import DesignRequirements, get_profile
from .model import MODEL_FEATURES, _physical
from .xfoil import Conditions, XFoilRunner

PLAN_BOUNDS = np.array([[0, .06], [.2, .7], [.08, .18], [-2, 10]])


def search(artifact, reynolds=500000, seed=11, maxiter=200, shortlist=20, *, requirements=None):
    """Search only the intersection of study bounds and training feature ranges."""
    Conditions(reynolds=reynolds)
    requirements = requirements or DesignRequirements()
    if not 1 <= maxiter <= 200 or not 1 <= shortlist <= 20:
        raise ValueError('Use 1–200 generations and 1–20 verification candidates')
    if artifact['features'] != MODEL_FEATURES:
        raise ValueError('Unsupported model feature schema; retrain the model')
    low, high = np.asarray(artifact['minimum']), np.asarray(artifact['maximum'])
    if not low[4] - 1e-12 <= np.log10(reynolds) <= high[4] + 1e-12:
        raise ValueError('This Reynolds number is outside the training range. Generate data and retrain first.')
    bounds = np.column_stack((np.maximum(PLAN_BOUNDS[:, 0], low[:4]),
                              np.minimum(PLAN_BOUNDS[:, 1], high[:4])))
    bounds[2, 0] = max(bounds[2, 0], requirements.min_thickness)
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('Training data does not cover a usable design search range')
    history = {}

    def evaluate(d):
        key = tuple(map(float, d))
        if key not in history:
            try:
                coeff = _physical(artifact['model'].predict([list(d) + [np.log10(reynolds)]]))[0]
                ratio = float(coeff[0] / coeff[1])
                if not np.isfinite(ratio):
                    raise ValueError('Invalid lift-to-drag ratio')
                history[key] = {'design': list(key), 'CL': float(coeff[0]), 'CD': float(coeff[1]),
                                'CM': float(coeff[2]), 'CL/CD': ratio}
            except (ValueError, FloatingPointError, OverflowError):
                history[key] = None
        return history[key]

    def objective(d):
        value = evaluate(d)
        return -value['CL/CD'] if value is not None else np.inf

    def lift(d):
        value = evaluate(d)
        return value['CL'] if value is not None else -np.inf

    constraints = [NonlinearConstraint(lift, requirements.min_cl, np.inf)]
    if requirements.max_abs_cm is not None:
        def moment(d):
            value = evaluate(d)
            return abs(value['CM']) if value is not None else np.inf
        constraints.append(NonlinearConstraint(moment, 0, requirements.max_abs_cm))
    result = differential_evolution(objective, bounds, strategy='best1bin', popsize=15,
        maxiter=maxiter, seed=seed, polish=False, workers=1,
        constraints=tuple(constraints))
    ranked = sorted((v for v in history.values() if v is not None
                     and requirements.feasible(v, v['design'][2])),
                    key=lambda v: v['CL/CD'], reverse=True)
    candidates = []
    span = bounds[:, 1] - bounds[:, 0]
    for candidate in ranked:
        # Avoid spending the shortlist on almost identical points at the optimum.
        if all(np.linalg.norm((np.array(candidate['design']) - other['design']) / span) >= .02
               for other in candidates):
            candidates.append(candidate)
        if len(candidates) == shortlist:
            break
    return {'candidates': candidates, 'bounds': bounds.tolist(), 'surrogate_evaluations': len(history),
            'generations': int(result.nit), 'converged': bool(result.success),
            'termination': str(result.message), 'seed': seed, 'reynolds': reynolds,
            'requirements': asdict(requirements)}


def optimise(model_path='results/model.joblib', executable=None, output='results/optimisation',
             reynolds=500000, seed=11, maxiter=200, shortlist=20, budget=54, progress=None,
             *, profile='research', requirements=None):
    """Budget counts fresh verification/reference calls, including a single retry.

    This is a design demonstration, not the plan's equal-budget benchmark study.
    Each invocation writes a new folder; prior results are never overwritten.
    """
    if not isinstance(budget, int) or budget < 1:
        raise ValueError('Solver budget must be a positive integer')
    aircraft_profile = get_profile(profile)
    requirements = requirements or aircraft_profile.requirements
    start = time.monotonic()
    artifact = joblib.load(model_path)  # trusted, locally trained model only
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + uuid.uuid4().hex[:8]
    path = Path(output) / run_id
    runner = XFoilRunner(executable, path / 'runs')
    config = {'settings': asdict(runner.settings), 'solver_sha256': runner.solver_sha256,
              'geometry_version': 'naca4-finite-te-101-v1', 'runner_version': 1}
    if artifact.get('solver_configuration') != config:
        raise ValueError('Model and XFOIL settings/binary do not match. Retrain with data from this solver configuration.')
    report = {'status': 'searching', 'output_directory': str(path.resolve()), 'budget': budget,
              'aircraft_profile': aircraft_profile.to_dict(), 'requirements': asdict(requirements),
              'objective': 'maximise section CL/CD',
              'model_sha256': hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
              'training_dataset_sha256': artifact['report']['dataset_sha256'],
              'training_dataset_rows': artifact['report']['total_rows'],
              'training_cost_note': 'Rows are not full historical attempt cost; retries/reruns may add cost. No equal-budget claim.',
              'solver_configuration': config, 'attempts': [], 'verified_candidates': [], 'reference': [],
              'winner': None, 'gain_percent': None}
    def save():
        report['elapsed_seconds'] = time.monotonic() - start
        temporary = path / 'report.tmp'
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(path / 'report.json')
    save()
    if progress:
        progress('Searching the model for promising shapes…')
    report['search'] = search(artifact, reynolds, seed, maxiter, shortlist, requirements=requirements)
    report['status'] = 'verifying'
    save()

    def verify(design, role):
        parent = None
        outcome = None
        for retry in range(2):
            if len(report['attempts']) >= budget:
                break
            active = runner if retry == 0 else XFoilRunner(executable, path / 'runs',
                                                          replace(runner.settings, iterations=400))
            attempt_id = len(report['attempts']) + 1
            # Record the budget charge before starting the external process.
            entry = {'attempt': attempt_id, 'role': role, 'parent_attempt': parent,
                     'design': design, 'iterations': active.settings.iterations, 'status': 'started'}
            report['attempts'].append(entry)
            save()
            if progress:
                progress(f'XFOIL check {attempt_id}/{budget}: {role}')
            outcome = active.evaluate(Airfoil(*design[:3]), Conditions(design[3], reynolds), force=True)
            entry['status'] = outcome['status']
            entry['result'] = outcome
            save()
            if outcome['status'] == 'ok':
                break
            parent = attempt_id
        if outcome is None:
            return None
        feasible = outcome['status'] == 'ok' and requirements.feasible(outcome, design[2])
        return {'design': design, 'feasible': feasible, 'result': outcome,
                'CL/CD': outcome['CL'] / outcome['CD'] if feasible else None}

    # Reserve the reference by evaluating its seven prescribed angles first.
    for angle in (-2., 0., 2., 4., 6., 8., 10.):
        value = verify([.02, .4, .12, angle], 'NACA 2412 reference')
        if value is not None:
            report['reference'].append(value)
    for predicted in report['search']['candidates']:
        value = verify(predicted['design'], 'candidate')
        if value is not None:
            value['predicted'] = predicted
            value['prediction_gap'] = (value['CL/CD'] - predicted['CL/CD']) if value['feasible'] else None
            report['verified_candidates'].append(value)
    feasible = [v for v in report['verified_candidates'] if v['feasible']]
    reference = [v for v in report['reference'] if v['feasible']]
    report['winner'] = max(feasible, key=lambda v: v['CL/CD']) if feasible else None
    report['best_reference'] = max(reference, key=lambda v: v['CL/CD']) if reference else None
    report['verification_complete'] = len(report['verified_candidates']) == len(report['search']['candidates'])
    report['reference_complete'] = len(report['reference']) == 7
    report['status'] = 'verified_candidate_found' if feasible else 'no_verified_feasible_candidate'
    report['budget_exhausted'] = len(report['attempts']) >= budget
    report['solver_attempts'] = len(report['attempts'])
    report['failure_rate'] = sum(a['status'] != 'ok' for a in report['attempts']) / max(1, len(report['attempts']))
    n = len(report['verified_candidates'])
    report['candidate_rejection_rate'] = 1 - len(feasible) / n if n else None
    if feasible and reference and report['reference_complete']:
        report['gain_percent'] = 100 * (report['winner']['CL/CD'] / report['best_reference']['CL/CD'] - 1)
    if feasible:
        np.savetxt(path / 'best-airfoil.dat', coordinates(Airfoil(*report['winner']['design'][:3])),
                   header='XFOIL-verified candidate; normalised chord', comments='')
        plot_result(report, path / 'comparison.png')
    save()
    return report


def plot_result(report, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    winner = report['winner']
    for shape, label in [(Airfoil(), 'NACA 2412'), (Airfoil(*winner['design'][:3]), 'Verified candidate')]:
        xy = coordinates(shape)
        axes[0].plot(xy[:, 0], xy[:, 1], label=label)
    axes[0].set(aspect='equal', xlabel='x / chord', ylabel='y / chord', title='Airfoil shapes')
    axes[0].legend()
    valid = [v for v in report['verified_candidates'] if v['feasible']]
    axes[1].scatter([v['predicted']['CL/CD'] for v in valid], [v['CL/CD'] for v in valid])
    axes[1].set(xlabel='Predicted lift / drag', ylabel='XFOIL lift / drag', title='Feasible checked candidates')
    fig.savefig(filename, dpi=160)
    plt.close(fig)
