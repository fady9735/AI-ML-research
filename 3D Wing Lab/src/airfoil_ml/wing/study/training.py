"""A small, study-specific surrogate of prescribed-lift wing performance.

Inputs: taper, tip twist, requested CL. Targets: trimmed alpha and log(CDi/CL²).
Using prescribed lift avoids spending labels on irrelevant angle sweeps. This is
separate from both installed models and their already inspected final test sets.
"""
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from .protocol import atomic_json, digest
from .solver import Budget, LiftEvaluator, ReusableVLM


def inputs(settings, design, target):
    level = (target-min(settings.lift_levels))/(max(settings.lift_levels)-min(settings.lift_levels))
    return np.r_[2*settings.normalise(design)-1, 2*level-1]


def infer(model, settings, designs, targets):
    x = np.array([inputs(settings, d, c) for d, c in zip(designs, targets)])
    y = model.predict(x)
    with np.errstate(over='ignore'):
        cd = np.exp(y[:, 1])*np.asarray(targets)**2
    return np.column_stack([y[:, 0], cd])


def errors(truth, prediction):
    residual = truth-prediction
    return {'alpha_rmse_deg': float(np.sqrt(np.mean(residual[:, 0]**2))),
            'drag_rmse': float(np.sqrt(np.mean(residual[:, 1]**2))),
            'drag_relative_rmse': float(np.sqrt(np.mean((residual[:, 1]/truth[:, 1])**2))),
            'drag_max_relative_error': float(np.max(abs(residual[:, 1]/truth[:, 1]))),
            'rows': len(truth)}


def train(settings, folder, frozen, pilot=False, factory=ReusableVLM):
    if (folder/'training-report.json').exists():
        # Never inspect the final test set and then refit this same study.
        return json.loads((folder/'training-report.json').read_text())
    mesh = json.loads((folder/'mesh-check.json').read_text()) if (folder/'mesh-check.json').exists() else None
    if not pilot and (mesh is None or not mesh['passed']):
        raise ValueError('Pass the mesh screen first. --pilot explicitly permits an exploratory smoke run.')
    started = time.perf_counter()
    budget, solver = Budget(10000000), None
    saved = folder/'labels'
    saved.mkdir(exist_ok=True)
    try:
        solver = factory(settings, settings.base_mesh, budget)
        evaluator = LiftEvaluator(settings, solver)
        for group in frozen['geometries']:
            path = saved/(group['id']+'.json')
            if path.exists():
                continue
            before, group_start = len(solver.history), time.perf_counter()
            rows = []
            for target in settings.lift_levels:
                try:
                    rows.append({'status': 'success', 'raw': evaluator.evaluate(group['design'], target)})
                except Exception as error:
                    rows.append({'status': 'failure', 'target_CL': target, 'error': f'{type(error).__name__}: {error}'})
            atomic_json(path, {'group': group, 'provenance_sha256': frozen['provenance_sha256'], 'rows': rows,
                              'attempts': solver.history[before:], 'elapsed_seconds': time.perf_counter()-group_start})
    finally:
        if solver is not None:
            solver.close()
        sessions_path = folder/'generation-sessions.json'
        sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else []
        sessions.append({'elapsed_seconds': time.perf_counter()-started, 'solver_calls': budget.calls})
        atomic_json(sessions_path, sessions)
    records = []
    for group in frozen['geometries']:
        record = json.loads((saved/(group['id']+'.json')).read_text())
        if record['group'] != group or record['provenance_sha256'] != frozen['provenance_sha256']:
            raise ValueError('Label provenance mismatch; use a new study folder')
        records.append(record)
    arrays = {s: [] for s in ('train', 'validation', 'test')}
    failed = 0
    for record in records:
        for row in record['rows']:
            if row['status'] != 'success':
                failed += 1
                continue
            raw = row['raw']
            arrays[record['group']['split']].append((record['group']['design'], raw['target_CL'],
                                                    [raw['alpha_deg'], raw['CD_induced']]))
    if any(not rows for rows in arrays.values()):
        raise ValueError('Each frozen split needs successful labels; failures have been retained')
    fit_started = time.perf_counter()
    train_rows = arrays['train']
    x = np.array([inputs(settings, d, c) for d, c, _ in train_rows])
    y = np.array([r[2] for r in train_rows])
    fit_y = np.column_stack([y[:, 0], np.log(y[:, 1]/np.array([r[1] for r in train_rows])**2)])
    candidates = []
    vd, vc, vy = zip(*arrays['validation'])
    for degree in (2, 3):
        model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), Ridge(alpha=1e-4))
        model.fit(x, fit_y)
        metrics = errors(np.array(vy), infer(model, settings, vd, vc))
        candidates.append((metrics['drag_relative_rmse']+metrics['alpha_rmse_deg']/10, degree, model, metrics))
    _, degree, model, validation = min(candidates, key=lambda c: c[0])
    passed = (validation['drag_relative_rmse'] <= settings.validation_drag_relative_rmse
              and validation['alpha_rmse_deg'] <= settings.validation_alpha_rmse_deg)
    metrics, predictions = {}, {}
    # Degree was selected before accessing final test labels. They cannot change it.
    for split, rows in arrays.items():
        designs, lifts, truth = zip(*rows)
        prediction = infer(model, settings, designs, lifts)
        metrics[split] = errors(np.array(truth), prediction)
        predictions[split] = [{'design': list(d), 'target_CL': c, 'truth': t,
                               'prediction': p.tolist()} for d, c, t, p in zip(designs, lifts, truth, prediction)]
    artifact = {'kind': 'prescribed_lift_wing_study', 'model': model, 'degree': degree,
                'provenance_sha256': frozen['provenance_sha256'], 'labels_sha256': digest(records)}
    temporary = folder/'model.joblib.tmp'
    joblib.dump(artifact, temporary)
    temporary.replace(folder/'model.joblib')
    report = {'kind': 'focused_wing_training', 'pilot': pilot, 'validation_gate_passed': passed,
              'selected_degree': degree, 'selection': 'validation only; two predeclared polynomial degrees, Ridge alpha=0.0001',
              'candidates': [{'degree': c[1], 'validation': c[3]} for c in candidates],
              'metrics': metrics, 'failed_label_requests': failed,
              'failed_solver_attempts': sum(a['status'] == 'failure' for r in records for a in r['attempts']),
              'solver_calls': sum(s['solver_calls'] for s in sessions),
              'generation_seconds': sum(s['elapsed_seconds'] for s in sessions),
              'fitting_seconds': time.perf_counter()-fit_started,
              'model_sha256': hashlib.sha256((folder/'model.joblib').read_bytes()).hexdigest(),
              'labels_sha256': digest(records), 'predictions': predictions,
              'limitations': ['Numerical emulation of a fixed VLM mesh; no physical or whole-aircraft validation.',
                              'No optimisation benefit is established by regression errors alone.']}
    atomic_json(folder/'training-report.json', report)
    return report


def load_model(folder, frozen):
    path = folder/'model.joblib'
    report = json.loads((folder/'training-report.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['model_sha256']:
        raise ValueError('Study model integrity check failed')
    artifact = joblib.load(path)  # Trusted local study output only, never uploads.
    if artifact['kind'] != 'prescribed_lift_wing_study' or artifact['provenance_sha256'] != frozen['provenance_sha256']:
        raise ValueError('Study model provenance mismatch')
    return artifact['model'], report
