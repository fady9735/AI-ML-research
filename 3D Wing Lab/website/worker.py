"""Single durable worker for XFOIL, dataset, training and optimisation jobs."""
import re
import time

from airfoil_ml import Airfoil, Conditions, XFoilRunner
from airfoil_ml.dataset import collect, operating_grid, sample_airfoils
from airfoil_ml.model import train
from airfoil_ml.optimise import optimise
from airfoil_ml.aircraft import resolve_requirements
from .config import Settings
from .store import JobStore


class JobCancelled(Exception):
    pass


def run_job(job, cfg: Settings, store: JobStore):
    identity = job['id']
    values = job['inputs']
    kind = job['kind']

    def check_cancelled():
        if store.get(identity)['cancel_requested']:
            raise JobCancelled()

    check_cancelled()
    requirements = resolve_requirements(values.get('profile', 'research'),
        min_cl=values.get('min_cl'), min_thickness=values.get('min_thickness'),
        max_abs_cm=values.get('max_abs_cm'), disable_moment_limit=values.get('disable_moment_limit', False))
    if kind == 'evaluate':
        store.update(identity, message='Running one XFOIL evaluation', progress=0.1)
        shape = Airfoil(values['m'], values['p'], values['t'])
        conditions = Conditions(values['alpha'], values['reynolds'])
        result = XFoilRunner(cfg.xfoil_binary, cfg.runs_path).evaluate(shape, conditions)
        check_cancelled()
        if result['status'] != 'ok':
            raise ValueError(result.get('error', 'XFOIL did not converge'))
        return {'coefficients': {k: result[k] for k in ('CL', 'CD', 'CM')},
                'profile': values.get('profile', 'research'),
                'meets_section_requirements': requirements.feasible(result, shape.t),
                'lift_to_drag': result['CL']/result['CD'], 'cached': result['cached'],
                'geometry_id': result['geometry_id'], 'run_directory': result['run_directory']}

    if kind == 'generate':
        shapes = sample_airfoils(values['count'], values['seed'])
        conditions = operating_grid() if values['full_grid'] else operating_grid([0, 4, 8], [values.get('reynolds', 500_000)])
        total = len(shapes) * len(conditions)
        runner = XFoilRunner(cfg.xfoil_binary, cfg.runs_path)
        success = failures = cached = 0
        for index, result in enumerate(collect(runner, shapes, conditions, cfg.dataset_path), start=1):
            success += result['status'] == 'ok'
            failures += result['status'] != 'ok'
            cached += result['cached']
            store.update(identity, progress=index / total,
                         message=f'{index:,}/{total:,} points · {success:,} converged · {failures:,} failed')
            check_cancelled()
        return {'requested': total, 'successful': success, 'failures': failures,
                'cache_hits': cached, 'new_solver_attempts': total - cached}

    if kind == 'train':
        store.update(identity, message='Training and comparing the surrogate models', progress=0.1)
        result = train(cfg.dataset_path, cfg.model_dir, seed=values['seed'])
        check_cancelled()
        return {'selected_model': result['selected_model'], 'test': result['test'],
                'successful_rows': result['successful_rows'], 'split_rows': result['split_rows']}

    if kind == 'optimise':
        def on_progress(message):
            match = re.search(r'XFOIL check (\d+)/(\d+)', message)
            fraction = 0.35 + 0.6 * (int(match.group(1)) / int(match.group(2))) if match else 0.15
            store.update(identity, message=message, progress=min(fraction, 0.95))
            check_cancelled()
        report = optimise(cfg.model_path, cfg.xfoil_binary, cfg.model_dir / 'optimisation',
                          reynolds=values['reynolds'], seed=values['seed'],
                          maxiter=values['maxiter'], shortlist=values['shortlist'],
                          budget=values['budget'], progress=on_progress,
                          profile=values.get('profile', 'research'), requirements=requirements)
        return {'status': report['status'], 'winner': report['winner'],
                'gain_percent': report['gain_percent'], 'solver_attempts': report['solver_attempts'],
                'output_directory': report['output_directory'], 'budget_exhausted': report['budget_exhausted'],
                'best_reference': report['best_reference'], 'aircraft_profile': report['aircraft_profile'],
                'requirements': report['requirements']}
    raise ValueError(f'Unsupported job kind: {kind}')


def run_once(cfg: Settings, store: JobStore):
    job = store.claim()
    if job is None:
        return False
    try:
        result = run_job(job, cfg, store)
        store.update(job['id'], result=result, status='completed', progress=1.0,
                     message='Completed')
    except JobCancelled:
        store.update(job['id'], status='cancelled', message='Cancelled')
    except Exception as error:
        store.update(job['id'], status='failed', error=str(error), message='Failed')
    return True


def main():
    cfg = Settings.from_env()
    store = JobStore(cfg.db_path)
    store.interrupted_jobs()
    print(f'Airfoil worker ready: {cfg.data_dir}', flush=True)
    try:
        while True:
            if not run_once(cfg, store):
                time.sleep(0.5)
    except KeyboardInterrupt:
        print('Worker stopped', flush=True)


if __name__ == '__main__':
    main()
