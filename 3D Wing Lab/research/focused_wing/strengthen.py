"""Independent VLM checks and fresh-training-seed sensitivity.

Run after the timed benchmark, with one numerical thread. This script does not
modify the source-frozen study package, installed app models or main comparison.
See robustness-protocol.md for the predeclared sample/acceptance rules.
"""
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENMDAO_REPORTS', '0')
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))

import aerosandbox as asb
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from airfoil_ml.wing.study.benchmark import search
from airfoil_ml.wing.study.protocol import atomic_json, locked, manifest, read_settings
from airfoil_ml.wing.study.solver import Budget, LiftEvaluator, ReusableVLM
from airfoil_ml.wing.study.training import load_model, train


class IndependentWing(asb.Wing):
    def mesh_thin_surface(self, **kwargs):
        return self.points, self.faces


def independently_construct(settings, design, mesh):
    """Same analytical wing definition, implemented without project geometry code."""
    ns, nc = mesh
    taper, twist = design
    root = 2*settings.area_m2/(settings.span_m*(1+taper))
    fractions = (1+np.cos(np.linspace(0, np.pi, ns+1)))/2
    x = (1-np.cos(np.linspace(0, np.pi, nc+1)))/2
    # NACA 2412 mean line: thickness is not part of a VLM lifting surface.
    camber = np.empty_like(x)
    fore = x <= .4
    camber[fore] = .02*(1-((x[fore]-.4)/.4)**2)
    camber[~fore] = .02*(1-((x[~fore]-.4)/.6)**2)
    left = np.empty((nc+1, ns+1, 3))
    for j, fraction in enumerate(fractions):
        chord = root*(1-(1-taper)*fraction)
        theta = np.deg2rad(twist*fraction)
        dx, dz = chord*(x-.25), chord*camber
        left[:, j, 0] = .25*root+dx*np.cos(theta)+dz*np.sin(theta)
        left[:, j, 1] = -settings.span_m*fraction/2
        left[:, j, 2] = -dx*np.sin(theta)+dz*np.cos(theta)
    right = left[:, -2::-1, :].copy()
    right[:, :, 1] *= -1
    full = np.concatenate([left, right], axis=1)
    nx, ny = full.shape[:2]
    faces = np.array([[i*ny+j, (i+1)*ny+j, (i+1)*ny+j+1, i*ny+j+1]
                      for j in range(ny-1) for i in range(nx-1)])
    wing = IndependentWing(xsecs=[asb.WingXSec(), asb.WingXSec(xyz_le=[0, 1, 0])])
    wing.points, wing.faces = full.reshape(-1, 3), faces
    mac = 2*root*(1+taper+taper**2)/(3*(1+taper))
    return asb.Airplane(wings=[wing], s_ref=settings.area_m2, c_ref=mac,
                        b_ref=settings.span_m, xyz_ref=[.25*root, 0, 0]), left


def independent_trim(settings, design, target, budget):
    plane, left = independently_construct(settings, design, settings.base_mesh)
    history, polar = [], {}
    def run(alpha):
        if alpha in polar:
            return polar[alpha]
        if len(history) >= settings.trim_max_calls:
            raise ValueError('Independent lift matching reached its attempt limit')
        budget.attempt()
        started = time.perf_counter()
        entry = {'alpha_deg': alpha}
        try:
            result = asb.VortexLatticeMethod(plane, asb.OperatingPoint(velocity=34.03, alpha=alpha),
                                             spanwise_resolution=1, chordwise_resolution=settings.base_mesh[1],
                                             align_trailing_vortices_with_wind=True).run()
            raw = {'alpha_deg': float(alpha), 'CL': float(result['CL']), 'CD_induced': float(result['CD'])}
            if not np.isfinite(list(raw.values())).all() or raw['CD_induced'] <= 0:
                raise ValueError('Invalid independent solver result')
            entry.update(status='success', result=raw)
            polar[alpha] = raw
            return raw
        except Exception as error:
            entry.update(status='failure', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            entry['elapsed_seconds'] = time.perf_counter()-started
            history.append(entry)
    try:
        low, high = settings.alpha_bounds_deg
        a, b = run(low), run(high)
        ra, rb = a['CL']-target, b['CL']-target
        if ra*rb > 0:
            raise ValueError('Independent solver cannot reach required lift')
        def residual(alpha):
            return run(alpha)['CL']-target
        alpha = brentq(residual, low, high, xtol=1e-6)
        raw = run(alpha)
        if abs(raw['CL']-target) > settings.lift_tolerance:
            raise ValueError('Independent lift constraint not satisfied')
        return {'status': 'success', 'raw': raw, 'attempts': history,
                'independent_mesh_sha256': hashlib.sha256(left.tobytes()).hexdigest()}
    except Exception as error:
        return {'status': 'failure', 'error': f'{type(error).__name__}: {error}', 'attempts': history}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'research/focused_wing/protocol.json')
    parser.add_argument('--study', type=Path, default=ROOT/'results/focused-wing-study')
    args = parser.parse_args()
    settings = read_settings(args.config)
    with locked(args.study), threadpool_limits(limits=1):
        frozen = manifest(settings, args.study)
        benchmark = json.loads((args.study/'benchmark.json').read_text())
        if benchmark['pilot']:
            raise ValueError('Do not run research robustness checks on an exploratory pilot')
        ordered = sorted(range(len(frozen['requests'])), key=lambda i: frozen['requests'][i])
        indices = sorted(set([ordered[0], ordered[len(ordered)//2], ordered[-1]]))
        rows = [r for r in benchmark['records'] if r['replicate_seed'] == settings.seeds[0]
                and r['request_index'] in indices]
        folder = args.study/'robustness'
        folder.mkdir(exist_ok=True)
        proof = {'main_provenance_sha256': frozen['provenance_sha256'],
                 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'protocol_sha256': hashlib.sha256((Path(__file__).parent/'robustness-protocol.md').read_bytes()).hexdigest(),
                 'request_indices': indices, 'optimiser_seed': settings.seeds[0],
                 'fresh_sampling_seeds': [settings.sampling_seed+1, settings.sampling_seed+2]}
        proof_path = folder/'protocol-provenance.json'
        if proof_path.exists() and json.loads(proof_path.read_text()) != proof:
            raise ValueError('Supplemental source/protocol changed; preserve old checks and use a fresh robustness folder')
        atomic_json(proof_path, proof)
        independent_path = folder/'independent.json'
        if not independent_path.exists():
            started = time.perf_counter()
            oa_budget, as_budget = Budget(10000), Budget(10000)
            solver = ReusableVLM(settings, settings.base_mesh, oa_budget)
            evaluator = LiftEvaluator(settings, solver)
            checks = []
            cases = [{'method': 'baseline', 'request_index': i, 'target_CL': frozen['requests'][i],
                      'design': list(settings.baseline)} for i in indices]
            cases += [{'method': r['method'], 'request_index': r['request_index'], 'target_CL': r['target_CL'],
                       'design': r.get('best', {}).get('design'), 'main_status': r['status']} for r in rows]
            try:
                for item in cases:
                    if item['design'] is None:
                        checks.append({**item, 'status': 'failure', 'error': 'Main search returned no design'})
                        continue
                    before = len(solver.history)
                    try:
                        oas = evaluator.evaluate(item['design'], item['target_CL'])
                        other = independent_trim(settings, item['design'], item['target_CL'], as_budget)
                        record = {**item, 'oas': oas, 'independent': other, 'status': other['status'],
                                  'oas_attempts': solver.history[before:]}
                        if other['status'] == 'success':
                            drag_gap = abs(other['raw']['CD_induced']/oas['CD_induced']-1)
                            alpha_gap = abs(other['raw']['alpha_deg']-oas['alpha_deg'])
                            record.update(relative_drag_difference=drag_gap, alpha_difference_deg=alpha_gap,
                                          agreement_passed=drag_gap <= .02 and alpha_gap <= .2)
                    except Exception as error:
                        record = {**item, 'status': 'failure', 'error': f'{type(error).__name__}: {error}',
                                  'oas_attempts': solver.history[before:]}
                    checks.append(record)
                    atomic_json(folder/'independent-progress.json', checks)
                    print('Independent check', item['method'], item['request_index'], record['status'], flush=True)
            finally:
                solver.close()
            atomic_json(independent_path, {'checks': checks, 'oas_solver_calls': oa_budget.calls,
                         'aerosandbox_solver_calls': as_budget.calls, 'elapsed_seconds': time.perf_counter()-started,
                         'aerosandbox_version': version('aerosandbox'), 'numerical_threads': 1,
                         'thresholds': {'relative_drag': .02, 'alpha_deg': .2},
                         'mesh_construction': 'Independent analytical NACA 2412 coordinates, matching cosine spacing and quarter-chord twist.',
                         'limitations': ['Independent numerical implementation, not independent physics or experimental validation.',
                                         'Supplemental checks are separate from the timed equal-cap comparison.']})
        sensitivity = []
        original_mesh = json.loads((args.study/'mesh-check.json').read_text())
        for seed in (settings.sampling_seed+1, settings.sampling_seed+2):
            destination = folder/f'training-seed-{seed}'
            changed = replace(settings, sampling_seed=seed)
            # Only sampling changes: geometry bounds, meshes, solver and screen
            # cases remain identical. Disclose the reused physical prerequisite.
            physical_a, physical_b = asdict(settings), asdict(changed)
            physical_a.pop('sampling_seed'); physical_b.pop('sampling_seed')
            if physical_a != physical_b:
                raise ValueError('Cannot reuse mesh evidence across physical changes')
            with locked(destination):
                repeat = manifest(changed, destination)
                if not (destination/'mesh-check.json').exists():
                    atomic_json(destination/'mesh-check.json', {**original_mesh,
                                'reused_from': str(args.study/'mesh-check.json'),
                                'reuse_reason': 'Only sampling_seed changed; all physical settings and mesh-screen cases identical.'})
                training = train(changed, destination, repeat)
                model, _ = load_model(destination, repeat)
                checks = []
                for index in indices:
                    path = destination/f'proposal-{index}.json'
                    if path.exists():
                        record = json.loads(path.read_text())
                    elif training['validation_gate_passed']:
                        record = search(changed, 'surrogate_de', frozen['requests'][index],
                                        settings.seeds[0]+1009*index, settings.calls_per_request, model)
                        record.update(request_index=index, purpose='supplemental robustness, not a new full-cost timing comparison')
                        atomic_json(path, record)
                    else:
                        record = {'status': 'model_validation_failed', 'request_index': index,
                                  'solver_calls': 0, 'elapsed_seconds': 0}
                        atomic_json(path, record)
                    direct = next(r for r in rows if r['request_index'] == index and r['method'] == 'direct_slsqp')
                    if record['status'] == direct['status'] == 'verified':
                        record['ML_to_original_direct_drag_ratio'] = record['verification']['comparison_CD_induced']/direct['verification']['comparison_CD_induced']
                    checks.append(record)
                sensitivity.append({'sampling_seed': seed, 'training': training, 'proposals': checks,
                                    'additional_solver_calls': training['solver_calls']+sum(r['solver_calls'] for r in checks),
                                    'additional_seconds': training['generation_seconds']+training['fitting_seconds']+sum(r['elapsed_seconds'] for r in checks)})
                atomic_json(folder/'training-sensitivity.json', sensitivity)
                print('Fresh training seed', seed, 'validation', training['validation_gate_passed'], flush=True)
        print('Robustness records saved in', folder, flush=True)


if __name__ == '__main__':
    main()
