from dataclasses import asdict
import hashlib
import json

import joblib
import numpy as np
import pytest

from airfoil_ml import XFoilRunner
from airfoil_ml.model import MODEL_FEATURES
from airfoil_ml.optimise import search, optimise
from test_xfoil import executable


class AnalyticFixture:
    def predict(self, x):
        x = np.asarray(x)
        return np.column_stack((.7 + x[:, 0] + .01*x[:, 3],
                                np.log(.01 + (x[:, 0]-.03)**2), -.05*np.ones(len(x))))


def artifact():
    return {'model': AnalyticFixture(), 'features': MODEL_FEATURES,
            'minimum': np.array([0, .2, .08, 0, np.log10(5e5)]),
            'maximum': np.array([.06, .7, .18, 8, np.log10(5e5)]),
            'report': {'dataset_sha256': 'test-fixture', 'total_rows': 60}}


def test_search_constraints_and_determinism():
    a = search(artifact(), seed=11, maxiter=3, shortlist=3)
    b = search(artifact(), seed=11, maxiter=3, shortlist=3)
    assert a['candidates'] == b['candidates']
    assert len(a['candidates']) == 3
    assert all(c['CL'] >= .5 and c['design'][2] >= .1 and 0 <= c['design'][3] <= 8 for c in a['candidates'])
    with pytest.raises(ValueError, match='Reynolds'):
        search(artifact(), reynolds=100000)


def setup_model(tmp_path, body):
    binary = executable(tmp_path, body)
    runner = XFoilRunner(binary, tmp_path/'setup')
    config = {'settings': asdict(runner.settings), 'solver_sha256': runner.solver_sha256,
              'geometry_version': 'naca4-finite-te-101-v1', 'runner_version': 1}
    model = artifact()
    model['solver_configuration'] = config
    model['settings_id'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    path = tmp_path/'model.joblib'
    joblib.dump(model, path)
    return path, binary


@pytest.mark.parametrize('lift,has_winner', [(0.7, True), (0.2, False)])
def test_verification_filters_and_fresh_runs(tmp_path, lift, has_winner):
    model, binary = setup_model(tmp_path, f"""from pathlib import Path
import sys
commands = sys.stdin.read()
a = float(next(s.split()[1] for s in commands.splitlines() if s.startswith('ALFA')))
Path('polar.txt').write_text(f'alpha CL CD CDp CM\\n{{a}} {lift} 0.01 0.004 -0.05\\n')
""")
    report = optimise(model, binary, tmp_path/'output', maxiter=2, shortlist=2, budget=9)
    assert report['solver_attempts'] == 9
    assert bool(report['winner']) == has_winner
    assert all(not a['result']['cached'] for a in report['attempts'])
    assert len(report['reference']) == 7
    assert (report['gain_percent'] is not None) == has_winner
    if not has_winner:
        assert report['status'] == 'no_verified_feasible_candidate'
        assert report['candidate_rejection_rate'] == 1


def test_retry_budget_and_no_solution(tmp_path):
    model, binary = setup_model(tmp_path, "print('no converged result')\n")
    report = optimise(model, binary, tmp_path/'output', maxiter=1, shortlist=1, budget=3)
    assert len(report['attempts']) == 3
    assert report['attempts'][1]['parent_attempt'] == 1
    assert report['attempts'][1]['iterations'] == 400
    assert report['winner'] is None and report['gain_percent'] is None
    assert not report['verification_complete'] and report['budget_exhausted']


def test_reject_mismatched_solver(tmp_path):
    model, binary = setup_model(tmp_path, 'print(1)\n')
    binary.write_text(binary.read_text() + '# changed binary\n')
    with pytest.raises(ValueError, match='do not match'):
        optimise(model, binary, tmp_path/'output', maxiter=1)
