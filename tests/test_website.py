"""HTTP-to-worker checks use a synthetic solver, never aerodynamic claims."""
import json

from fastapi.testclient import TestClient

from website.api import create_app
from website.config import Settings
from website.store import JobStore
from website.worker import run_once
from test_xfoil import executable


def setup_site(tmp_path):
    binary = executable(tmp_path, """from pathlib import Path
import sys
commands = sys.stdin.read()
a = float(next(line.split()[1] for line in commands.splitlines() if line.startswith('ALFA')))
Path('polar.txt').write_text(f'alpha CL CD CDp CM\\n{a} 0.7 0.01 0.004 -0.05\\n')
""")
    settings = Settings(tmp_path / 'site-data', str(binary), 'a-test-access-key-that-is-long-enough', 'production', '')
    store = JobStore(settings.db_path)
    client = TestClient(create_app(settings))
    headers = {'Authorization': f'Bearer {settings.access_token}'}
    return settings, store, client, headers


def test_private_api_job_round_trip_and_download_boundary(tmp_path):
    settings, store, client, headers = setup_site(tmp_path)
    assert client.get('/api/v1/health').status_code == 200
    assert client.get('/api/v1/overview').status_code == 401
    assert client.get('/api/v1/overview', headers=headers).json()['solver_ready']
    assert client.post('/api/v1/jobs', json={'kind': 'evaluate'}).status_code == 401
    queued = client.post('/api/v1/jobs', json={'kind': 'evaluate'}, headers=headers)
    assert queued.status_code == 202
    identity = queued.json()['id']
    assert queued.json()['status'] == 'queued'
    assert run_once(settings, store)
    completed = client.get(f'/api/v1/jobs/{identity}', headers=headers).json()
    assert completed['status'] == 'completed'
    assert completed['result']['coefficients']['CL'] == 0.7
    assert JobStore(settings.db_path).get(identity)['status'] == 'completed'
    assert client.get(f'/api/v1/jobs/{identity}/download/report', headers=headers).status_code == 404
    assert client.get('/api/v1/documents/research-plan.docx', headers=headers).status_code == 200
    assert client.get('/api/v1/documents/../../.env', headers=headers).status_code != 200


def test_input_bounds_cancellation_and_capacity(tmp_path):
    settings, store, client, headers = setup_site(tmp_path)
    assert client.post('/api/v1/jobs', json={'kind': 'generate', 'count': 101}, headers=headers).status_code == 422
    assert client.post('/api/v1/jobs', json={'kind': 'evaluate', 't': 0.5}, headers=headers).status_code == 422
    queued = client.post('/api/v1/jobs', json={'kind': 'evaluate'}, headers=headers).json()
    cancelled = client.post(f"/api/v1/jobs/{queued['id']}/cancel", headers=headers)
    assert cancelled.json()['status'] == 'cancelled'
    assert not run_once(settings, store)
    limited = Settings(settings.data_dir, settings.xfoil_binary, settings.access_token,
                       settings.environment, '', max_active_jobs=1, max_jobs_per_hour=1)
    limited_client = TestClient(create_app(limited))
    assert limited_client.post('/api/v1/jobs', json={'kind': 'evaluate'}, headers=headers).status_code == 429


def test_aircraft_catalog_mission_and_profile_job_snapshot(tmp_path):
    settings, store, client, headers = setup_site(tmp_path)
    assert client.get('/api/v1/aircraft-profiles').status_code == 401
    profiles = client.get('/api/v1/aircraft-profiles', headers=headers).json()['profiles']
    assert any(p['id'] == 'fighter' for p in profiles)
    mission = client.post('/api/v1/mission', json={'speed_m_s':230,'chord_m':4}, headers=headers)
    assert mission.status_code == 200 and not mission.json()['within_engine_envelope']
    assert client.post('/api/v1/mission', json={'mass_kg':0}, headers=headers).status_code == 422
    assert client.post('/api/v1/jobs', json={'kind':'evaluate','profile':'unknown'}, headers=headers).status_code == 422
    job = client.post('/api/v1/jobs', json={'kind':'evaluate','profile':'cargo'}, headers=headers).json()
    assert job['inputs']['reynolds'] == 1000000 and job['inputs']['min_cl'] == .8
    assert job['inputs']['min_thickness'] == .14
    assert run_once(settings, store)
    result = store.get(job['id'])['result']
    assert result['profile'] == 'cargo' and not result['meets_section_requirements']
    custom = client.post('/api/v1/jobs', json={'kind':'evaluate','profile':'cargo','min_cl':.6,
        'reynolds':500000,'disable_moment_limit':True}, headers=headers).json()['inputs']
    assert custom['min_cl'] == .6 and custom['reynolds'] == 500000 and custom['max_abs_cm'] is None


def test_viewer_key_can_inspect_but_cannot_change_or_download(tmp_path):
    settings, store, _, admin = setup_site(tmp_path)
    settings = Settings(settings.data_dir, settings.xfoil_binary, settings.access_token,
                        settings.environment, '', viewer_token='a-separate-viewer-key-long-enough')
    client = TestClient(create_app(settings))
    viewer = {'Authorization': f'Bearer {settings.viewer_token}'}
    assert client.get('/api/v1/overview', headers=viewer).json()['access_role'] == 'viewer'
    assert client.get('/api/v1/guide', headers=viewer).status_code == 200
    assert client.post('/api/v1/jobs', json={'kind': 'evaluate'}, headers=viewer).status_code == 403
    created = client.post('/api/v1/jobs', json={'kind': 'evaluate'}, headers=admin).json()
    identity = created['id']
    assert client.get(f'/api/v1/jobs/{identity}', headers=viewer).status_code == 200
    assert client.post(f'/api/v1/jobs/{identity}/cancel', headers=viewer).status_code == 403
    assert run_once(settings, store)
    assert client.get(f'/api/v1/jobs/{identity}/download/dataset', headers=viewer).status_code == 403


def test_generation_and_training_jobs_use_persistent_dataset(tmp_path):
    settings, store, client, headers = setup_site(tmp_path)
    body = """from pathlib import Path
import sys
commands = sys.stdin.read()
a = float(next(line.split()[1] for line in commands.splitlines() if line.startswith('ALFA')))
ys = [float(line.split()[1]) for line in Path('airfoil.dat').read_text().splitlines()[1:]]
variation = max(ys) - min(ys)
cl = .2 + .1*a + variation
cd = .01 + .0001*a + .001*variation
cm = -.02 - .002*a - .01*variation
Path('polar.txt').write_text(f'alpha CL CD CDp CM\\n{a} {cl} {cd} 0.004 {cm}\\n')
"""
    binary = executable(tmp_path, body)
    settings = Settings(settings.data_dir, str(binary), settings.access_token, settings.environment, '')
    store = JobStore(settings.db_path)
    client = TestClient(create_app(settings))
    generation = client.post('/api/v1/jobs', json={'kind':'generate','count':12}, headers=headers).json()
    assert run_once(settings, store)
    finished = store.get(generation['id'])
    assert finished['status'] == 'completed'
    assert finished['result']['requested'] == 36
    assert settings.dataset_path.exists()
    assert client.get(f"/api/v1/jobs/{generation['id']}/download/dataset", headers=headers).status_code == 200
    training = client.post('/api/v1/jobs', json={'kind':'train'}, headers=headers).json()
    assert run_once(settings, store)
    trained = store.get(training['id'])
    assert trained['status'] == 'completed', trained['error']
    assert settings.model_path.exists()
    assert client.get(f"/api/v1/jobs/{training['id']}/download/metrics", headers=headers).status_code == 200
