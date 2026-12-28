"""Geometry, numerical sanity and API contract tests for the rigid-wing branch."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from airfoil_ml.geometry import Airfoil
from airfoil_ml.wing.geometry import Wing, geometry, solver_mesh
from airfoil_ml.wing.analysis import Flight, analyse, optimise
from website.api import create_app
from website.config import Settings


def test_symmetric_geometry_area_and_twist_convention():
    wing = Wing(sweep=0, dihedral=0, tip_twist=0)
    g = geometry(wing)
    assert wing.area == pytest.approx(.576)
    assert wing.aspect_ratio == pytest.approx(10)
    assert wing.mean_chord == pytest.approx(.245)
    v = np.array(g['vertices'])
    assert np.min(v[:, 1]) == pytest.approx(-wing.span/2)
    assert np.max(v[:, 1]) == pytest.approx(wing.span/2)
    assert np.isfinite(v).all()
    mesh = solver_mesh(wing)
    assert mesh.shape == (5, 17, 3)
    assert mesh[0, 0, 1] == pytest.approx(-wing.span/2)
    assert mesh[0, -1, 1] == pytest.approx(0)
    positive = replace(wing, tip_twist=3).transform(np.array([[0,0],[1,0]]),1)
    assert positive[0,2] > positive[1,2]  # leading edge up, more incidence
    with pytest.raises(ValueError):
        Wing(tip_chord=.4, root_chord=.3)
    with pytest.raises(ValueError):
        Wing(span=float('nan'))


def test_real_vlm_zero_lift_slope_and_induced_drag():
    flat = Wing(span=2.4, root_chord=.24, tip_chord=.24,sweep=0,dihedral=0,tip_twist=0,
                root_airfoil=Airfoil(0,.4,.12),tip_airfoil=Airfoil(0,.4,.12))
    zero=analyse(flat,Flight(alpha=0),span_panels=8,chord_panels=2)
    four=analyse(flat,Flight(alpha=4),span_panels=8,chord_panels=2)
    eight=analyse(flat,Flight(alpha=8),span_panels=8,chord_panels=2)
    assert abs(zero['coefficients']['CL']) < 1e-10
    assert .3 < four['coefficients']['CL'] < .5
    assert eight['coefficients']['CL'] > four['coefficients']['CL'] > 0
    assert eight['coefficients']['CD_induced'] > four['coefficients']['CD_induced'] > 0
    assert four['coefficients']['CD_total_estimate'] is None
    assert four['geometry']['solver_reference_area_m2'] == pytest.approx(flat.area)
    # Higher aspect ratio increases the finite-wing lift slope.
    longer=analyse(replace(flat,span=3.6),Flight(alpha=4),span_panels=8,chord_panels=2)
    assert longer['coefficients']['CL'] > four['coefficients']['CL']


def test_wing_api_validation_authorisation_and_saved_report(tmp_path):
    settings=Settings(tmp_path/'site-data','xfoil','owner-key-long-enough-for-testing','production','',
                      viewer_token='viewer-key-long-enough-for-testing')
    client=TestClient(create_app(settings))
    owner={'Authorization':'Bearer '+settings.access_token}
    viewer={'Authorization':'Bearer '+settings.viewer_token}
    assert client.post('/api/v1/wing/geometry',json={}).status_code==401
    assert client.post('/api/v1/wing/geometry',json={},headers=viewer).status_code==200
    assert client.post('/api/v1/wing/analyse',json={},headers=viewer).status_code==403
    for bad in ({'tip_chord':.4},{'span':100},{'mach':.7},{'span_panels':100}):
        assert client.post('/api/v1/wing/analyse',json=bad,headers=owner).status_code==422
    response=client.post('/api/v1/wing/analyse',json={'span_panels':8,'chord_panels':2},headers=owner)
    assert response.status_code==200,response.text
    report=response.json()
    assert report['coefficients']['CD_total_estimate'] is None
    assert report['section_verified_by_xfoil'] is False
    assert (settings.model_dir/'wing'/f"{report['run_id']}.json").exists()
    assert client.post('/api/v1/wing/optimise',json={},headers=owner).status_code==409


def test_coupled_model_and_fixed_budget_search():
    # Only exercise a locally available, trusted project model; never a fixture pickle.
    path=Path('results/model.joblib')
    if not path.exists():
        pytest.skip('Local trained section artifact not present')
    report=analyse(Wing(),model_path=path,span_panels=8,chord_panels=2)
    c=report['coefficients']
    assert c['CD_profile_estimate'] > 0
    assert c['CD_total_estimate'] == pytest.approx(c['CD_induced']+c['CD_profile_estimate'])
    assert report['strips'] and not report['warnings']
    assert all(1e5 <= s['reynolds'] <= 1e6 for s in report['strips'])
    # Unsupported local Re must leave total drag unavailable, rather than extrapolate.
    outside=analyse(Wing(root_chord=.8,tip_chord=.5,span=4),model_path=path,span_panels=8,chord_panels=2)
    assert outside['coefficients']['CD_total_estimate'] is None
    search=optimise(Wing(),Flight(),path,candidates=3,span_panels=8,chord_panels=2)
    assert len(search['history'])==3 and search['best'] is not None
    assert search['solver_calls']==sum(row['solver_calls'] for row in search['history'])
    assert search['best']['coefficients']['CL']==pytest.approx(.5,abs=2e-5)
    assert Wing(**{**search['best']['design'], 'root_airfoil':Airfoil(**search['best']['design']['root_airfoil']),
                   'tip_airfoil':Airfoil(**search['best']['design']['tip_airfoil'])}).area==pytest.approx(Wing().area)
