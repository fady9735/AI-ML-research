from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from airfoil_ml.geometry import Airfoil
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.surrogate import vector,group_id,engineered,predict,load,BOUNDS
from website.config import Settings
from website.api import create_app


def test_grouping_uses_dimensionless_meanline_not_scale_thickness_or_alpha():
    w=Wing()
    scaled=replace(w,span=w.span*2,root_chord=w.root_chord*2,tip_chord=w.tip_chord*2,
                   root_airfoil=replace(w.root_airfoil,t=.18),tip_airfoil=replace(w.tip_airfoil,t=.08))
    assert group_id(w)==group_id(scaled)
    assert group_id(w)!=group_id(replace(w,tip_twist=-1))
    assert np.allclose(vector(w,4),vector(scaled,4))
    assert engineered(vector(w,4)).shape==(1,10)
    assert np.isfinite(engineered(vector(w,4))).all()
    # Thin-airfoil NACA 2412 zero-lift incidence is about -2.08 degrees.
    assert np.rad2deg(engineered(vector(w,4))[0,5])==pytest.approx(-2.08,abs=.02)
    symmetric=replace(w,root_airfoil=Airfoil(0,.4,.12),tip_airfoil=Airfoil(0,.4,.12))
    assert np.all(engineered(vector(symmetric,4))[0,5:9]==0)


def test_airfoil_boundary_interpolation_remains_in_envelope():
    w=Wing(root_airfoil=Airfoil(.06,.7,.18),tip_airfoil=Airfoil(.06,.7,.18))
    for fraction in np.linspace(0,1,101):
        assert w.section(fraction)==w.root_airfoil
    with pytest.raises(ValueError):w.section(1.01)


def test_wing_model_missing_and_viewer_access(tmp_path):
    cfg=Settings(tmp_path,'xfoil','owner-secret','production','',viewer_token='viewer-secret')
    c=TestClient(create_app(cfg));headers={'Authorization':'Bearer viewer-secret'}
    assert c.get('/api/v1/wing/model-status').status_code==401
    assert c.get('/api/v1/wing/model-status',headers=headers).json()['ready'] is False
    assert c.post('/api/v1/wing/predict',json={},headers=headers).status_code==409
    assert c.post('/api/v1/wing/predict',json={'alpha':11},headers=headers).status_code==422


def test_installed_wing_model_gates_and_no_extrapolation():
    path=Path('results/wing-model/model.joblib')
    if not path.exists():pytest.skip('Campaign has not installed a validated wing model yet')
    a,_=load(path)
    assert a['report']['gate']['passed']
    assert a['report']['geometries']['independent']==100
    result=predict(Wing(),4,path)
    assert result['solver_verified'] is False
    assert result['coefficients']['CD_induced']>=0
    assert 'CD_total_estimate' not in result['coefficients']
    with pytest.raises(ValueError):predict(replace(Wing(),sweep=20),4,path)
    with pytest.raises(ValueError):predict(Wing(),float('nan'),path)
    with pytest.raises(ValueError):predict(Wing(),11,path)


def test_real_vlm_similarity_at_research_mesh():
    from airfoil_ml.wing.analysis import WingSolver,Flight
    w=Wing();scaled=replace(w,span=w.span*2,root_chord=w.root_chord*2,tip_chord=w.tip_chord*2)
    values=[]
    for wing in (w,scaled):
        solver=WingSolver(wing,Flight(),24,16)
        try:values.append(solver.run())
        finally:solver.close()
    for k in ['CL','CD_induced','CM_pitch_inviscid']:
        assert values[0][k]==pytest.approx(values[1][k],rel=2e-5,abs=1e-8)
    assert values[1]['solver_area_m2']==pytest.approx(values[0]['solver_area_m2']*4)
