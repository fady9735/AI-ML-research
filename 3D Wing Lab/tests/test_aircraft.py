"""Profile constraints and mission arithmetic; no real-aircraft validity claims."""
from dataclasses import asdict
import math

import pytest

from airfoil_ml.aircraft import PROFILES, DesignRequirements, MissionConditions, get_profile, resolve_requirements
from airfoil_ml import Airfoil, Conditions
from airfoil_ml.optimise import search, optimise
from test_optimise import artifact, setup_model


def test_profiles_are_valid_engine_inputs_and_have_distinct_requirements():
    assert {'cargo', 'airliner', 'fighter', 'glider'} <= {p.id for p in PROFILES}
    for profile in PROFILES:
        m, p, t, alpha, re = profile.design
        Airfoil(m, p, t)
        Conditions(alpha, re)
        assert t >= profile.requirements.min_thickness
    assert get_profile('cargo').requirements.min_thickness > get_profile('fighter').requirements.min_thickness
    with pytest.raises(ValueError, match='Unknown'):
        get_profile('spacecraft')
    assert resolve_requirements('glider', disable_moment_limit=True).max_abs_cm is None
    assert resolve_requirements('cargo', min_cl=.9).min_cl == .9


@pytest.mark.parametrize('values', [{'min_cl':float('nan')}, {'min_thickness':.18}, {'max_abs_cm':0}])
def test_invalid_requirements(values):
    with pytest.raises(ValueError):
        DesignRequirements(**values)


def test_mission_si_equations_and_no_clipping():
    mission = MissionConditions()
    result = mission.assess()
    q = .5 * 1.225 * 34.03**2
    assert result['dynamic_pressure_pa'] == pytest.approx(q)
    assert result['required_wing_cl'] == pytest.approx(600*9.80665/(q*12))
    assert result['reynolds'] == pytest.approx(1.225*34.03*.22/1.789e-5)
    assert result['mach'] == pytest.approx(.1)
    assert result['within_engine_envelope']
    double_load = MissionConditions(**{**asdict(mission), 'load_factor':2}).assess()
    assert double_load['required_wing_cl'] == pytest.approx(2*result['required_wing_cl'])
    large_fast = MissionConditions(mass_kg=70000, wing_area_m2=122, speed_m_s=230, chord_m=4).assess()
    assert large_fast['reynolds'] > 1e6 and large_fast['mach'] > .6
    assert not large_fast['within_engine_envelope'] and len(large_fast['limitations']) >= 2
    with pytest.raises(ValueError):
        MissionConditions(speed_m_s=0)


def test_search_respects_custom_lift_thickness_and_moment():
    req = DesignRequirements(.79, .14, .06)
    result = search(artifact(), maxiter=3, shortlist=3, requirements=req)
    assert result['candidates']
    assert all(req.feasible(c, c['design'][2]) for c in result['candidates'])
    assert result['requirements'] == asdict(req)
    assert not search(artifact(), maxiter=1, requirements=DesignRequirements(.5,.1,.01))['candidates']


def test_verified_candidate_must_meet_new_moment_requirement(tmp_path):
    model, binary = setup_model(tmp_path, """from pathlib import Path
import sys
commands = sys.stdin.read()
a = float(next(s.split()[1] for s in commands.splitlines() if s.startswith('ALFA')))
Path('polar.txt').write_text(f'alpha CL CD CDp CM\\n{a} 0.9 0.01 0.004 -0.2\\n')
""")
    report = optimise(model, binary, tmp_path/'output', maxiter=1, shortlist=1, budget=8,
                      profile='glider')
    assert report['aircraft_profile']['id'] == 'glider'
    assert report['requirements']['max_abs_cm'] == .1
    assert report['verified_candidates'] and report['winner'] is None
    assert report['gain_percent'] is None
