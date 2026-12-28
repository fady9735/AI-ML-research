"""OpenAeroStruct VLM plus optional lift-matched 2D surrogate profile drag.

This is a rigid, isolated, symmetric wing, not a validated complete aircraft.
No viscous/wave corrections are enabled in OAS, so profile drag is added once.
"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import time

os.environ.setdefault('OPENMDAO_REPORTS', '0')
import joblib
import numpy as np
from scipy.optimize import brentq
from .geometry import Wing, solver_mesh
from airfoil_ml.model import _physical, feature_vector


@dataclass(frozen=True)
class Flight:
    alpha: float = 4
    density: float = 1.225
    viscosity: float = 1.789e-5
    speed_of_sound: float = 340.3
    mach: float = .1

    def __post_init__(self):
        for name, bounds in {'alpha': (-2, 10), 'density': (.1, 2),
                             'viscosity': (1e-5, 3e-5), 'speed_of_sound': (280, 360), 'mach': (.1, .1)}.items():
            value = float(getattr(self, name))
            if not np.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f'{name} must be finite and between {bounds[0]} and {bounds[1]}')
            object.__setattr__(self, name, value)

    @property
    def speed(self):
        return self.mach * self.speed_of_sound


class WingSolver:
    """One OpenMDAO problem per wing; reuse its mesh while trimming alpha."""
    def __init__(self, wing, flight, span_panels=16, chord_panels=4):
        if (not isinstance(span_panels, int) or not isinstance(chord_panels, int)
                or not 8 <= span_panels <= 64 or not 2 <= chord_panels <= 32
                or span_panels * chord_panels > 1024):
            raise ValueError('Use 8–64 half-span and 2–32 chord panels, at most 1,024 half-wing panels')
        import openmdao.api as om
        from openaerostruct.geometry.geometry_group import Geometry
        from openaerostruct.aerodynamics.aero_groups import AeroPoint
        self.wing, self.flight, self.calls = wing, flight, 0
        self.mesh_settings = {'half_span_panels': span_panels, 'chord_panels': chord_panels}
        surface = dict(name='wing', symmetry=True, S_ref_type='projected',
                       mesh=solver_mesh(wing, span_panels, chord_panels),
                       CL0=0.0, CD0=0.0, with_viscous=False, with_wave=False,
                       k_lam=0.0, c_max_t=.3,
                       t_over_c_cp=np.array([wing.tip_airfoil.t, wing.root_airfoil.t]))
        prob = om.Problem(reports=False)
        iv = om.IndepVarComp()
        for name, value, units in [('v', flight.speed, 'm/s'), ('alpha', flight.alpha, 'deg'),
                                   ('Mach_number', flight.mach, None),
                                   ('re', flight.density*flight.speed/flight.viscosity, '1/m'),
                                   ('rho', flight.density, 'kg/m**3'),
                                   ('cg', np.array([.25*wing.root_chord, 0, 0]), 'm')]:
            iv.add_output(name, val=value, units=units)
        prob.model.add_subsystem('conditions', iv, promotes=['*'])
        prob.model.add_subsystem('wing', Geometry(surface=surface))
        prob.model.add_subsystem('point', AeroPoint(surfaces=[surface]),
                                 promotes_inputs=['v', 'alpha', 'Mach_number', 're', 'rho', 'cg'])
        prob.model.connect('wing.mesh', 'point.wing.def_mesh')
        prob.model.connect('wing.mesh', 'point.aero_states.wing_def_mesh')
        prob.model.connect('wing.t_over_c', 'point.wing_perf.t_over_c')
        prob.setup()
        self.problem = prob

    def run(self, alpha=None):
        if alpha is not None:
            self.problem.set_val('alpha', alpha, units='deg')
        self.problem.run_model()
        self.calls += 1
        p = self.problem
        scalar = lambda name: float(np.asarray(p.get_val(name)).item())
        result = {'CL': scalar('point.CL'), 'CD_induced': scalar('point.wing_perf.CDi'),
                  'CM_pitch_inviscid': float(p.get_val('point.CM')[1]),
                  'solver_area_m2': scalar('point.wing.S_ref'),
                  'alpha_deg': scalar('alpha'),
                  'section_cl': p.get_val('point.wing_perf.Cl').tolist(),
                  'chords_m': p.get_val('point.wing.chords').tolist(),
                  'strip_widths_m': p.get_val('point.wing.widths').tolist(),
                  'span_stations_m': p.get_val('wing.mesh')[0, :, 1].tolist()}
        if not all(np.isfinite(v) for k, v in result.items() if not isinstance(v, list)):
            raise ValueError('The wing solver returned nonfinite coefficients')
        return result

    def close(self):
        self.problem.cleanup()


@lru_cache(maxsize=2)
def _model(path, mtime_ns, size):
    # Internal configured trusted model only; never accept a user pickle upload.
    return joblib.load(path), hashlib.sha256(Path(path).read_bytes()).hexdigest()


def section_drag(wing, flight, raw, model_path):
    """Match each VLM strip Cl to a bounded 2D polar; area-integrate its Cd.

    Alpha at the first upward crossing approximates attached-flow effective
    incidence. It is not a resolved local downwash or a stall prediction.
    """
    path = Path(model_path)
    if not path.exists():
        return None, [], ['No trained section model available; total drag is unavailable.'], None
    artifact, digest = _model(str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)
    alpha_min = max(-2.0, float(artifact['minimum'][3]))
    alpha_max = min(10.0, float(artifact['maximum'][3]))
    if alpha_min >= alpha_max:
        return None, [], ['The section model has no usable alpha interval for this study.'], digest
    alpha_grid = np.linspace(alpha_min, alpha_max, 65)
    stations = np.asarray(raw['span_stations_m'])
    fraction = np.abs((stations[:-1]+stations[1:]) / wing.span)
    chord = (np.asarray(raw['chords_m'])[:-1]+np.asarray(raw['chords_m'])[1:])/2
    reynolds = flight.density * flight.speed * chord / flight.viscosity
    shapes = [wing.section(s) for s in fraction]
    features = np.array([feature_vector({**asdict(shape), 'alpha': alpha, 'reynolds': re})
                         for shape, re in zip(shapes, reynolds) for alpha in alpha_grid])
    low, high = artifact['minimum'], artifact['maximum']
    outside = (features < low-1e-12) | (features > high+1e-12)
    if outside.any():
        names = ', '.join(name for name, flag in zip(artifact['features'], outside.any(axis=0)) if flag)
        return None, [], [f'Local sections exceed trained bounds for {names} (Re {reynolds.min():,.0f}–{reynolds.max():,.0f}). '
                          'Only lift and induced drag are available; no extrapolation was used.'], digest
    values = _physical(artifact['model'].predict(features)).reshape(len(shapes), len(alpha_grid), 3)
    strips, messages, drag = [], [], 0.0
    widths = np.asarray(raw['strip_widths_m'])
    for i, (polar, target) in enumerate(zip(values, raw['section_cl'])):
        crossings = np.flatnonzero((polar[:-1, 0] <= target) & (polar[1:, 0] >= target)
                                  & (np.diff(polar[:, 0]) > 1e-10))
        strip = {'y_m': float(abs((stations[i]+stations[i+1])/2)), 'chord_m': float(chord[i]),
                 'reynolds': float(reynolds[i]), 'cl_vlm': target, 'alpha_effective_deg': None,
                 'cd_profile_estimate': None}
        if not len(crossings):
            messages.append(f'Strip {i+1}: VLM Cl={target:.3f} has no attached-branch match inside the 2D polar.')
        else:
            j = int(crossings[0])
            weight = (target-polar[j, 0])/(polar[j+1, 0]-polar[j, 0])
            cd = float(polar[j, 1]*(1-weight)+polar[j+1, 1]*weight)
            strip.update(alpha_effective_deg=float(alpha_grid[j]*(1-weight)+alpha_grid[j+1]*weight),
                         cd_profile_estimate=cd)
            drag += 2 * cd * chord[i] * widths[i] / raw['solver_area_m2']
            if len(crossings) > 1:
                messages.append(f'Strip {i+1}: multiple polar crossings; lowest-incidence branch selected.')
        strips.append(strip)
    complete = all(s['cd_profile_estimate'] is not None for s in strips)
    if not complete:
        messages.append('Some sections cannot be matched. Total profile drag and L/D are unavailable.')
    return float(drag) if complete else None, sorted(strips, key=lambda s:s['y_m']), messages, digest


def _report(wing, flight, raw, solver, model_path, elapsed):
    profile, strips, messages, model_hash = section_drag(wing, flight, raw, model_path) if model_path else (
        None, [], ['Section drag disabled; only induced drag is reported.'], None)
    total = raw['CD_induced']+profile if profile is not None else None
    q = .5 * flight.density * flight.speed**2
    return {'schema_version': 1, 'kind': 'rigid_wing_analysis', 'design': asdict(wing),
            'flight': {**asdict(flight), 'speed_m_s': flight.speed}, 'mesh': solver.mesh_settings,
            'coefficients': {'CL': raw['CL'], 'CD_induced': raw['CD_induced'],
                             'CD_profile_estimate': profile, 'CD_total_estimate': total,
                             'LD_estimate': raw['CL']/total if total and total > 0 else None,
                             'CM_pitch_inviscid': raw['CM_pitch_inviscid']},
            'geometry': {'planform_area_m2': wing.area, 'solver_reference_area_m2': raw['solver_area_m2'],
                         'aspect_ratio': wing.aspect_ratio, 'mean_aerodynamic_chord_m': wing.mean_chord},
            'forces': {'lift_n': raw['CL']*q*raw['solver_area_m2'],
                       'induced_drag_n': raw['CD_induced']*q*raw['solver_area_m2'],
                       'total_drag_estimate_n': total*q*raw['solver_area_m2'] if total is not None else None},
            'strips': strips, 'vlm_strips': {k:raw[k] for k in ('span_stations_m','section_cl','chords_m','strip_widths_m')},
            'solver': 'OpenAeroStruct 2.12.0 / OpenMDAO 3.45.1, incompressible VLM',
            'solver_calls': solver.calls, 'elapsed_seconds': elapsed,
            'section_model_sha256': model_hash, 'section_verified_by_xfoil': False,
            'warnings': messages,
            'limitations': ['Rigid, isolated symmetric wing; no fuselage, tail, trim, structural loads or aeroelasticity.',
                            'Attached low-speed flow only; no stall, separation, shocks, wave drag or high-angle manoeuvres.',
                            'Profile drag uses 2D ML polars matched to VLM sectional Cl; sweep/crossflow and 3D viscous effects are omitted.',
                            'Pitching moment is the inviscid wing result about the root quarter chord; section Cm is not added.',
                            'Thickness changes the display and profile-drag model, not VLM circulation.',
                            'Mesh convergence has not been established; refine both spanwise and chordwise panels before relying on design gains.']}


def analyse(wing, flight=Flight(), model_path=None, span_panels=16, chord_panels=4):
    started = time.perf_counter()
    solver = WingSolver(wing, flight, span_panels, chord_panels)
    try:
        raw = solver.run()
        report = _report(wing, flight, raw, solver, model_path, 0)
        report['elapsed_seconds'] = time.perf_counter()-started
        return report
    finally:
        solver.close()


def optimise(wing, flight, model_path, target_cl=.5, candidates=8, seed=42, span_panels=12, chord_panels=4):
    """Reproducible direct-solver pilot, fixed span/area and lift target.

    Baseline first, then random taper and tip twist. Alpha is trimmed using
    actual VLM solves. No wing surrogate is claimed. All solver calls count.
    """
    if not np.isfinite(target_cl) or not .2 <= target_cl <= .9:
        raise ValueError('Target CL must be between 0.2 and 0.9')
    if not 2 <= candidates <= 20:
        raise ValueError('Use 2–20 candidate wings, including the baseline')
    rng = np.random.default_rng(seed)
    started, calls, history, best, baseline = time.perf_counter(), 0, [], None, None
    designs = [wing]
    chord_sum = wing.root_chord + wing.tip_chord
    taper_min = max(.25, .08/(chord_sum-.08), chord_sum-1)
    taper_max = min(1.0, chord_sum/.08-1, 1/(chord_sum-1) if chord_sum > 1 else 1.0)
    for _ in range(candidates-1):
        taper = rng.uniform(taper_min, max(taper_min, taper_max))
        root = 2*wing.area/(wing.span*(1+taper))
        designs.append(replace(wing, root_chord=root, tip_chord=root*taper, tip_twist=float(rng.uniform(-4, 1))))
    for index, candidate in enumerate(designs):
        candidate_started = time.perf_counter()
        solver = None
        try:
            solver = WingSolver(candidate, flight, span_panels, chord_panels)
            def residual(alpha):
                return solver.run(alpha)['CL']-target_cl
            lo, hi = residual(-2), residual(10)
            if lo*hi > 0:
                raise ValueError('Lift target cannot be reached inside -2° to 10°')
            alpha = brentq(residual, -2, 10, xtol=1e-4)
            raw = solver.run(alpha)
            report = _report(candidate, replace(flight, alpha=alpha), raw, solver, model_path, 0)
            report['elapsed_seconds'] = time.perf_counter()-candidate_started
            cd = report['coefficients']['CD_total_estimate']
            entry = {'candidate': index+1, 'design': asdict(candidate), 'alpha_deg': alpha,
                     'CL': raw['CL'], 'CD_total_estimate': cd,
                     'solver_calls': solver.calls, 'status': 'ok' if cd is not None else 'unsupported',
                     'warnings': report['warnings']}
            if index == 0:
                baseline = report
            if cd is not None and (best is None or cd < best['coefficients']['CD_total_estimate']):
                best = report
        except (ValueError, np.linalg.LinAlgError) as error:
            entry = {'candidate': index+1, 'design': asdict(candidate), 'status': 'failed', 'error': str(error),
                     'solver_calls': solver.calls if solver else 0}
        finally:
            if solver:
                calls += solver.calls
                solver.close()
        history.append(entry)
    gain = None
    if baseline and best and baseline['coefficients']['CD_total_estimate'] is not None:
        gain = 100*(1-best['coefficients']['CD_total_estimate']/baseline['coefficients']['CD_total_estimate'])
    return {'schema_version': 1, 'kind': 'wing_direct_search', 'method': 'Seeded random search + VLM alpha trim',
            'seed': seed, 'candidate_budget': candidates, 'solver_calls': calls,
            'elapsed_seconds': time.perf_counter()-started, 'target_cl': target_cl,
            'fixed_span_m': wing.span, 'fixed_planform_area_m2': wing.area,
            'baseline': baseline, 'best': best, 'estimated_drag_reduction_percent': gain,
            'history': history, 'note': 'Pilot direct-solver search; profile drag remains an unverified section ML estimate. '
                                      'No claim of global optimality or wing ML speedup.'}
