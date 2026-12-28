"""Reusable fixed-area VLM and bounded, cached lift matching.

The reference area is held constant even when twist changes projected mesh area.
Solver attempts are counted before execution, including failures and trim calls.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import brentq

from ..analysis import Flight
from ..geometry import solver_mesh


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    limit: int
    calls: int = 0

    def attempt(self):
        if self.calls >= self.limit:
            raise BudgetExceeded('Solver-attempt budget exhausted')
        self.calls += 1


class ReusableVLM:
    """Build one OpenMDAO problem per mesh, update the mesh between designs."""
    def __init__(self, settings, mesh, budget):
        import openmdao.api as om
        from openaerostruct.aerodynamics.aero_groups import AeroPoint

        self.settings, self.mesh, self.budget = settings, tuple(mesh), budget
        self.cache, self.history = {}, []
        self.cache_hits = 0
        self._design = None
        wing, flight = settings.wing(*settings.baseline), Flight()
        points = solver_mesh(wing, *mesh)
        surface = dict(name='wing', symmetry=True, S_ref_type='projected', mesh=points,
                       CL0=0.0, CD0=0.0, with_viscous=False, with_wave=False,
                       k_lam=0.0, c_max_t=.3, t_over_c_cp=np.array([.12, .12]))
        problem = om.Problem(reports=False)
        iv = om.IndepVarComp()
        iv.add_output('mesh', points, units='m')
        for name, value, units in [('v', flight.speed, 'm/s'), ('alpha', 4., 'deg'),
                                   ('Mach_number', .1, None), ('re', flight.density*flight.speed/flight.viscosity, '1/m'),
                                   ('rho', flight.density, 'kg/m**3'), ('S_ref_total', settings.area_m2, 'm**2'),
                                   ('cg', np.array([.25*wing.root_chord, 0, 0]), 'm')]:
            iv.add_output(name, val=value, units=units)
        problem.model.add_subsystem('inputs', iv, promotes=['*'])
        problem.model.add_subsystem('point', AeroPoint(surfaces=[surface], user_specified_Sref=True),
                                    promotes_inputs=['v', 'alpha', 'Mach_number', 're', 'rho', 'cg', 'S_ref_total'])
        problem.model.connect('mesh', 'point.wing.def_mesh')
        problem.model.connect('mesh', 'point.aero_states.wing_def_mesh')
        problem.setup()
        self.problem = problem

    def run(self, design, alpha):
        design = tuple(map(float, design))
        alpha = float(alpha)
        unit = self.settings.normalise(design)
        if not np.isfinite([*unit, alpha]).all() or np.any(unit < -1e-12) or np.any(unit > 1+1e-12):
            raise ValueError('Design outside frozen study bounds')
        if not self.settings.alpha_bounds_deg[0] <= alpha <= self.settings.alpha_bounds_deg[1]:
            raise ValueError('Angle of attack outside frozen study bounds')
        key = (*design, alpha)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        self.budget.attempt()
        started = time.perf_counter()
        entry = {'design': list(design), 'alpha_deg': alpha, 'mesh': list(self.mesh)}
        try:
            if design != self._design:
                wing = self.settings.wing(*design)
                self.problem.set_val('mesh', solver_mesh(wing, *self.mesh), units='m')
                self.problem.set_val('cg', [.25*wing.root_chord, 0, 0], units='m')
                self._design = design
            self.problem.set_val('alpha', alpha, units='deg')
            self.problem.run_model()
            scalar = lambda key: float(np.asarray(self.problem.get_val(key)).item())
            area = scalar('point.wing.S_ref')
            result = {'design': list(design), 'alpha_deg': alpha, 'CL': scalar('point.CL'),
                      'CD_induced': scalar('point.wing_perf.CDi')*area/self.settings.area_m2,
                      'mesh_area_m2': area, 'reference_area_m2': self.settings.area_m2}
            if not np.isfinite([result['CL'], result['CD_induced'], area]).all() or area <= 0 or result['CD_induced'] <= 0:
                raise ValueError('Nonfinite or nonpositive solver result')
            self.cache[key] = result
            entry.update(status='success', result=result)
            return result
        except Exception as error:
            entry.update(status='failure', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            entry['elapsed_seconds'] = time.perf_counter()-started
            self.history.append(entry)

    def close(self):
        self.problem.cleanup()


class LiftEvaluator:
    """Cache exact design/lift pairs. Never round finite-difference inputs."""
    def __init__(self, settings, solver):
        self.settings, self.solver = settings, solver
        self.cache = {}

    def evaluate(self, design, target):
        design = tuple(map(float, design))
        target = float(target)
        if not min(self.settings.lift_levels) <= target <= max(self.settings.lift_levels):
            raise ValueError('Lift target outside the study interval')
        key = (*design, target)
        if key in self.cache:
            return self.cache[key]
        calls, polar = 0, {}
        def run(alpha):
            nonlocal calls
            if alpha in polar:
                return polar[alpha]
            if calls >= self.settings.trim_max_calls:
                raise ValueError('Lift matching reached its per-design attempt limit')
            calls += 1
            polar[alpha] = self.solver.run(design, alpha)
            return polar[alpha]
        low, high = self.settings.alpha_bounds_deg
        a, b = run(low), run(high)
        ra, rb = a['CL']-target, b['CL']-target
        if abs(ra) <= self.settings.lift_tolerance:
            result = a
        elif abs(rb) <= self.settings.lift_tolerance:
            result = b
        elif ra*rb > 0:
            raise ValueError('Lift target cannot be reached inside the angle bounds')
        else:
            # Incompressible VLM is nearly linear in incidence: one secant step
            # usually suffices. Fall back to a bracketed solve; verify CL either way.
            guess = float(low-ra*(high-low)/(rb-ra))
            result = run(guess)
            if abs(result['CL']-target) > self.settings.lift_tolerance:
                rg = result['CL']-target
                if ra*rg < 0:
                    high, rb = guess, rg
                else:
                    low, ra = guess, rg
                guess = float(low-ra*(high-low)/(rb-ra))
                result = run(guess)
            if abs(result['CL']-target) > self.settings.lift_tolerance:
                latest = {}
                def residual(alpha):
                    latest['result'] = run(alpha)
                    return latest['result']['CL']-target
                # Reuse bracket endpoints. Only fresh evaluations count.
                alpha = brentq(residual, low, high, xtol=1e-6)
                result = latest['result']
                if abs(result['alpha_deg']-alpha) > 1e-12:
                    result = run(alpha)
        if abs(result['CL']-target) > self.settings.lift_tolerance:
            raise ValueError('Lift constraint failed verification')
        self.cache[key] = {**result, 'target_CL': target}
        return self.cache[key]
