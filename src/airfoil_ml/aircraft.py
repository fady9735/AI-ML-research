"""Aircraft-inspired section studies, not whole-aircraft performance models.

Presets are provisional research choices within the existing XFOIL envelope.
They are not specifications or validated airfoils for production aircraft.
"""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class DesignRequirements:
    min_cl: float = 0.5
    min_thickness: float = 0.10
    max_abs_cm: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.min_cl) or not 0 < self.min_cl <= 2:
            raise ValueError('Minimum section CL must be finite and in (0, 2]')
        if not math.isfinite(self.min_thickness) or not .08 <= self.min_thickness < .18:
            raise ValueError('Minimum thickness must be in [0.08, 0.18) chord')
        if self.max_abs_cm is not None and (not math.isfinite(self.max_abs_cm)
                                           or not 0 < self.max_abs_cm <= 1):
            raise ValueError('Maximum absolute CM must be in (0, 1], or None')

    def feasible(self, coefficients, thickness):
        values = [coefficients.get(k) for k in ('CL', 'CD', 'CM')]
        return (all(v is not None and math.isfinite(v) for v in values)
                and values[0] >= self.min_cl and values[1] > 0
                and thickness >= self.min_thickness
                and (self.max_abs_cm is None or abs(values[2]) <= self.max_abs_cm))


@dataclass(frozen=True)
class AircraftProfile:
    id: str
    name: str
    purpose: str
    limitation: str
    design: tuple[float, float, float, float, float]  # m, p, t, alpha, Re
    requirements: DesignRequirements

    def to_dict(self):
        return {**asdict(self), 'design': dict(zip(('m', 'p', 't', 'alpha', 'reynolds'), self.design)),
                'objective': 'maximise section CL/CD', 'mach': .1,
                'scope': 'Provisional aircraft-inspired 2D section study'}


PROFILES = (
    AircraftProfile('research', 'General research', 'Original plan baseline for a general section study.',
                    'No aircraft mission or wing geometry is represented.', (.02, .4, .12, 4, 500000),
                    DesignRequirements()),
    AircraftProfile('cargo', 'Cargo aircraft', 'Study a thicker section with a higher minimum lift requirement.',
                    'Payload, structure, flaps and takeoff distance are not calculated.', (.04, .4, .16, 6, 1000000),
                    DesignRequirements(.8, .14, .15)),
    AircraftProfile('airliner', 'Commercial airliner', 'Explore a transport-inspired low-speed section compromise.',
                    'This preset does not simulate transonic cruise or a swept transport wing.', (.02, .4, .12, 4, 1000000),
                    DesignRequirements(.6, .12, .12)),
    AircraftProfile('fighter', 'Fighter jet', 'Explore a thin, low-moment section at a subsonic study point.',
                    'Supersonic flow, manoeuvre aerodynamics and vortex lift are outside this solver.', (0, .4, .10, 4, 1000000),
                    DesignRequirements(.4, .10, .08)),
    AircraftProfile('glider', 'Glider', 'Prioritise section lift-to-drag with a modest pitching-moment bound.',
                    'Section lift-to-drag is not whole-aircraft glide ratio or sink rate.', (.02, .4, .12, 4, 500000),
                    DesignRequirements(.5, .10, .10)),
    AircraftProfile('trainer', 'Light aircraft and trainer', 'Study moderate lift and thickness with an editable moment limit.',
                    'Handling qualities, stability and stall safety require a full aircraft analysis.', (.03, .4, .14, 4, 500000),
                    DesignRequirements(.6, .12, .12)),
)


def get_profile(identity='research'):
    for profile in PROFILES:
        if profile.id == identity:
            return profile
    raise ValueError(f'Unknown aircraft profile {identity!r}; choose ' + ', '.join(p.id for p in PROFILES))


def resolve_requirements(profile='research', *, min_cl=None, min_thickness=None, max_abs_cm=None,
                         disable_moment_limit=False):
    defaults = get_profile(profile).requirements
    return DesignRequirements(defaults.min_cl if min_cl is None else min_cl,
                              defaults.min_thickness if min_thickness is None else min_thickness,
                              None if disable_moment_limit else
                              defaults.max_abs_cm if max_abs_cm is None else max_abs_cm)


@dataclass(frozen=True)
class MissionConditions:
    """SI inputs for a steady lift balance; load factor includes manoeuvre demand."""
    mass_kg: float = 600
    wing_area_m2: float = 12
    speed_m_s: float = 34.03
    chord_m: float = .22
    density_kg_m3: float = 1.225
    dynamic_viscosity_pa_s: float = 1.789e-5
    speed_of_sound_m_s: float = 340.3
    load_factor: float = 1

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('Every mission input must be finite and greater than zero')

    def assess(self):
        q = .5 * self.density_kg_m3 * self.speed_m_s**2
        cl = self.load_factor * self.mass_kg * 9.80665 / (q * self.wing_area_m2)
        re = self.density_kg_m3 * self.speed_m_s * self.chord_m / self.dynamic_viscosity_pa_s
        mach = self.speed_m_s / self.speed_of_sound_m_s
        if not all(math.isfinite(v) for v in (q, cl, re, mach)):
            raise ValueError('Mission calculation overflow; reduce the input magnitudes')
        reasons = []
        if not 1e5 <= re <= 1e6:
            reasons.append('Reynolds number is outside the engine range of 100,000–1,000,000.')
        if not math.isclose(mach, .1, abs_tol=1e-6, rel_tol=0):
            reasons.append('This engine and surrogate use Mach 0.1 only; computed Mach is different.')
        if not 0 < cl <= 2:
            reasons.append('Required wing CL is outside the configurable section-target range (0, 2].')
        return {'inputs': asdict(self), 'dynamic_pressure_pa': q, 'required_wing_cl': cl,
                'reynolds': re, 'mach': mach, 'within_engine_envelope': not reasons,
                'limitations': reasons,
                'note': 'Wing CL is a preliminary loading requirement, not a local section CL. '
                        'Spanwise loading, induced drag, sweep and aircraft trim are not modelled. '
                        'Engine-envelope compatibility does not guarantee training-data coverage.'}
