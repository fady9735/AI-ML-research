"""Frozen study settings, provenance and atomic research outputs."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from scipy.stats import qmc

from airfoil_ml.geometry import Airfoil
from ..geometry import Wing


@dataclass(frozen=True)
class Settings:
    span_m: float = 2.4
    area_m2: float = 0.576
    taper_bounds: tuple = (0.3, 1.0)
    twist_bounds_deg: tuple = (-4.0, 2.0)
    alpha_bounds_deg: tuple = (-2.0, 10.0)
    lift_levels: tuple = (0.4, 0.5, 0.6)
    base_mesh: tuple = (24, 16)
    check_meshes: tuple = ((48, 16), (24, 32))
    mesh_relative_tolerance: float = 0.02
    lift_tolerance: float = 1e-5
    trim_max_calls: int = 8
    geometry_count: int = 50
    sampling_seed: int = 61021
    request_count: int = 10
    seeds: tuple = (11, 23, 37, 51, 73)
    calls_per_request: int = 120
    validation_drag_relative_rmse: float = 0.02
    validation_alpha_rmse_deg: float = 0.2

    def __post_init__(self):
        if not np.isfinite([self.span_m, self.area_m2]).all() or self.span_m <= 0 or self.area_m2 <= 0:
            raise ValueError('Span and area must be finite and positive')
        for key in ('taper_bounds', 'twist_bounds_deg', 'alpha_bounds_deg',
                    'lift_levels', 'base_mesh', 'seeds'):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        object.__setattr__(self, 'check_meshes', tuple(tuple(m) for m in self.check_meshes))
        for key, allowed in [('taper_bounds', (.3, 1)), ('twist_bounds_deg', (-4, 2)),
                             ('alpha_bounds_deg', (-2, 10))]:
            bounds = getattr(self, key)
            if len(bounds) != 2 or not np.isfinite(bounds).all() or not allowed[0] <= bounds[0] < bounds[1] <= allowed[1]:
                raise ValueError(f'{key} must be an increasing interval inside {allowed}')
        if not 2 <= len(self.lift_levels) or not np.isfinite(self.lift_levels).all() or not .2 <= min(self.lift_levels) < max(self.lift_levels) <= .9:
            raise ValueError('Use at least two distinct lift levels between 0.2 and 0.9')
        if len(set(self.lift_levels)) != len(self.lift_levels):
            raise ValueError('Lift levels must be unique')
        for key, low, high in [('geometry_count', 12, 10000), ('request_count', 1, 1000),
                               ('calls_per_request', 40, 100000), ('trim_max_calls', 4, 20)]:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f'{key} must be an integer between {low} and {high}')
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in (*self.seeds, self.sampling_seed)):
            raise ValueError('Use unique nonnegative integer seeds')
        for key in ('mesh_relative_tolerance', 'lift_tolerance',
                    'validation_drag_relative_rmse', 'validation_alpha_rmse_deg'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if len(self.check_meshes) != 2:
            raise ValueError('Provide separate span and chord refinement meshes')
        for mesh in (self.base_mesh, *self.check_meshes):
            if len(mesh) != 2 or any(isinstance(n, bool) or not isinstance(n, int) for n in mesh) or not 8 <= mesh[0] <= 64 or not 2 <= mesh[1] <= 32 or mesh[0]*mesh[1] > 1024:
                raise ValueError('Mesh must have 8–64 half-span and 2–32 chord panels, at most 1,024 panels')
        ns, nc = self.base_mesh
        if not (self.check_meshes[0][0] > ns and self.check_meshes[0][1] == nc
                and self.check_meshes[1][0] == ns and self.check_meshes[1][1] > nc):
            raise ValueError('Refine span alone, then chord alone')
        if not self.twist_bounds_deg[0] <= -2 <= self.twist_bounds_deg[1]:
            raise ValueError('Bounds must contain the baseline taper 0.6 and twist -2 degrees')
        if not self.taper_bounds[0] <= .6 <= self.taper_bounds[1]:
            raise ValueError('Bounds must contain baseline taper 0.6')
        for taper in self.taper_bounds:
            self.wing(taper, -2)
        if not 8 <= self.span_m**2/self.area_m2 <= 30:
            raise ValueError('Study aspect ratio must be inside 8–30')

    @property
    def baseline(self):
        return (.6, -2.0)

    @property
    def verification_reserve(self):
        # Two axes, both baseline and candidate, each with a bounded lift trim.
        return 4 * self.trim_max_calls

    def wing(self, taper, twist):
        root = 2*self.area_m2/(self.span_m*(1+taper))
        foil = Airfoil(.02, .4, .12)
        return Wing(span=self.span_m, root_chord=root, tip_chord=root*taper,
                    sweep=0, dihedral=0, tip_twist=twist,
                    root_airfoil=foil, tip_airfoil=foil)

    def normalise(self, design):
        bounds = np.array([self.taper_bounds, self.twist_bounds_deg], dtype=float)
        return (np.asarray(design)-bounds[:, 0])/(bounds[:, 1]-bounds[:, 0])

    def design(self, unit):
        bounds = np.array([self.taper_bounds, self.twist_bounds_deg], dtype=float)
        return tuple(bounds[:, 0]+np.asarray(unit)*(bounds[:, 1]-bounds[:, 0]))


def read_settings(path):
    return Settings(**json.loads(Path(path).read_text()))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def provenance(settings):
    package = Path(__file__).parent
    files = [*sorted(package.glob('*.py')), package.parent/'geometry.py',
             package.parent/'analysis.py', package.parent.parent/'geometry.py']
    return {'settings': asdict(settings),
            'source_sha256': {str(p.relative_to(package.parent.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'runtime': {'python': platform.python_version(), **{p: version(p) for p in
                        ('numpy', 'scipy', 'scikit-learn', 'openaerostruct', 'openmdao')}}}


def manifest(settings, folder):
    folder = Path(folder)
    path = folder/'manifest.json'
    current = json.loads(json.dumps(provenance(settings)))
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['provenance_sha256'] != digest(current):
            raise ValueError('Settings, source or dependency versions changed. Use a new study output folder.')
        return saved
    samples = qmc.LatinHypercube(2, seed=settings.sampling_seed).random(settings.geometry_count)
    # Freeze all operating points of each shape in one split, before solving.
    train_n = int(.7*settings.geometry_count)
    validation_n = max(2, int(.15*settings.geometry_count))
    samples = samples[np.random.default_rng(settings.sampling_seed+1).permutation(len(samples))]
    groups = [{'id': f'wing-{i:04d}', 'design': list(settings.design(x)),
               'split': 'train' if i < train_n else 'validation' if i < train_n+validation_n else 'test'}
              for i, x in enumerate(samples)]
    result = {'schema_version': 1, 'question': 'When does ML pay off in fixed-area, fixed-span wing optimisation?',
              'provenance': current, 'provenance_sha256': digest(current), 'geometries': groups,
              'requests': np.random.default_rng(settings.sampling_seed+2).uniform(
                  min(settings.lift_levels), max(settings.lift_levels), settings.request_count).tolist(),
              'physical_validation': False, 'reference_area': 'fixed nominal untwisted planform area',
              'cost_policy': 'Count all attempted training/validation/test label solves, search, failures and verification; never share costs between seed replicates.'}
    atomic_json(path, result)
    return result


@contextmanager
def locked(folder):
    """One writer per study; a stale lock requires deliberate removal."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'.study.lock'
    try:
        handle = lock.open('x')
    except FileExistsError as error:
        raise ValueError(f'A study is already running, or a stale lock remains: {lock}') from error
    try:
        handle.close()
        yield
    finally:
        lock.unlink()
