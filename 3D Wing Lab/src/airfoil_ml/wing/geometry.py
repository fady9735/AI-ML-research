"""Symmetric trapezoidal wing: solid display mesh and camber-line VLM mesh.

Coordinates: x aft, y starboard, z up. Lengths in metres; angles in degrees.
Span is the full projected span. Sweep is measured at the quarter chord.
Positive twist increases local incidence (leading edge up).
"""
from dataclasses import asdict, dataclass, field
import numpy as np
from airfoil_ml.geometry import Airfoil, coordinates


@dataclass(frozen=True)
class Wing:
    span: float = 2.4
    root_chord: float = .30
    tip_chord: float = .18
    sweep: float = 5.0
    dihedral: float = 3.0
    tip_twist: float = -2.0
    root_airfoil: Airfoil = field(default_factory=Airfoil)
    tip_airfoil: Airfoil = field(default_factory=Airfoil)

    def __post_init__(self):
        limits = {'span': (.4, 12), 'root_chord': (.08, 1), 'tip_chord': (.08, 1),
                  'sweep': (0, 20), 'dihedral': (0, 10), 'tip_twist': (-6, 4)}
        for name, (low, high) in limits.items():
            value = float(getattr(self, name))
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be finite and between {low} and {high}')
            object.__setattr__(self, name, value)
        if not .25 <= self.tip_chord / self.root_chord <= 1.0:
            raise ValueError('Tip/root chord ratio must be between 0.25 and 1.0')
        if not 3 <= self.aspect_ratio <= 30:
            raise ValueError('Aspect ratio must be between 3 and 30 for this prototype')

    @property
    def area(self):
        """Nominal untwisted planform area, not wetted or section area."""
        return self.span * (self.root_chord + self.tip_chord) / 2

    @property
    def aspect_ratio(self):
        return self.span ** 2 / self.area

    @property
    def mean_chord(self):
        taper = self.tip_chord / self.root_chord
        return 2 * self.root_chord / 3 * (1 + taper + taper**2) / (1 + taper)

    def section(self, fraction):
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Section fraction must be between 0 and 1')
        root, tip = asdict(self.root_airfoil), asdict(self.tip_airfoil)
        # Endpoint-difference interpolation avoids rounding above equal upper bounds.
        return Airfoil(**{key: root[key] + (tip[key]-root[key]) * fraction for key in root})

    def transform(self, xy, fraction, side=1):
        """Rotate an airfoil about its quarter chord, then translate spanwise."""
        chord = self.root_chord * (1-fraction) + self.tip_chord * fraction
        y = self.span / 2 * fraction
        theta = np.deg2rad(self.tip_twist * fraction)
        dx, dz = (xy[:, 0] - .25) * chord, xy[:, 1] * chord
        x = .25 * self.root_chord + y * np.tan(np.deg2rad(self.sweep)) + dx*np.cos(theta) + dz*np.sin(theta)
        z = y*np.tan(np.deg2rad(self.dihedral)) - dx*np.sin(theta) + dz*np.cos(theta)
        return np.column_stack([x, np.full(len(x), side*y), z])


def camber_line(airfoil, x):
    m, p = airfoil.m, airfoil.p
    return np.where(x < p, m/p**2 * (2*p*x-x**2),
                    m/(1-p)**2 * (1-2*p+2*p*x-x**2))


def solver_mesh(wing, span_panels=16, chord_panels=4):
    # OAS symmetric left half: tip at first column, root at last column.
    # Cosine spacing resolves both root and tip; no thickness on a VLM surface.
    f = (1 + np.cos(np.linspace(0, np.pi, span_panels+1))) / 2
    x = (1 - np.cos(np.linspace(0, np.pi, chord_panels+1))) / 2
    return np.stack([wing.transform(np.column_stack([x, camber_line(wing.section(s), x)]), s, -1)
                     for s in f], axis=1)


def geometry(wing, stations=17, points_per_side=31):
    # A full, closed airfoil skin is for display only; the solver uses camber lines.
    fractions = np.linspace(-1, 1, stations*2-1)
    rings = [wing.transform(coordinates(wing.section(abs(s)), points_per_side), abs(s), -1 if s < 0 else 1)
             for s in fractions]
    vertices = np.concatenate(rings)
    n = len(rings[0])
    faces = []
    for j in range(len(rings)-1):
        for i in range(n):
            a, b = j*n+i, j*n+(i+1)%n
            faces.extend([[a, b, b+n], [a, b+n, a+n]])
    for j in (0, len(rings)-1):
        center = len(vertices)
        vertices = np.vstack([vertices, np.mean(rings[j], axis=0)])
        faces.extend([[center, j*n+i, j*n+(i+1)%n] for i in range(n)])
    outline = [rings[j][[0, points_per_side-1, -1]].tolist() for j in (0, stations-1, len(rings)-1)]
    return {'vertices': vertices.tolist(), 'faces': faces, 'sections': [r.tolist() for r in rings[::4]],
            'outline': outline, 'units': 'm', 'design': asdict(wing),
            'area_m2': wing.area, 'aspect_ratio': wing.aspect_ratio,
            'mean_aerodynamic_chord_m': wing.mean_chord,
            'mesh_note': 'Display skin; VLM uses a separate thin camber surface.'}
